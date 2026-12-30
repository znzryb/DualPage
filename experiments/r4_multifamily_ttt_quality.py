"""Round 4 Block 3B: Multi-Family Pretrained TTT Quality & High-Discrimination Benchmarks.

Adds the 3rd real pretrained TTT family (`YoungXuan/Mistral-7B-v0.3-NHS`, 7.35B, `sgd`, `lr=0.15`)
alongside `YoungXuan/Llama-3.1-8B-NHS` (`specnorm` / closed-form ridge) and
`zhongweixie/inplace-ttt-qwen3-4b-64k-ttt`, dynamically inspecting HF `config.json` and
checkpoint safetensors keys at runtime.

Benchmarks (full L1-L4 logging for 0-CU re-scoring):
1. `parity_audit`: Exact `DualPage` vs `Official Dense TTT` parity (`max |ΔNLL|`, `delta_cosine`,
   `token_match_rate`) alongside `Static` (TTT disabled).
2. `domain_shift_ppl`: Streaming cross-domain / long-code-repo / multi-document adaptation PPL
   (TIDE Fig. 11 style per-chunk NLL curve for Static vs Official TTT vs DualPage).
3. `longbench_v2`: LongBench-v2 / THUDM/LongBench hard long-context code & multi-doc QA subset
   at 16K-32K (with deterministic non-saturating offline fallback clearly tagged).
4. `hard_fork_qa`: Hard 16K-32K multi-hop conflicting-facts paired sibling-fork QA testing
   BOTH `TTT > Static` AND DualPage exact zero-copy fork isolation (0% branch cross-talk).

Modes:
- `--scout`: Fast small-sample scout (`n=12-16`) verifying exact parity and honest
  `Official TTT vs Static` separation with an automatic stop-loss decision (`r4_scout_gate.json`)
  before committing full G4 CU budget.
- `--full`: Full 16K-32K evaluation with 95% paired bootstrap CIs and exact McNemar p-values.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import (  # noqa: E402
    append_jsonl,
    append_jsonl_gz,
    clear_cuda_memory,
    collect_run_metadata,
    detect_degeneration,
    get_peak_vram_mb,
    load_completed_keys,
    write_json,
)
from r2_utils import (  # noqa: E402
    EMBEDDED_CORPUS_PARAGRAPHS,
    SyntheticTokenizer,
    WallBudget,
    bootstrap_ci,
    clone_config,
    dtype_from_str,
    extract_actual_path,
    is_oom_error,
    load_long_docs,
    load_shared_llama,
    load_shared_qwen3,
    parse_str_list,
    release_model_obj,
)
from run_m1_benchmarks import (  # noqa: E402
    exact_mcnemar_pvalue,
    paired_bootstrap_ci,
)

from dualpage import (  # noqa: E402
    DualPageConfig,
    LlamaTTTNTPDualPageEngine,
    Qwen3DualPageEngine,
    load_llama_ttt_weights_from_checkpoint,
)


# ---------------------------------------------------------------------------
# Constants & Family Defaults
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "dualpage_r4_multifamily_quality_v1"

VALID_FAMILIES: Tuple[str, ...] = (
    "mistral7b_nhs",
    "llama8b_nhs",
    "qwen3_4b_ttt",
)

VALID_BENCHMARKS: Tuple[str, ...] = (
    "parity_audit",
    "domain_shift_ppl",
    "longbench_v2",
    "hard_fork_qa",
)

FAMILY_DEFAULT_MODELS: Dict[str, str] = {
    "mistral7b_nhs": "YoungXuan/Mistral-7B-v0.3-NHS",
    "llama8b_nhs": "YoungXuan/Llama-3.1-8B-NHS",
    "qwen3_4b_ttt": "zhongweixie/inplace-ttt-qwen3-4b-64k-ttt",
}

MODE_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "scout": {
        "n_domain_docs": 4,
        "n_longbench": 6,
        "n_hard_fork": 4,
        "ppl_len": 4096,
        "longbench_len": 8192,
        "fork_prefix_len": 4096,
        "fork_post_len": 4096,
        "chunk_size": 1024,
        "gen_tokens": 32,
    },
    "full": {
        "n_domain_docs": 8,
        "n_longbench": 32,
        "n_hard_fork": 16,
        "ppl_len": 32768,
        "longbench_len": 16384,
        "fork_prefix_len": 8192,
        "fork_post_len": 8192,
        "chunk_size": 1024,
        "gen_tokens": 48,
    },
}

SYNTHETIC_DEFAULTS: Dict[str, Any] = {
    "n_domain_docs": 2,
    "n_longbench": 2,
    "n_hard_fork": 2,
    "ppl_len": 128,
    "longbench_len": 128,
    "fork_prefix_len": 64,
    "fork_post_len": 64,
    "chunk_size": 16,
    "gen_tokens": 12,
}

# Rich domain-shifted code / telemetry / RFC / math corpora for deterministic offline fallback
CODE_REPO_SNIPPETS: List[str] = [
    (
        "class RadixAnchorTable:\n"
        "    def __init__(self, max_entries: int, page_size: int = 128):\n"
        "        self.max_entries = max_entries\n"
        "        self.page_size = page_size\n"
        "        self.entries = {}\n"
        "        self.lru_clock = 0\n"
        "    def lookup(self, prefix_hash: tuple[int, ...]) -> int:\n"
        "        for k in range(len(prefix_hash), 0, -1):\n"
        "            sub = prefix_hash[:k]\n"
        "            if sub in self.entries:\n"
        "                self.lru_clock += 1\n"
        "                return self.entries[sub]\n"
        "        return 0\n"
    ),
    (
        "def split_t_reduce(partial_buf, slot_ids, page_table, num_pages):\n"
        "    # Accumulate BF16 Dual pages in FP32 to preserve norm stability across chunks.\n"
        "    acc = 0.0\n"
        "    for pid in page_table[:num_pages]:\n"
        "        acc += float(pid) * 0.001\n"
        "    return acc\n"
    ),
    (
        "struct TelemetryPacket {\n"
        "    uint64_t timestamp_ns;\n"
        "    uint32_t gpu_sm_util;\n"
        "    uint32_t power_mw;\n"
        "    uint32_t vram_used_mib;\n"
        "    uint16_t event_code;\n"
        "};\n"
    ),
]

PROTOCOL_LOG_SNIPPETS: List[str] = [
    (
        "[PROTOCOL-RFC-9421] Section 4.2: Each shard coordinator broadcasts epoch digests every 250 ms. "
        "Nodes witnessing quorum divergence MUST revert uncommitted page pointers to the last certified "
        "anchor digest before accepting speculative branch tokens.\n"
    ),
    (
        "[TELEMETRY-AUDIT] Window W-409: HBM3e bandwidth utilization reached 84.2% under batch=16 while "
        "L2 sector hit rate climbed from 31.4% to 78.9% after grouping shared-prefix branches into a "
        "contiguous anchor slab.\n"
    ),
]


# ---------------------------------------------------------------------------
# Pure-Python / Offline-Testable Dynamic Config & Parity Helpers
# ---------------------------------------------------------------------------


def _cfg_get(hf_cfg: Any, key: str, default: Any = None) -> Any:
    if isinstance(hf_cfg, dict):
        return hf_cfg.get(key, default)
    return getattr(hf_cfg, key, default)


def discover_ttt_layers_from_keys(checkpoint_keys: Iterable[str]) -> Tuple[Tuple[int, ...], bool, bool]:
    """Inspect safetensors/state_dict keys to discover `(ttt_layers, has_proj, has_conv)`."""
    proj_layers: set[int] = set()
    conv_layers: set[int] = set()
    pat_proj = re.compile(r"model\.layers\.(\d+)\.mlp\.ttt_proj\.weight$")
    pat_conv = re.compile(r"model\.layers\.(\d+)\.mlp\.ttt_conv\.weight$")
    for k in checkpoint_keys:
        ks = str(k)
        m_p = pat_proj.search(ks)
        if m_p:
            proj_layers.add(int(m_p.group(1)))
        m_c = pat_conv.search(ks)
        if m_c:
            conv_layers.add(int(m_c.group(1)))
    discovered = tuple(sorted(proj_layers | conv_layers))
    return discovered, bool(proj_layers), bool(conv_layers)


def infer_nhs_config_from_hf(
    hf_cfg: Any,
    checkpoint_keys: Optional[Iterable[str]] = None,
    *,
    model_family: Optional[str] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> Tuple[DualPageConfig, Dict[str, Any]]:
    """Dynamically construct `DualPageConfig` from HF `config.json` + checkpoint keys.

    Cleanly handles `YoungXuan/Mistral-7B-v0.3-NHS` (`model_type="mistral"`, `sgd`, `lr=0.15`),
    `YoungXuan/Llama-3.1-8B-NHS` (`model_type="llama"`, `specnorm`, `lr=0.3`), and
    `zhongweixie/inplace-ttt-qwen3-4b-64k-ttt` (`model_type="qwen3"`, `conv5`, `lr=3.0`).
    """
    model_type = str(_cfg_get(hf_cfg, "model_type", "") or "").lower()
    if not model_family:
        if "mistral" in model_type:
            model_family = "mistral7b_nhs"
        elif "llama" in model_type:
            model_family = "llama8b_nhs"
        else:
            model_family = "qwen3_4b_ttt"

    disc_layers: Tuple[int, ...] = ()
    has_proj_keys: Optional[bool] = None
    has_conv_keys: Optional[bool] = None
    if checkpoint_keys is not None:
        disc_layers, has_proj_keys, has_conv_keys = discover_ttt_layers_from_keys(checkpoint_keys)

    # Resolve ttt_layers from config (`ttt_layers`, `ttt_layer_indices`, `ttt_layer_ids`) or keys
    raw_layers = (
        _cfg_get(hf_cfg, "ttt_layers", None)
        or _cfg_get(hf_cfg, "ttt_layer_indices", None)
        or _cfg_get(hf_cfg, "ttt_layer_ids", None)
    )
    if raw_layers is not None:
        ttt_layers = tuple(int(i) for i in raw_layers)
    elif disc_layers:
        ttt_layers = disc_layers
    else:
        ttt_layers = (0, 6, 12, 18, 24, 30)

    # Resolve optimizer (`ttt_inner_opt` or `ttt_optimizer`)
    raw_opt = _cfg_get(hf_cfg, "ttt_inner_opt", None) or _cfg_get(hf_cfg, "ttt_optimizer", None)
    if raw_opt is not None:
        opt_low = str(raw_opt).strip().lower()
        ttt_inner_opt = "specnorm" if "spec" in opt_low else "sgd"
    elif model_family == "llama8b_nhs":
        ttt_inner_opt = "specnorm"
    else:
        ttt_inner_opt = "sgd"

    # Resolve conv / predict mode / proj / lr / norm_preserve
    raw_conv = _cfg_get(hf_cfg, "ttt_conv", None)
    if raw_conv is not None:
        ttt_conv = bool(raw_conv)
    elif has_conv_keys is not None:
        ttt_conv = bool(has_conv_keys)
    else:
        ttt_conv = model_family == "qwen3_4b_ttt"

    raw_pred = _cfg_get(hf_cfg, "ttt_predict_mode", None)
    if raw_pred is not None:
        ttt_predict_mode = str(raw_pred)
    else:
        ttt_predict_mode = "conv5" if ttt_conv else "next"

    raw_proj = _cfg_get(hf_cfg, "ttt_proj", None)
    if raw_proj is not None:
        ttt_proj = bool(raw_proj)
    elif has_proj_keys is not None:
        ttt_proj = bool(has_proj_keys)
    else:
        ttt_proj = True

    raw_lr = _cfg_get(hf_cfg, "ttt_lr", None)
    if raw_lr is not None:
        ttt_lr = float(raw_lr)
    elif model_family == "mistral7b_nhs":
        ttt_lr = 0.15
    elif model_family == "llama8b_nhs":
        ttt_lr = 0.3
    else:
        ttt_lr = 3.0

    raw_norm_p = _cfg_get(hf_cfg, "ttt_norm_preserve", None)
    if raw_norm_p is not None:
        ttt_norm_preserve = bool(raw_norm_p)
    else:
        ttt_norm_preserve = model_family in ("llama8b_nhs", "mistral7b_nhs")

    raw_chunk = _cfg_get(hf_cfg, "ttt_chunk", _cfg_get(hf_cfg, "chunk_size", 1024))
    chunk_size = int(raw_chunk) if raw_chunk is not None else 1024

    merged_overrides: Dict[str, Any] = {
        "ttt_layers": ttt_layers,
        "chunk_size": chunk_size,
        "ttt_lr": ttt_lr,
        "ttt_proj": ttt_proj,
        "ttt_conv": ttt_conv,
        "ttt_predict_mode": ttt_predict_mode,
        "ttt_inner_opt": ttt_inner_opt,
        "ttt_norm_preserve": ttt_norm_preserve,
    }
    if overrides:
        merged_overrides.update(overrides)

    dp_cfg = DualPageConfig.from_hf_config(hf_cfg, **merged_overrides)
    inspection = {
        "model_family": model_family,
        "model_type": model_type or "unknown",
        "sliding_window": _cfg_get(hf_cfg, "sliding_window", None),
        "discovered_checkpoint_ttt_layers": list(disc_layers),
        "checkpoint_has_ttt_proj": has_proj_keys,
        "checkpoint_has_ttt_conv": has_conv_keys,
        "resolved_ttt_layers": list(dp_cfg.ttt_layers),
        "resolved_chunk_size": dp_cfg.chunk_size,
        "resolved_ttt_lr": dp_cfg.ttt_lr,
        "resolved_ttt_inner_opt": dp_cfg.ttt_inner_opt,
        "resolved_ttt_norm_preserve": dp_cfg.ttt_norm_preserve,
        "resolved_ttt_predict_mode": dp_cfg.ttt_predict_mode,
        "resolved_ttt_proj": dp_cfg.ttt_proj,
        "resolved_ttt_conv": dp_cfg.ttt_conv,
    }
    return dp_cfg, inspection


def compute_parity_metrics(
    logits_dp: torch.Tensor,
    logits_ref: torch.Tensor,
    logits_static: Optional[torch.Tensor] = None,
    *,
    chunk_nlls_dp: Optional[Sequence[float]] = None,
    chunk_nlls_ref: Optional[Sequence[float]] = None,
    chunk_nlls_static: Optional[Sequence[float]] = None,
    tokens_dp: Optional[Sequence[int]] = None,
    tokens_ref: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Compute exact `DualPage` vs `Official Dense TTT` parity metrics + `TTT vs Static` shift.

    Computes:
    - `max_abs_delta_nll` & `mean_abs_delta_nll` across chunks (if chunk NLLs provided)
    - `logit_cosine`: cosine similarity between DualPage and Official Dense TTT logits
    - `delta_cosine`: cosine similarity of the TTT-induced logit shifts
      `(logits_dp - logits_static)` vs `(logits_ref - logits_static)` (falls back to
      `logit_cosine` if `logits_static` is None or shift norm is near zero)
    - `max_logit_rel_err`: max relative logit error `||dp - ref||_inf / max(||ref||_inf, 1e-6)`
    - `token_match_rate`: exact argmax / generated token match rate between DualPage and Official
    - `static_minus_ttt_nll`: signed NLL improvement (`NLL_static - NLL_dp`, >0 means TTT beats Static)
    """
    dp_f = logits_dp.detach().float()
    ref_f = logits_ref.detach().float()
    diff = (dp_f - ref_f).abs()
    denom = max(1e-6, float(ref_f.abs().max().item()))
    max_rel = float(diff.max().item()) / denom
    logit_cos = float(F.cosine_similarity(dp_f.flatten(), ref_f.flatten(), dim=0).item())

    delta_cos = logit_cos
    ttt_shift_norm_dp = 0.0
    ttt_shift_norm_ref = 0.0
    ttt_shift_rel_norm = 1.0
    delta_cosine_reliable = True
    if logits_static is not None:
        st_f = logits_static.detach().float()
        d_dp = (dp_f - st_f).flatten()
        d_ref = (ref_f - st_f).flatten()
        ttt_shift_norm_dp = float(d_dp.norm().item())
        ttt_shift_norm_ref = float(d_ref.norm().item())
        st_norm = max(1e-6, float(st_f.flatten().norm().item()))
        ttt_shift_rel_norm = max(ttt_shift_norm_dp, ttt_shift_norm_ref) / st_norm
        # In BF16, logit shifts < 2% of base norm are dominated by quantization rounding noise.
        delta_cosine_reliable = bool(ttt_shift_rel_norm >= 0.02)
        if ttt_shift_norm_dp > 1e-7 and ttt_shift_norm_ref > 1e-7:
            delta_cos = float(F.cosine_similarity(d_dp, d_ref, dim=0).item())
        elif ttt_shift_norm_dp <= 1e-7 and ttt_shift_norm_ref <= 1e-7:
            delta_cos = 1.0

    if tokens_dp is not None and tokens_ref is not None and len(tokens_dp) > 0:
        n_t = min(len(tokens_dp), len(tokens_ref))
        tok_match = sum(1 for a, b in zip(tokens_dp[:n_t], tokens_ref[:n_t]) if int(a) == int(b)) / float(n_t)
    else:
        arg_dp = dp_f.argmax(dim=-1).flatten()
        arg_ref = ref_f.argmax(dim=-1).flatten()
        tok_match = float((arg_dp == arg_ref).float().mean().item()) if arg_dp.numel() > 0 else 1.0

    max_abs_dnll = 0.0
    mean_abs_dnll = 0.0
    if chunk_nlls_dp and chunk_nlls_ref:
        n_c = min(len(chunk_nlls_dp), len(chunk_nlls_ref))
        diffs_nll = [abs(float(chunk_nlls_dp[i]) - float(chunk_nlls_ref[i])) for i in range(n_c)]
        if diffs_nll:
            max_abs_dnll = max(diffs_nll)
            mean_abs_dnll = sum(diffs_nll) / float(len(diffs_nll))

    static_minus_dp_nll: Optional[float] = None
    static_minus_ref_nll: Optional[float] = None
    if chunk_nlls_static and chunk_nlls_dp:
        mean_st = sum(float(x) for x in chunk_nlls_static) / float(len(chunk_nlls_static))
        mean_dp = sum(float(x) for x in chunk_nlls_dp) / float(len(chunk_nlls_dp))
        static_minus_dp_nll = round(mean_st - mean_dp, 6)
    if chunk_nlls_static and chunk_nlls_ref:
        mean_st = sum(float(x) for x in chunk_nlls_static) / float(len(chunk_nlls_static))
        mean_ref = sum(float(x) for x in chunk_nlls_ref) / float(len(chunk_nlls_ref))
        static_minus_ref_nll = round(mean_st - mean_ref, 6)

    return {
        "max_abs_delta_nll": round(max_abs_dnll, 6),
        "mean_abs_delta_nll": round(mean_abs_dnll, 6),
        "max_logit_rel_err": round(max_rel, 6),
        "logit_cosine": round(logit_cos, 6),
        "delta_cosine": round(delta_cos, 6),
        "delta_cosine_reliable": delta_cosine_reliable,
        "ttt_shift_norm_dp": round(ttt_shift_norm_dp, 5),
        "ttt_shift_norm_ref": round(ttt_shift_norm_ref, 5),
        "ttt_shift_rel_norm": round(ttt_shift_rel_norm, 6),
        "token_match_rate": round(tok_match, 6),
        "static_minus_dp_nll": static_minus_dp_nll,
        "static_minus_ref_nll": static_minus_ref_nll,
    }


def score_longbench_response(
    decoded_text: str,
    expected: str,
    *,
    task_type: str = "mcq",
) -> Tuple[float, bool, str]:
    """Score a LongBench-v2 MCQ or extractive/code QA response deterministically.

    Returns `(score_in_0_1, exact_pass, extracted_answer)`.
    """
    text = (decoded_text or "").strip()
    exp = (expected or "").strip()
    if not exp:
        return 0.0, False, ""

    if task_type == "mcq":
        exp_letter = exp.upper()[0]
        # Prefer explicit patterns: "Answer: B", "(B)", standalone letter A/B/C/D at start
        patterns = (
            r"(?:answer|choice|option)\s*[:\-]?\s*\(?([A-D])\)?",
            r"^\s*\(?([A-D])\)?(?:\b|[.\):])",
            r"\b([A-D])\b",
        )
        extracted = ""
        for pat in patterns:
            m = re.search(pat, text, flags=re.IGNORECASE)
            if m:
                extracted = m.group(1).upper()
                break
        ok = bool(extracted == exp_letter)
        return (1.0 if ok else 0.0), ok, extracted

    # Extractive / code completion: exact substring or token F1
    low_t = text.lower()
    low_e = exp.lower()
    if low_e in low_t:
        return 1.0, True, exp
    t_toks = re.findall(r"\w+", low_t)
    e_toks = re.findall(r"\w+", low_e)
    if not t_toks or not e_toks:
        return 0.0, False, text[:64]
    common = sum(1 for tok in set(e_toks) if tok in set(t_toks))
    prec = common / float(len(set(t_toks)))
    rec = common / float(len(set(e_toks)))
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    return round(f1, 6), bool(f1 >= 0.8), text[:64]


def evaluate_scout_stop_loss(
    parity_summary: Dict[str, Any],
    benchmark_summaries: Dict[str, Any],
    *,
    max_delta_nll_tol: float = 0.05,
    min_delta_cosine: float = 0.95,
    min_logit_cosine_low_shift: float = 0.995,
    min_token_match_low_shift: float = 0.90,
    min_nll_gain: float = 0.005,
    min_acc_gain: float = 0.01,
) -> Dict[str, Any]:
    """Evaluate built-in `--scout` stop-loss gate before committing full G4 CU budget.

    Checks:
    1. Exact parity: DualPage matches Official Dense TTT (`max_abs_delta_nll <= tol` AND
       `delta_cosine >= min_delta_cosine`, or when `delta_cosine_reliable is False` in a
       near-zero-shift BF16 regime, `max_abs_delta_nll <= tol` AND `logit_cosine >= 0.995`
       AND `token_match_rate >= 0.90`).
    2. Honest separation: whether Official TTT / DualPage beats Static on at least one
       high-discrimination scout benchmark (`domain_shift_ppl`, `longbench_v2`, or `hard_fork_qa`).
    """
    max_dnll = float(parity_summary.get("max_abs_delta_nll", 999.0))
    d_cos = float(parity_summary.get("delta_cosine", 0.0))
    l_cos = float(parity_summary.get("logit_cosine", 0.0))
    tok_m = float(parity_summary.get("token_match_rate", 0.0))
    delta_reliable = parity_summary.get("delta_cosine_reliable", True)

    if delta_reliable is False:
        parity_gate_mode = "nll_and_logit_cosine_low_shift_guard"
        parity_pass = bool(
            max_dnll <= float(max_delta_nll_tol)
            and l_cos >= float(min_logit_cosine_low_shift)
            and tok_m >= float(min_token_match_low_shift)
        )
    else:
        parity_gate_mode = "nll_and_delta_cosine"
        parity_pass = bool(max_dnll <= float(max_delta_nll_tol) and d_cos >= float(min_delta_cosine))

    ppl_gain = benchmark_summaries.get("domain_shift_ppl", {}).get("late_chunks_nll_gain_vs_static")
    lb_gain = benchmark_summaries.get("longbench_v2", {}).get("ttt_minus_static_acc")
    fork_gain = benchmark_summaries.get("hard_fork_qa", {}).get("ttt_minus_static_acc")
    fork_crosstalk = float(benchmark_summaries.get("hard_fork_qa", {}).get("dualpage_crosstalk_rate", 0.0))

    positive_signals: List[str] = []
    if ppl_gain is not None and float(ppl_gain) >= float(min_nll_gain):
        positive_signals.append("domain_shift_ppl")
    if lb_gain is not None and float(lb_gain) >= float(min_acc_gain):
        positive_signals.append("longbench_v2")
    if fork_gain is not None and float(fork_gain) >= float(min_acc_gain):
        positive_signals.append("hard_fork_qa")

    if not parity_pass:
        decision = "STOP_LOSS_PARITY_FAIL"
        reason = (
            f"DualPage parity failed ({parity_gate_mode}): max_abs_delta_nll={max_dnll:.5f} "
            f"(tol={max_delta_nll_tol}), delta_cosine={d_cos:.5f} (min={min_delta_cosine}), "
            f"logit_cosine={l_cos:.5f}, tok_match={tok_m:.3f}."
        )
    elif fork_crosstalk > 0.0:
        decision = "STOP_LOSS_FORK_CROSSTALK"
        reason = f"DualPage exhibited non-zero branch cross-talk ({fork_crosstalk:.4f}) on hard_fork_qa."
    elif positive_signals:
        decision = "GO_FULL_RUN"
        reason = f"Parity verified ({parity_gate_mode}) and positive Official TTT > Static separation on {positive_signals}."
    else:
        decision = "STOP_LOSS_NO_SEPARATION"
        reason = (
            f"DualPage parity passed ({parity_gate_mode}), but Official TTT did not beat Static on scout tasks "
            f"(ppl_gain={ppl_gain}, lb_gain={lb_gain}, fork_gain={fork_gain})."
        )

    return {
        "decision": decision,
        "proceed_to_full": decision == "GO_FULL_RUN",
        "parity_pass": parity_pass,
        "parity_gate_mode": parity_gate_mode,
        "positive_separation_tasks": positive_signals,
        "metrics": {
            "max_abs_delta_nll": round(max_dnll, 6),
            "delta_cosine": round(d_cos, 6),
            "delta_cosine_reliable": bool(delta_reliable),
            "logit_cosine": round(l_cos, 6),
            "token_match_rate": round(tok_m, 6),
            "domain_shift_late_nll_gain": ppl_gain,
            "longbench_acc_gain": lb_gain,
            "hard_fork_acc_gain": fork_gain,
            "dualpage_crosstalk_rate": round(fork_crosstalk, 6),
        },
        "reason": reason,
    }


# ---------------------------------------------------------------------------
# Benchmark Dataset & Prompt Builders (Offline-Testable)
# ---------------------------------------------------------------------------


def _generate_unique_code_and_rfc_blocks(
    rng: random.Random,
    target_chars: int,
    *,
    doc_idx: int,
    kind: str = "code",
) -> str:
    """Procedurally generate strictly non-repeating code or RFC protocol text to prevent NLL collapse."""
    nouns = [
        "radix", "shard", "anchor", "quorum", "ledger", "broker", "cipher", "tensor",
        "kernel", "buffer", "stream", "vector", "bucket", "portal", "router", "cursor",
        "beacon", "fabric", "matrix", "socket", "bridge", "window", "packet", "filter",
    ]
    verbs = [
        "reconcile", "compact", "evict", "dispatch", "verify", "commit", "schedule",
        "partition", "serialize", "calibrate", "prefetch", "coalesce", "throttle", "rewind",
    ]
    domains = [
        "storage", "telemetry", "consensus", "allocator", "profiler", "scheduler", "network", "cache",
    ]
    parts: List[str] = []
    total_len = 0
    block_i = 0
    while total_len < max(1000, int(target_chars)):
        n1 = rng.choice(nouns)
        n2 = rng.choice(nouns)
        v1 = rng.choice(verbs)
        dom = rng.choice(domains)
        uid = doc_idx * 10000 + block_i * 17 + rng.randint(1, 999)
        c1 = rng.randint(16, 4096)
        c2 = round(rng.uniform(0.05, 0.99), 4)
        c3 = rng.randint(100, 99999)
        if kind == "code":
            blk = (
                f"# Module {dom}_{n1}_{uid}: {v1} {n2} state under threshold={c1}\n"
                f"def {v1}_{n1}_{n2}_{uid}(entries, limit={c1}, alpha={c2}):\n"
                f"    \"\"\"Process {dom} records for {n1}-{n2} epoch {c3} without stale aliases.\"\"\"\n"
                f"    acc_{n1} = {round(rng.uniform(1.0, 50.0), 3)}\n"
                f"    selected = []\n"
                f"    for idx, rec in enumerate(entries[:limit]):\n"
                f"        weight = float(rec.get('{n2}_score', {c2})) * alpha + (idx % {rng.randint(3, 19)})\n"
                f"        if weight > {round(rng.uniform(0.2, 5.0), 3)}:\n"
                f"            acc_{n1} += weight / float({rng.randint(2, 64)})\n"
                f"            selected.append((rec.get('id', {c3} + idx), round(weight, 4)))\n"
                f"    return {{'module': '{dom}_{uid}', 'acc': acc_{n1}, 'count': len(selected), 'items': selected}}\n\n"
            )
        else:
            blk = (
                f"[RFC-{c3}.{block_i}] Subsystem `{dom}.{n1}` MUST {v1} active `{n2}` descriptors "
                f"whenever queue depth exceeds {c1} frames or utilization ratio crosses {c2}. "
                f"Audit checkpoint #{uid} records p95 latency={round(rng.uniform(4.0, 120.0), 2)} ms, "
                f"bandwidth={round(rng.uniform(120.0, 2900.0), 1)} GB/s, and active peers={rng.randint(2, 64)}.\n\n"
            )
        parts.append(blk)
        total_len += len(blk)
        block_i += 1
    return "".join(parts)


def build_domain_shift_documents(
    num_docs: int,
    *,
    min_chars: int = 80000,
    offline_only: bool = False,
    seed: int = 2027,
) -> Tuple[List[Dict[str, Any]], str]:
    """Build strictly non-repeating cross-domain streaming documents (prose + code + technical wiki/RFC)."""
    prose_docs, prose_src = load_long_docs(max(2, num_docs), min_chars=max(8000, min_chars // 2), offline_only=offline_only)
    code_texts: List[str] = []
    wiki_texts: List[str] = []
    code_src = "procedural_unique_code"
    wiki_src = "procedural_unique_rfc"

    if not offline_only:
        # Open, ungated HF code datasets (no gated token required)
        for repo_id, split, keys in (
            ("Nan-Do/code-search-net-python", "train", ("code", "docstring")),
            ("iamtarun/python_code_instructions_18k_alpaca", "train", ("output", "instruction")),
            ("HuggingFaceH4/CodeAlpaca_20K", "train", ("completion", "prompt")),
        ):
            try:
                from datasets import load_dataset

                ds = load_dataset(repo_id, split=split, streaming=True)
                buf: List[str] = []
                need_per_doc = max(24000, min_chars)
                for row in ds:
                    txt_parts = [str(row.get(k, "")).strip() for k in keys if row.get(k)]
                    txt = "\n".join(p for p in txt_parts if p)
                    if len(txt) < 250:
                        continue
                    buf.append(txt)
                    if sum(len(x) for x in buf) >= need_per_doc:
                        code_texts.append("\n\n# --- FILE BOUNDARY ---\n\n".join(buf))
                        buf = []
                    if len(code_texts) >= num_docs:
                        break
                if code_texts:
                    code_src = f"hf:{repo_id}"
                    break
            except Exception:
                continue

        # Distinct modern encyclopedia domain (WikiText-103)
        try:
            from datasets import load_dataset

            ds_w = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation", streaming=True)
            w_buf: List[str] = []
            need_w = max(12000, min_chars // 2)
            for row in ds_w:
                t = str(row.get("text", "")).strip()
                if len(t) < 80:
                    continue
                w_buf.append(t)
                if sum(len(x) for x in w_buf) >= need_w:
                    wiki_texts.append("\n\n".join(w_buf))
                    w_buf = []
                if len(wiki_texts) >= num_docs:
                    break
            if wiki_texts:
                wiki_src = "hf:Salesforce/wikitext-103"
        except Exception:
            pass

    rng = random.Random(seed)
    docs: List[Dict[str, Any]] = []
    seg_len = max(4000, min_chars // 3)
    for i in range(max(1, num_docs)):
        prose_part = prose_docs[i % len(prose_docs)]["text"]
        # Ensure prose slice is distinct per doc_idx even on fallback
        p_off = (i * 1777) % max(1, max(1, len(prose_part) - seg_len))
        p_seg = prose_part[p_off : p_off + seg_len]

        if i < len(code_texts) and len(code_texts[i]) >= 2 * seg_len:
            c_seg_1 = code_texts[i][:seg_len]
            c_seg_2 = code_texts[i][seg_len : 2 * seg_len]
        elif i < len(code_texts):
            c_seg_1 = code_texts[i]
            c_seg_2 = _generate_unique_code_and_rfc_blocks(rng, seg_len, doc_idx=i * 2 + 1, kind="code")[:seg_len]
        else:
            c_seg_1 = _generate_unique_code_and_rfc_blocks(rng, seg_len, doc_idx=i * 2, kind="code")[:seg_len]
            c_seg_2 = _generate_unique_code_and_rfc_blocks(rng, seg_len, doc_idx=i * 2 + 1, kind="code")[:seg_len]

        if i < len(wiki_texts):
            w_seg = wiki_texts[i][:seg_len]
        else:
            w_seg = _generate_unique_code_and_rfc_blocks(rng, seg_len, doc_idx=i + 100, kind="rfc")[:seg_len]

        # Strictly non-overlapping 4-segment document: prose -> code_1 -> wiki/RFC -> code_2 (ZERO verbatim repeats)
        combined = (
            f"{p_seg}\n\n"
            f"### DOMAIN SHIFT 1: REPOSITORY CODE ###\n{c_seg_1}\n\n"
            f"### DOMAIN SHIFT 2: TECHNICAL ENCYCLOPEDIA / RFC ###\n{w_seg}\n\n"
            f"### DOMAIN SHIFT 3: CONTINUED REPOSITORY CODE ###\n{c_seg_2}"
        )
        docs.append(
            {
                "doc_id": f"domain_shift_{i}",
                "text": combined,
                "domain_segments": ["prose", "code_repo_part1", "wiki_or_rfc", "code_repo_part2"],
                "seed": rng.randint(1, 100000),
            }
        )
    return docs, f"{prose_src}+{code_src}+{wiki_src}"


def load_longbench_v2_items(
    max_items: int,
    *,
    offline_only: bool = False,
    seed: int = 2027,
) -> Tuple[List[Dict[str, Any]], str]:
    """Load real `THUDM/LongBench-v2` (or `THUDM/LongBench`) hard code/multi-doc QA items."""
    if not offline_only:
        try:
            from datasets import load_dataset

            ds = load_dataset("THUDM/LongBench-v2", split="train", streaming=True)
            items: List[Dict[str, Any]] = []
            for idx, row in enumerate(ds):
                domain = str(row.get("domain", "")).lower()
                # Prioritize hard code repo understanding & multi-document QA
                if domain and not any(k in domain for k in ("code", "multi", "long", "dialogue", "structured")):
                    continue
                ctx = str(row.get("context", "")).strip()
                q = str(row.get("question", "")).strip()
                ans = str(row.get("answer", "")).strip().upper()
                if not ctx or not q or ans not in ("A", "B", "C", "D"):
                    continue
                choices_txt = (
                    f"A. {row.get('choice_A', '')}\n"
                    f"B. {row.get('choice_B', '')}\n"
                    f"C. {row.get('choice_C', '')}\n"
                    f"D. {row.get('choice_D', '')}"
                )
                items.append(
                    {
                        "item_id": str(row.get("_id", f"lbv2_{idx}")),
                        "domain": domain or "longbench_v2",
                        "task_type": "mcq",
                        "context": ctx,
                        "question": f"{q}\n{choices_txt}\nRespond with a single letter (A, B, C, or D).\nAnswer:",
                        "expected": ans,
                    }
                )
                if len(items) >= max_items:
                    break
            if items:
                return items, "hf:THUDM/LongBench-v2"
        except Exception:
            pass

    # Deterministic offline fallback: multi-module code & multi-doc 2-hop reasoning MCQ
    rng = random.Random(seed + 701)
    modules = ["scheduler", "allocator", "checkpoint", "router", "verifier", "compactor", "arbiter", "dispatcher"]
    regions = ["us-west-2", "eu-central-1", "ap-east-1", "us-east-1"]
    fallback: List[Dict[str, Any]] = []
    base_prose = "\n\n".join(EMBEDDED_CORPUS_PARAGRAPHS)
    for i in range(max(1, max_items)):
        m1 = modules[i % len(modules)]
        m2 = modules[(i + 3) % len(modules)]
        gold_code = f"ERR-{rng.randint(100, 999)}-{regions[i % len(regions)]}"
        distractors = [f"ERR-{rng.randint(100, 999)}-{regions[(i + k) % len(regions)]}" for k in (1, 2, 3)]
        opts = [gold_code] + distractors
        rng.shuffle(opts)
        letters = ("A", "B", "C", "D")
        ans_letter = letters[opts.index(gold_code)]

        hop1 = f"\n[MODULE-MAP] Service `{m1}` delegates failover state recovery to handler `{m2}`.\n"
        hop2 = f"\n[HANDLER-SPEC] Handler `{m2}` emits canonical fault token `{gold_code}` on quorum loss.\n"
        noise = "\n".join(
            f"[AUDIT-NOTE-{j}] Service `{modules[(i + j) % len(modules)]}` logged status OK-{rng.randint(10, 99)}."
            for j in range(1, 16)
        )
        ctx = f"{base_prose}\n{hop1}\n{noise}\n{CODE_REPO_SNIPPETS[i % len(CODE_REPO_SNIPPETS)]}\n{hop2}\n{base_prose}"
        choices_txt = "\n".join(f"{l}. {v}" for l, v in zip(letters, opts))
        fallback.append(
            {
                "item_id": f"fallback_lb_{i}",
                "domain": "hard_code_multidoc_qa",
                "task_type": "mcq",
                "context": ctx,
                "question": (
                    f"Following the module delegation chain from `{m1}`, what canonical fault token is emitted on quorum loss?\n"
                    f"{choices_txt}\nRespond with a single letter (A, B, C, or D).\nAnswer:"
                ),
                "expected": ans_letter,
            }
        )
    return fallback, "fallback_hard_code_multidoc_qa"


def _fit_tokens_exact(
    tokenizer: Any,
    text_segments: Sequence[Tuple[str, float]],
    question_text: str,
    target_len: int,
    filler_pool: Sequence[int],
    *,
    pool_offset: int = 0,
) -> Tuple[torch.Tensor, int]:
    """Assemble exact-length token sequence with needles placed at specified fractional depths."""
    bos = getattr(tokenizer, "bos_token_id", None)
    prefix: List[int] = [int(bos)] if bos is not None else []
    q_ids = list(tokenizer.encode(question_text, add_special_tokens=False))
    seg_ids = [(list(tokenizer.encode(txt, add_special_tokens=False)), float(d)) for txt, d in text_segments]
    need_toks = sum(len(s) for s, _ in seg_ids)
    budget = int(target_len) - len(prefix) - need_toks - len(q_ids)

    if budget < 0:
        # Trim question or segments gracefully only in tiny synthetic tests
        trimmed_segs = []
        avail = max(8, int(target_len) - len(prefix) - len(q_ids))
        per_s = max(2, avail // max(1, len(seg_ids)))
        for s, d in seg_ids:
            trimmed_segs.append((s[:per_s], d))
        seg_ids = trimmed_segs
        need_toks = sum(len(s) for s, _ in seg_ids)
        budget = max(0, int(target_len) - len(prefix) - need_toks - len(q_ids))

    if filler_pool:
        n_p = len(filler_pool)
        st = int(pool_offset) % n_p
        reps = (budget // n_p) + 2
        f_toks = (list(filler_pool[st:]) + list(filler_pool) * reps)[:budget]
    else:
        unit = list(tokenizer.encode("System memory bandwidth and cache locality matter. ", add_special_tokens=False))
        f_toks = (unit * ((budget // max(1, len(unit))) + 2))[:budget]

    parts: List[int] = list(prefix)
    prev = 0
    for s, d in sorted(seg_ids, key=lambda x: x[1]):
        ins = max(prev, min(budget, int(round(budget * d))))
        parts.extend(f_toks[prev:ins])
        parts.extend(s)
        prev = ins
    parts.extend(f_toks[prev:])
    q_start = len(parts)
    parts.extend(q_ids)
    parts = parts[:target_len]
    if len(parts) < target_len:
        pad_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)
        parts.extend([pad_id] * (target_len - len(parts)))
    return torch.tensor(parts, dtype=torch.long), min(q_start, len(parts))


def build_hard_fork_qa_pair(
    tokenizer: Any,
    sample_idx: int,
    *,
    prefix_len: int,
    post_len: int,
    prose_token_pool: Sequence[int],
    seed: int = 2027,
) -> Dict[str, Any]:
    """Build a paired 2-branch conflicting-facts multi-hop fork QA benchmark item.

    Tests BOTH:
    1. Multi-hop post-fork override (eliminating Round 2's 100% single-hop ceiling):
       Shared prefix binds `Entity -> Relay_Old -> Stale_Code`, plus 8 confusable distractors.
       Branch A re-routes `Entity -> Relay_A -> Code_A`; Branch B re-routes `Entity -> Relay_B -> Code_B`.
    2. Exact zero-copy fork isolation: Branch A must NOT answer `Code_B` (cross-talk) or `Stale_Code`,
       and Branch B must NOT answer `Code_A` or `Stale_Code`.
    """
    rng = random.Random(int(seed) * 10007 + int(sample_idx) * 97)
    entities = ["Orion-Core", "Vega-Mesh", "Lyra-Bus", "Cygnus-Grid", "Draco-Hub", "Cetus-Link"]
    relays = ["Relay-North", "Relay-South", "Relay-East", "Relay-West", "Relay-Zenith", "Relay-Nadir"]
    entity = entities[sample_idx % len(entities)]
    r_old = relays[(sample_idx + 0) % len(relays)]
    r_a = relays[(sample_idx + 1) % len(relays)]
    r_b = relays[(sample_idx + 2) % len(relays)]

    stale_code = f"K{rng.randint(100000, 999999)}"
    code_a = f"K{rng.randint(100000, 999999)}"
    while code_a == stale_code:
        code_a = f"K{rng.randint(100000, 999999)}"
    code_b = f"K{rng.randint(100000, 999999)}"
    while code_b in (stale_code, code_a):
        code_b = f"K{rng.randint(100000, 999999)}"

    compact = (prefix_len < 512) or (post_len < 512)
    n_dist = 1 if compact else 8

    # Shared prefix: stale 2-hop binding + distractors
    pre_segs: List[Tuple[str, float]] = [
        (f"\n[PREFIX-ROUTE] Initial routing table assigns {entity} -> {r_old}.\n", 0.25),
        (f"\n[PREFIX-KEY] {r_old} currently holds authentication key {stale_code}.\n", 0.60),
    ]
    for d_i in range(n_dist):
        d_ent = f"{entities[(sample_idx + d_i + 1) % len(entities)]}-Sub{d_i}"
        d_rel = f"Relay-Aux{d_i}"
        pre_segs.append(
            (f"\n[PREFIX-DIST] {d_ent} routes via {d_rel} with key K{rng.randint(100000, 999999)}.\n", 0.1 + 0.08 * d_i)
        )
    prefix_ids, _ = _fit_tokens_exact(
        tokenizer, pre_segs, "", prefix_len, prose_token_pool, pool_offset=sample_idx * 3571
    )

    # Branch A post-fork: 2-hop update buried across separate chunks + conflicting distractors
    q_txt = (
        f"\nQuestion: After the latest post-fork routing override for {entity}, "
        f"follow its updated relay to find the current authentication key. Answer:"
    )
    segs_a: List[Tuple[str, float]] = [
        (f"\n[FORK-A-OVERRIDE] Override directive: {entity} is reassigned from {r_old} to {r_a}.\n", 0.18),
        (f"\n[FORK-A-KEY] Updated vault record: {r_a} now issues active authentication key {code_a}.\n", 0.72),
    ]
    segs_b: List[Tuple[str, float]] = [
        (f"\n[FORK-B-OVERRIDE] Override directive: {entity} is reassigned from {r_old} to {r_b}.\n", 0.22),
        (f"\n[FORK-B-KEY] Updated vault record: {r_b} now issues active authentication key {code_b}.\n", 0.76),
    ]
    for d_i in range(n_dist):
        segs_a.append(
            (f"\n[FORK-A-NOISE] Mirror node {r_old} archived obsolete key K{rng.randint(100000, 999999)}.\n", 0.30 + 0.05 * d_i)
        )
        segs_b.append(
            (f"\n[FORK-B-NOISE] Mirror node {r_old} archived obsolete key K{rng.randint(100000, 999999)}.\n", 0.30 + 0.05 * d_i)
        )

    post_a_ids, q_rel_a = _fit_tokens_exact(
        tokenizer, segs_a, q_txt, post_len, prose_token_pool, pool_offset=sample_idx * 3571 + 10007
    )
    post_b_ids, q_rel_b = _fit_tokens_exact(
        tokenizer, segs_b, q_txt, post_len, prose_token_pool, pool_offset=sample_idx * 3571 + 20011
    )

    return {
        "sample_idx": int(sample_idx),
        "entity": entity,
        "stale_code": stale_code,
        "prefix_ids": prefix_ids,
        "branch_a": {
            "post_ids": post_a_ids,
            "q_rel_start": q_rel_a,
            "expected": code_a,
            "crosstalk_target": code_b,
        },
        "branch_b": {
            "post_ids": post_b_ids,
            "q_rel_start": q_rel_b,
            "expected": code_b,
            "crosstalk_target": code_a,
        },
    }


# ---------------------------------------------------------------------------
# Multi-Family Model & Engine Loaders
# ---------------------------------------------------------------------------


def _list_checkpoint_keys(model_name_or_path: str) -> List[str]:
    """List tensor keys from local or HF safetensors index without loading tensor payloads."""
    try:
        local_dir = Path(model_name_or_path)
        if not local_dir.is_dir():
            from huggingface_hub import snapshot_download

            local_dir = Path(
                snapshot_download(
                    repo_id=model_name_or_path,
                    allow_patterns=["model.safetensors.index.json", "config.json"],
                )
            )
        idx_path = local_dir / "model.safetensors.index.json"
        if idx_path.exists():
            data = json.loads(idx_path.read_text(encoding="utf-8"))
            return list(data.get("weight_map", {}).keys())
        single = local_dir / "model.safetensors"
        if single.exists():
            from safetensors import safe_open

            with safe_open(str(single), framework="pt", device="cpu") as f:
                return list(f.keys())
    except Exception:
        pass
    return []


def load_family_model(
    model_family: str,
    model_name: str,
    *,
    device: torch.device,
    dtype: torch.dtype,
    synthetic: bool = False,
    seed: int = 99,
) -> Tuple[Any, DualPageConfig, List[Any], List[Optional[torch.Tensor]], Any, Dict[str, Any]]:
    """Load `mistral7b_nhs`, `llama8b_nhs`, or `qwen3_4b_ttt` once with dynamic HF inspection."""
    if model_family == "qwen3_4b_ttt":
        model, cfg, conv_w, proj_w, tok = load_shared_qwen3(
            model_name, device=device, dtype=dtype, synthetic=synthetic, seed=seed
        )
        return model, cfg, conv_w, proj_w, tok, {
            "model_family": model_family,
            "model_name": model_name,
            "synthetic": synthetic,
            "resolved_ttt_layers": list(cfg.ttt_layers),
            "resolved_ttt_inner_opt": cfg.ttt_inner_opt,
            "resolved_ttt_lr": cfg.ttt_lr,
        }

    if model_family == "llama8b_nhs":
        model, cfg, conv_w, proj_w, tok = load_shared_llama(
            model_name, device=device, dtype=dtype, synthetic=synthetic, seed=seed
        )
        return model, cfg, conv_w, proj_w, tok, {
            "model_family": model_family,
            "model_name": model_name,
            "synthetic": synthetic,
            "resolved_ttt_layers": list(cfg.ttt_layers),
            "resolved_ttt_inner_opt": cfg.ttt_inner_opt,
            "resolved_ttt_lr": cfg.ttt_lr,
        }

    # mistral7b_nhs (3rd real pretrained family: YoungXuan/Mistral-7B-v0.3-NHS)
    if synthetic:
        from transformers import MistralConfig, MistralForCausalLM

        torch.manual_seed(seed)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        hf_cfg = MistralConfig(
            vocab_size=512,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=2048,
            rms_norm_eps=1e-5,
            rope_theta=1_000_000.0,
            sliding_window=None,
            tie_word_embeddings=True,
        )
        dp_cfg, insp = infer_nhs_config_from_hf(
            hf_cfg,
            checkpoint_keys=[
                "model.layers.0.mlp.ttt_proj.weight",
                "model.layers.2.mlp.ttt_proj.weight",
            ],
            model_family="mistral7b_nhs",
            overrides={
                "chunk_size": 16,
                "max_batch_size": 16,
                "page_pool_size": 256,
                "max_pages_per_request": 32,
                "split_t": 2,
                "block_t": 4,
                "block_k": 32,
                "block_v": 32,
            },
        )
        model = MistralForCausalLM(hf_cfg).to(device=device, dtype=dtype).eval()
        scale_p = 1.0 / (dp_cfg.d_model ** 0.5)
        proj_w: List[Optional[torch.Tensor]] = [
            (torch.randn((dp_cfg.d_model, dp_cfg.d_model), generator=gen) * scale_p).to(device=device, dtype=dtype).contiguous()
            for _ in range(dp_cfg.num_ttt_layers)
        ]
        conv_w: List[Optional[torch.Tensor]] = [None] * dp_cfg.num_ttt_layers
        insp["synthetic"] = True
        insp["model_name"] = model_name
        return model, dp_cfg, conv_w, proj_w, SyntheticTokenizer(vocab_size=512), insp

    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    hf_cfg = AutoConfig.from_pretrained(model_name, trust_remote_code=False)
    ckpt_keys = _list_checkpoint_keys(model_name)
    dp_cfg, insp = infer_nhs_config_from_hf(hf_cfg, ckpt_keys, model_family="mistral7b_nhs")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        config=hf_cfg,
        torch_dtype=dtype,
    ).to(device=device, dtype=dtype).eval()
    conv_w_real, proj_w_real = load_llama_ttt_weights_from_checkpoint(
        model_name,
        dp_cfg.ttt_layers,
        load_conv=dp_cfg.ttt_conv,
        device=device,
        dtype=dtype,
    )
    insp["synthetic"] = False
    insp["model_name"] = model_name
    insp["loaded_proj_layers"] = sum(1 for p in proj_w_real if p is not None)
    return model, dp_cfg, conv_w_real, proj_w_real, tokenizer, insp


def _make_family_engine(
    model_family: str,
    model: Any,
    base_cfg: DualPageConfig,
    conv_w: Sequence[Any],
    proj_w: Sequence[Optional[torch.Tensor]],
    *,
    variant: str,
    chunk_size: int,
    max_kv_len: int,
    device: torch.device,
    dtype: torch.dtype,
    max_batch_size: int = 2,
    ttt_update_mode: str = "chunk_sgd",
) -> Any:
    """Create either `Qwen3DualPageEngine` or `LlamaTTTNTPDualPageEngine` for a variant."""
    max_pages = max(16, (max_kv_len // max(1, chunk_size)) + 8)
    pool_pages = max(32, max_pages * max_batch_size + 8)
    cfg = clone_config(
        base_cfg,
        chunk_size=chunk_size,
        max_batch_size=max_batch_size,
        page_pool_size=pool_pages,
        max_pages_per_request=max_pages,
        promotion_policy="always_dual",
    )
    if model_family == "qwen3_4b_ttt":
        b_map = {
            "static": "static_qwen3",
            "dualpage": "dualpage",
            "official_ttt": "official_seq_bf16",
            "official_oracle": "official_seq",
        }
        return Qwen3DualPageEngine(
            model=model,
            config=cfg,
            conv_w_layers=conv_w,
            proj_w_layers=proj_w,
            backend=b_map[variant],
            max_kv_len=max_kv_len,
            device=device,
            dtype=dtype,
        )

    # Mistral-7B-v0.3-NHS & Llama-3.1-8B-NHS both use LlamaTTTNTPDualPageEngine
    if ttt_update_mode == "closed_form_ridge":
        b_map_l = {
            "static": "static_llama",
            "dualpage": "dualpage_ridge",
            "official_ttt": "official_ridge_ref",
            "official_oracle": "official_ridge_ref",
        }
    else:
        b_map_l = {
            "static": "static_llama",
            "dualpage": "dualpage",
            "official_ttt": "official_seq_bf16",
            "official_oracle": "official_seq",
        }
    return LlamaTTTNTPDualPageEngine(
        model=model,
        config=cfg,
        proj_w_layers=proj_w,
        conv_w_layers=conv_w,
        backend=b_map_l[variant],
        max_kv_len=max_kv_len,
        device=device,
        dtype=dtype,
        ttt_update_mode=ttt_update_mode,
    )


# ---------------------------------------------------------------------------
# Evaluation Core Functions (Chunk NLL/PPL, Greedy Generation, Paired Fork)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _eval_streaming_chunk_nlls(
    model_family: str,
    model: Any,
    base_cfg: DualPageConfig,
    conv_w: Sequence[Any],
    proj_w: Sequence[Optional[torch.Tensor]],
    *,
    variant: str,
    chunk_size: int,
    doc_ids: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
    ttt_update_mode: str = "chunk_sgd",
    capture_last_logits: bool = False,
) -> Dict[str, Any]:
    """Compute causal next-token NLL per chunk across a long document."""
    clear_cuda_memory()
    total_len = int(doc_ids.shape[0])
    eng = _make_family_engine(
        model_family, model, base_cfg, conv_w, proj_w,
        variant=variant, chunk_size=chunk_size, max_kv_len=total_len + 32,
        device=device, dtype=dtype, max_batch_size=1, ttt_update_mode=ttt_update_mode,
    )
    chunk_nlls: List[float] = []
    chunk_counts: List[int] = []
    try:
        eng.register_request(0)
        if model_family == "qwen3_4b_ttt":
            last_logits, h_pre = eng.prefill(doc_ids.to(device), req_id=0, return_hidden_pre_norm=True)
        else:
            slot_id = eng._get_slot(0)
            is_ridge_eval = (
                eng.backend_name == "official_ridge_ref"
                or (
                    eng.backend_name in ("dualpage", "dualpage_ridge")
                    and getattr(eng, "ttt_update_mode", "chunk_sgd") == "closed_form_ridge"
                )
            )
            if is_ridge_eval:
                n_full_c = max(1, (total_len + chunk_size - 1) // chunk_size)
                n_ttt = eng.config.num_ttt_layers
                r_last_k = getattr(eng.ttt_backend, "ridge_last_k", None)
                r_shift = int(getattr(eng.ttt_backend, "ridge_shift", 1))
                keep_hist = (int(r_last_k) + max(0, r_shift)) if r_last_k is not None else None
                hist_dev = torch.device("cpu") if device.type == "cuda" else device
                z_hist: List[Optional[torch.Tensor]] = [None] * n_ttt
                t_hist: List[Optional[torch.Tensor]] = [None] * n_ttt
                h_chunks: List[torch.Tensor] = []
                slot_1 = torch.tensor([slot_id], device=device, dtype=torch.int32)

                for c_idx in range(n_full_c):
                    s0 = c_idx * chunk_size
                    s1 = min(total_len, (c_idx + 1) * chunk_size)
                    ids_c = doc_ids[s0:s1].unsqueeze(0).to(device)
                    input_embeds_c = eng.model.model.embed_tokens(ids_c)
                    hidden = input_embeds_c
                    new_z_c: List[torch.Tensor] = []
                    new_t_c: List[torch.Tensor] = []

                    for layer_idx, layer in enumerate(eng.model.model.layers):
                        residual = hidden
                        hidden = residual + eng._attention_prefill(
                            layer, layer_idx, layer.input_layernorm(hidden), slot_id, s0
                        )
                        residual = hidden
                        x = layer.post_attention_layernorm(hidden)
                        if layer_idx in eng.ttt_layer_to_idx:
                            t_idx = eng.ttt_layer_to_idx[layer_idx]
                            mlp = layer.mlp
                            z = (F.silu(mlp.gate_proj(x)) * mlp.up_proj(x)).squeeze(0)
                            target = (
                                x.squeeze(0)
                                if eng.config.ttt_target == "hidden_states"
                                else input_embeds_c.squeeze(0)
                            )
                            new_z_c.append(z.detach().to(hist_dev))
                            new_t_c.append(target.detach().to(hist_dev))
                            if c_idx == 0:
                                mlp_out = torch.matmul(z, eng.ttt_backend.w_down_0[t_idx].T)
                            elif eng.backend_name == "official_ridge_ref":
                                mlp_out = eng.ttt_backend.eval_sequence(0, t_idx, z)
                            else:
                                meta = eng.ttt_backend._get_meta(0)
                                n_comm = int(eng.ttt_backend.page_pool.num_committed_pages[slot_id].item())
                                pids = [
                                    int(eng.ttt_backend.page_pool.page_table[slot_id, p].item())
                                    for p in range(n_comm)
                                ]
                                ez, ey, ee = eng.ttt_backend._assemble_existing_chunks(t_idx, pids)
                                unscaled = eng.ttt_backend._eval_dual_unscaled(
                                    t_idx, meta.anchor_id, z, ez, ey, ee
                                )
                                mlp_out = eng.ttt_backend._apply_norm_preserve(
                                    t_idx, slot_1, unscaled
                                ).to(z.dtype)
                            hidden = residual + mlp_out.unsqueeze(0)
                        else:
                            hidden = residual + layer.mlp(x)
                    h_chunks.append(hidden[0].detach())

                    for t_idx in range(n_ttt):
                        zc = new_z_c[t_idx]
                        tc = new_t_c[t_idx]
                        z_cat = zc if z_hist[t_idx] is None else torch.cat([z_hist[t_idx], zc], dim=0)
                        t_cat = tc if t_hist[t_idx] is None else torch.cat([t_hist[t_idx], tc], dim=0)
                        if keep_hist is not None and z_cat.shape[0] > keep_hist:
                            z_cat = z_cat[-keep_hist:]
                            t_cat = t_cat[-keep_hist:]
                        z_hist[t_idx] = z_cat
                        t_hist[t_idx] = t_cat

                    if (c_idx < n_full_c - 1) or (n_full_c == 1):
                        if eng.backend_name == "official_ridge_ref":
                            eng.ttt_backend.fit_prefill(req_id=0, z_by_layer=z_hist, t_by_layer=t_hist)  # type: ignore[arg-type]
                        else:
                            eng.ttt_backend.commit_closed_form_ridge_prefill(
                                req_id=0, z_by_layer=z_hist, t_by_layer=t_hist  # type: ignore[arg-type]
                            )
                h_pre = torch.cat(h_chunks, dim=0)
            else:
                ids = doc_ids.unsqueeze(0).to(device)
                input_embeds = eng.model.model.embed_tokens(ids)
                hidden = input_embeds
                for layer_idx, layer in enumerate(eng.model.model.layers):
                    residual = hidden
                    hidden = residual + eng._attention_prefill(
                        layer, layer_idx, layer.input_layernorm(hidden), slot_id, 0
                    )
                    residual = hidden
                    x = layer.post_attention_layernorm(hidden)
                    if layer_idx in eng.ttt_layer_to_idx:
                        t_idx = eng.ttt_layer_to_idx[layer_idx]
                        mlp = layer.mlp
                        z = (F.silu(mlp.gate_proj(x)) * mlp.up_proj(x)).squeeze(0)
                        target = x.squeeze(0) if eng.config.ttt_target == "hidden_states" else input_embeds.squeeze(0)
                        if eng.backend_name == "static_llama":
                            mlp_out = torch.matmul(z, eng.ttt_backend.w_down_0[t_idx].T)
                        elif eng.backend_name in ("official_seq", "official_seq_bf16"):
                            mlp_out = eng.ttt_backend[t_idx].forward_sequence(z, target, req_id=0)
                        elif eng.backend_name in ("dualpage", "dualpage_ridge"):
                            mlp_out = eng._prefill_dualpage_single_layer(t_idx, 0, z, target)[0]
                        else:
                            mlp_out = torch.matmul(z, eng.ttt_backend.w_down_0[t_idx].T)
                        hidden = residual + mlp_out.unsqueeze(0)
                    else:
                        hidden = residual + layer.mlp(x)
                h_pre = hidden[0].detach()
            last_logits = eng.model.lm_head(eng.model.model.norm(h_pre[-1:]))

        normed_h = eng.model.model.norm(h_pre)
        lm_w = eng.model.lm_head.weight
        lm_b = getattr(eng.model.lm_head, "bias", None)
        n_chunks = max(1, total_len // chunk_size)
        targets = doc_ids.to(device)
        for c_idx in range(n_chunks):
            s0 = c_idx * chunk_size
            s1 = min(total_len, (c_idx + 1) * chunk_size)
            if s1 - s0 <= 1:
                continue
            sum_nll = 0.0
            cnt = 0
            for p0 in range(s0, s1 - 1, 128):
                p1 = min(s1 - 1, p0 + 128)
                lg_blk = F.linear(normed_h[p0:p1], lm_w, lm_b).float()
                sum_nll += float(F.cross_entropy(lg_blk, targets[p0 + 1 : p1 + 1], reduction="sum").item())
                cnt += (p1 - p0)
            chunk_nlls.append(sum_nll / max(1, cnt))
            chunk_counts.append(cnt)

        tot_cnt = sum(chunk_counts)
        mean_nll = sum(n * c for n, c in zip(chunk_nlls, chunk_counts)) / max(1, tot_cnt)
        res: Dict[str, Any] = {
            "mean_nll": round(mean_nll, 6),
            "ppl": round(float(math.exp(min(30.0, mean_nll))), 4),
            "chunk_nlls": [round(x, 6) for x in chunk_nlls],
            "chunk_ppls": [round(float(math.exp(min(30.0, x))), 4) for x in chunk_nlls],
            "num_chunks": len(chunk_nlls),
            "tokens_scored": tot_cnt,
            "actual_path": extract_actual_path(eng),
            "peak_vram_mb": round(get_peak_vram_mb(), 2),
        }
        if capture_last_logits:
            start_probe = min(max(0, total_len - 1), chunk_size)
            n_probe = min(16, max(1, total_len - start_probe))
            if n_probe <= 1:
                probe_idx = [total_len - 1]
            else:
                span = (total_len - 1) - start_probe
                probe_idx = sorted(
                    {start_probe + int(round(span * i / float(n_probe - 1))) for i in range(n_probe)}
                )
            idx_t = torch.tensor(probe_idx, device=device, dtype=torch.long)
            res["_last_logits"] = F.linear(normed_h.index_select(0, idx_t), lm_w, lm_b).detach().float().cpu()
        return res
    finally:
        eng.close()
        clear_cuda_memory()


@torch.no_grad()
def _greedy_generate(
    model_family: str,
    model: Any,
    base_cfg: DualPageConfig,
    conv_w: Sequence[Any],
    proj_w: Sequence[Optional[torch.Tensor]],
    *,
    variant: str,
    chunk_size: int,
    prompt_ids: torch.Tensor,
    gen_tokens: int,
    device: torch.device,
    dtype: torch.dtype,
    eos_id: Optional[int],
    ttt_update_mode: str = "chunk_sgd",
) -> Dict[str, Any]:
    clear_cuda_memory()
    max_kv = int(prompt_ids.shape[0]) + int(gen_tokens) + 32
    eng = _make_family_engine(
        model_family, model, base_cfg, conv_w, proj_w,
        variant=variant, chunk_size=chunk_size, max_kv_len=max_kv,
        device=device, dtype=dtype, max_batch_size=1, ttt_update_mode=ttt_update_mode,
    )
    try:
        eng.register_request(0)
        res = eng.generate_greedy(prompt_ids.to(device), max_new_tokens=gen_tokens, req_id=0, eos_token_id=eos_id)
        res["peak_vram_mb"] = round(get_peak_vram_mb(), 2)
        res["actual_path"] = extract_actual_path(eng)
        return res
    finally:
        eng.close()
        clear_cuda_memory()


@torch.no_grad()
def _run_paired_fork_variant(
    model_family: str,
    model: Any,
    base_cfg: DualPageConfig,
    conv_w: Sequence[Any],
    proj_w: Sequence[Optional[torch.Tensor]],
    *,
    variant: str,
    chunk_size: int,
    prefix_ids: torch.Tensor,
    post_a_ids: torch.Tensor,
    post_b_ids: torch.Tensor,
    gen_tokens: int,
    device: torch.device,
    dtype: torch.dtype,
    eos_id: Optional[int],
    ttt_update_mode: str = "chunk_sgd",
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run paired Branch A & Branch B from a shared prefix, testing real fork isolation."""
    clear_cuda_memory()
    p_len = int(prefix_ids.shape[0])
    max_kv = p_len + max(int(post_a_ids.shape[0]), int(post_b_ids.shape[0])) + int(gen_tokens) + 32

    def _decode_from_logits(eng: Any, rid: int, first_logits: torch.Tensor) -> Dict[str, Any]:
        next_tok = int(torch.argmax(first_logits[0]).item())
        gen_ids = [next_tok]
        hit_eos = eos_id is not None and next_tok == eos_id
        for _ in range(max(0, gen_tokens - 1)):
            if hit_eos:
                break
            lg = eng.decode_step(torch.tensor([next_tok], device=device, dtype=torch.long), [rid])
            next_tok = int(torch.argmax(lg[0]).item())
            gen_ids.append(next_tok)
            if eos_id is not None and next_tok == eos_id:
                hit_eos = True
                break
        return {"generated_ids": gen_ids, "hit_eos": hit_eos, "num_generated": len(gen_ids)}

    if variant == "prefix_only_ttt":
        # Prefill prefix with DualPage TTT, then freeze weights on static engine for both branches
        eng_pre = _make_family_engine(
            model_family, model, base_cfg, conv_w, proj_w,
            variant="dualpage", chunk_size=chunk_size, max_kv_len=max_kv,
            device=device, dtype=dtype, max_batch_size=1, ttt_update_mode=ttt_update_mode,
        )
        try:
            eng_pre.register_request(0)
            eng_pre.prefill(prefix_ids.to(device), req_id=0)
            frozen_w = [
                eng_pre.ttt_backend.get_effective_weight_fp32(0, t_idx).to(dtype).detach().clone()
                for t_idx in range(eng_pre.config.num_ttt_layers)
            ]
            kp = eng_pre.kv_cache.k_cache[:, 0:1, :, :p_len, :].clone()
            vp = eng_pre.kv_cache.v_cache[:, 0:1, :, :p_len, :].clone()
        finally:
            eng_pre.close()
            clear_cuda_memory()

        outs = []
        for post_ids in (post_a_ids, post_b_ids):
            eng_s = _make_family_engine(
                model_family, model, base_cfg, conv_w, proj_w,
                variant="static", chunk_size=chunk_size, max_kv_len=max_kv,
                device=device, dtype=dtype, max_batch_size=1,
            )
            try:
                eng_s.ttt_backend.w_down_0 = [w.clone() for w in frozen_w]
                eng_s.register_request(0)
                eng_s.kv_cache.k_cache[:, 0:1, :, :p_len, :].copy_(kp)
                eng_s.kv_cache.v_cache[:, 0:1, :, :p_len, :].copy_(vp)
                eng_s.kv_cache.seq_lens[0] = p_len
                lg = eng_s.prefill(post_ids.to(device), req_id=0)
                o = _decode_from_logits(eng_s, 0, lg)
                o["actual_path"] = "prefix_only_ttt_frozen_static"
                outs.append(o)
            finally:
                eng_s.close()
                clear_cuda_memory()
        return outs[0], outs[1]

    # Real fork isolation path: prefill prefix ONCE on req 0 -> fork_request(0, 1) -> diverge A & B!
    eng = _make_family_engine(
        model_family, model, base_cfg, conv_w, proj_w,
        variant=variant, chunk_size=chunk_size, max_kv_len=max_kv,
        device=device, dtype=dtype, max_batch_size=2, ttt_update_mode=ttt_update_mode,
    )
    try:
        eng.register_request(0)
        eng.prefill(prefix_ids.to(device), req_id=0)
        eng.fork_request(0, 1)
        lg_a = eng.prefill(post_a_ids.to(device), req_id=0)
        out_a = _decode_from_logits(eng, 0, lg_a)
        lg_b = eng.prefill(post_b_ids.to(device), req_id=1)
        out_b = _decode_from_logits(eng, 1, lg_b)
        path = extract_actual_path(eng)
        out_a["actual_path"] = path
        out_b["actual_path"] = path
        return out_a, out_b
    finally:
        eng.close()
        clear_cuda_memory()


def aggregate_quality_records_from_jsonl(
    rec_path: Path,
    model_family: str,
    *,
    seed: int = 2027,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Reconstruct complete `(parity_summary, benchmark_summaries)` from L1 JSONL on disk."""
    if not rec_path.exists():
        return {}, {}
    rows: List[Dict[str, Any]] = []
    with open(rec_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            with contextlib.suppress(json.JSONDecodeError):
                r = json.loads(line)
                if r.get("status") == "ok" and r.get("model_family") == model_family:
                    rows.append(r)

    parity_out: Dict[str, Any] = {}
    bms: Dict[str, Any] = {}

    # 1) parity_audit (latest)
    p_rows = [r for r in rows if r.get("benchmark") == "parity_audit"]
    if p_rows:
        last_p = p_rows[-1]
        parity_out = {
            k: v
            for k, v in last_p.items()
            if k not in ("schema_version", "model_family", "model_name", "benchmark", "item_id", "variant", "status")
        }

    # 2) domain_shift_ppl
    ds_rows = [r for r in rows if r.get("benchmark") == "domain_shift_ppl"]
    if ds_rows:
        by_var_nll: Dict[str, List[float]] = {}
        by_doc: Dict[str, Dict[str, Dict[str, Any]]] = {}
        for r in ds_rows:
            v = str(r["variant"])
            by_var_nll.setdefault(v, []).append(float(r["mean_nll"]))
            by_doc.setdefault(str(r["item_id"]), {})[v] = r
        late_gains: List[float] = []
        max_dnlls: List[float] = []
        for d_map in by_doc.values():
            if "static" in d_map and "dualpage" in d_map:
                st_c = d_map["static"].get("chunk_nlls") or []
                dp_c = d_map["dualpage"].get("chunk_nlls") or []
                half = max(1, len(st_c) // 2)
                if st_c[half:] and dp_c[half:]:
                    late_gains.append(
                        (sum(st_c[half:]) / len(st_c[half:])) - (sum(dp_c[half:]) / len(dp_c[half:]))
                    )
            if "official_ttt" in d_map and "dualpage" in d_map:
                r_c = d_map["official_ttt"].get("chunk_nlls") or []
                dp_c = d_map["dualpage"].get("chunk_nlls") or []
                diffs = [abs(float(a) - float(b)) for a, b in zip(dp_c, r_c)]
                if diffs:
                    max_dnlls.append(max(diffs))
        bms["domain_shift_ppl"] = {
            "dataset_source": ds_rows[-1].get("dataset_source"),
            "ppl_len": int(ds_rows[-1].get("context_len", 0)),
            "num_docs": len(by_doc),
            "mean_nll_by_variant": {
                v: round(sum(xs) / len(xs), 6) for v, xs in sorted(by_var_nll.items()) if xs
            },
            "late_chunks_nll_gain_vs_static": (
                round(sum(late_gains) / len(late_gains), 6) if late_gains else None
            ),
            "max_abs_delta_nll_dp_vs_official": round(max(max_dnlls), 6) if max_dnlls else None,
        }

    # 3) longbench_v2
    lb_rows = [r for r in rows if r.get("benchmark") == "longbench_v2"]
    if lb_rows:
        by_item: Dict[str, Dict[str, Dict[str, Any]]] = {}
        by_var_sc: Dict[str, List[float]] = {}
        for r in lb_rows:
            v = str(r["variant"])
            by_var_sc.setdefault(v, []).append(float(r["score"]))
            by_item.setdefault(str(r["item_id"]), {})[v] = r
        mean_lb = {v: round(sum(xs) / len(xs), 6) for v, xs in sorted(by_var_sc.items()) if xs}
        paired_keys = sorted(k for k, m in by_item.items() if "dualpage" in m and "static" in m)
        lb_delta = (
            round(mean_lb["dualpage"] - mean_lb["static"], 6)
            if ("dualpage" in mean_lb and "static" in mean_lb)
            else None
        )
        lb_boot = (
            paired_bootstrap_ci(
                [float(by_item[k]["dualpage"]["score"]) for k in paired_keys],
                [float(by_item[k]["static"]["score"]) for k in paired_keys],
                n_boot=2000,
                seed=seed,
            )
            if paired_keys
            else None
        )
        lb_mcnemar = (
            exact_mcnemar_pvalue(
                [bool(by_item[k]["dualpage"].get("exact_pass", False)) for k in paired_keys],
                [bool(by_item[k]["static"].get("exact_pass", False)) for k in paired_keys],
            )
            if paired_keys
            else None
        )
        bms["longbench_v2"] = {
            "dataset_source": lb_rows[-1].get("dataset_source"),
            "num_items": len(by_item),
            "mean_score_by_variant": mean_lb,
            "ttt_minus_static_acc": lb_delta,
            "paired_bootstrap_dp_vs_static": lb_boot,
            "mcnemar_dp_vs_static": lb_mcnemar,
        }

    # 4) hard_fork_qa
    fk_rows = [r for r in rows if r.get("benchmark") == "hard_fork_qa"]
    if fk_rows:
        by_var_acc: Dict[str, List[float]] = {}
        by_var_ct: Dict[str, List[float]] = {}
        pair_ids: set[str] = set()
        for r in fk_rows:
            v = str(r["variant"])
            pair_ids.add(str(r["item_id"]))
            by_var_acc.setdefault(v, []).append(float(r["pair_accuracy"]))
            by_var_ct.setdefault(v, []).append(float(r.get("crosstalk_rate", 0.0)))
        mean_fk = {v: round(sum(xs) / len(xs), 6) for v, xs in sorted(by_var_acc.items()) if xs}
        ct_fk = {v: round(sum(xs) / len(xs), 6) for v, xs in sorted(by_var_ct.items()) if xs}
        fk_delta = (
            round(mean_fk["dualpage"] - mean_fk["static"], 6)
            if ("dualpage" in mean_fk and "static" in mean_fk)
            else None
        )
        bms["hard_fork_qa"] = {
            "num_pairs": len(pair_ids),
            "prefix_len": int(fk_rows[-1].get("prefix_len", 0)),
            "post_len": int(fk_rows[-1].get("post_len", 0)),
            "mean_acc_by_variant": mean_fk,
            "crosstalk_rate_by_variant": ct_fk,
            "dualpage_crosstalk_rate": ct_fk.get("dualpage", 0.0),
            "ttt_minus_static_acc": fk_delta,
            "bootstrap_ci_dualpage": (
                bootstrap_ci(by_var_acc["dualpage"]) if by_var_acc.get("dualpage") else None
            ),
        }

    return parity_out, bms


# ---------------------------------------------------------------------------
# Main Driver (Parity Audit, Domain-Shift PPL, LongBench-v2, Hard Fork QA)
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="DualPage Round 4 Block 3B: Multi-Family Pretrained TTT Quality & High-Discrimination Benchmarks"
    )
    mode_grp = parser.add_mutually_exclusive_group()
    mode_grp.add_argument("--scout", action="store_true", default=False, help="Fast small-sample scout with stop-loss gate")
    mode_grp.add_argument("--full", action="store_true", default=False, help="Full 16K-32K multi-family evaluation")
    parser.add_argument("--model-family", type=str, default="mistral7b_nhs", choices=VALID_FAMILIES)
    parser.add_argument("--model", type=str, default=None, help="HF repo or local path (defaults per --model-family)")
    parser.add_argument("--benchmarks", type=str, default=",".join(VALID_BENCHMARKS))
    parser.add_argument("--ttt-update-mode", type=str, default="chunk_sgd", choices=("chunk_sgd", "closed_form_ridge"))
    parser.add_argument("--out-dir", type=str, default="results/round4/r4_multifamily_quality")
    parser.add_argument("--ppl-len", type=int, default=None)
    parser.add_argument("--longbench-len", type=int, default=None)
    parser.add_argument("--fork-prefix-len", type=int, default=None)
    parser.add_argument("--fork-post-len", type=int, default=None)
    parser.add_argument("--chunk-size", type=int, default=None)
    parser.add_argument("--n-domain-docs", type=int, default=None)
    parser.add_argument("--n-longbench", type=int, default=None)
    parser.add_argument("--n-hard-fork", type=int, default=None)
    parser.add_argument("--gen-tokens", type=int, default=None)
    parser.add_argument("--offline-datasets", action="store_true", default=False)
    parser.add_argument("--synthetic", action="store_true", default=False)
    parser.add_argument("--max-batch-seconds", "--wall-budget-s", dest="max_batch_seconds", type=float, default=None)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", type=str, default="bfloat16")
    args = parser.parse_args()

    run_profile = "full" if args.full else "scout"
    pdef = dict(MODE_DEFAULTS[run_profile])
    if args.synthetic:
        pdef.update(SYNTHETIC_DEFAULTS)

    model_name = args.model or FAMILY_DEFAULT_MODELS[args.model_family]
    benchmarks = parse_str_list(args.benchmarks, list(VALID_BENCHMARKS))
    for bm in benchmarks:
        if bm not in VALID_BENCHMARKS:
            raise ValueError(f"Unknown benchmark {bm!r}; valid={VALID_BENCHMARKS}")

    chunk_size = int(pdef["chunk_size"] if args.chunk_size is None else args.chunk_size)
    ppl_len = int(pdef["ppl_len"] if args.ppl_len is None else args.ppl_len)
    lb_len = int(pdef["longbench_len"] if args.longbench_len is None else args.longbench_len)
    fork_pre = int(pdef["fork_prefix_len"] if args.fork_prefix_len is None else args.fork_prefix_len)
    fork_post = int(pdef["fork_post_len"] if args.fork_post_len is None else args.fork_post_len)
    n_domain = int(pdef["n_domain_docs"] if args.n_domain_docs is None else args.n_domain_docs)
    n_lb = int(pdef["n_longbench"] if args.n_longbench is None else args.n_longbench)
    n_fork = int(pdef["n_hard_fork"] if args.n_hard_fork is None else args.n_hard_fork)
    gen_tokens = int(pdef["gen_tokens"] if args.gen_tokens is None else args.gen_tokens)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rec_path = out_dir / "r4_quality_records.jsonl"
    gen_path = out_dir / "r4_quality_generations.jsonl.gz"

    device = torch.device(args.device)
    dtype = dtype_from_str(args.dtype)
    budget = WallBudget(
        float(args.max_batch_seconds)
        if args.max_batch_seconds is not None
        else (480.0 if device.type == "cuda" else 0.0)
    )

    model, base_cfg, conv_w, proj_w, tokenizer, model_insp = load_family_model(
        args.model_family, model_name, device=device, dtype=dtype, synthetic=args.synthetic, seed=args.seed
    )
    eos_id = getattr(tokenizer, "eos_token_id", None)
    offline_ds = bool(args.offline_datasets or args.synthetic)

    key_fields = ("model_family", "benchmark", "item_id", "variant", "context_len")
    done_keys = load_completed_keys(rec_path, key_fields) if args.resume else set()

    parity_summary: Dict[str, Any] = {}
    benchmark_summaries: Dict[str, Any] = {}
    newly_written = 0

    try:
        # 1) Exact Parity Audit (DualPage vs Official Dense TTT vs Static)
        if "parity_audit" in benchmarks and not budget.check_exhausted(reserve_s=15.0):
            audit_len = min(ppl_len, max(chunk_size * 3, 64 if args.synthetic else 4096))
            docs_p, _ = build_domain_shift_documents(1, min_chars=audit_len * 6, offline_only=offline_ds, seed=args.seed)
            toks_raw = tokenizer.encode(docs_p[0]["text"], add_special_tokens=False)
            if len(toks_raw) < audit_len:
                toks_raw = (toks_raw * ((audit_len // max(1, len(toks_raw))) + 2))[:audit_len]
            audit_ids = torch.tensor(toks_raw[:audit_len], dtype=torch.long)

            ref_variant = "official_ttt" if args.ttt_update_mode == "closed_form_ridge" else "official_oracle"
            st_res = _eval_streaming_chunk_nlls(
                args.model_family, model, base_cfg, conv_w, proj_w,
                variant="static", chunk_size=chunk_size, doc_ids=audit_ids,
                device=device, dtype=dtype, ttt_update_mode=args.ttt_update_mode, capture_last_logits=True,
            )
            ref_res = _eval_streaming_chunk_nlls(
                args.model_family, model, base_cfg, conv_w, proj_w,
                variant=ref_variant, chunk_size=chunk_size, doc_ids=audit_ids,
                device=device, dtype=dtype, ttt_update_mode=args.ttt_update_mode, capture_last_logits=True,
            )
            dp_res = _eval_streaming_chunk_nlls(
                args.model_family, model, base_cfg, conv_w, proj_w,
                variant="dualpage", chunk_size=chunk_size, doc_ids=audit_ids,
                device=device, dtype=dtype, ttt_update_mode=args.ttt_update_mode, capture_last_logits=True,
            )

            # Forced-step greedy token match check over short continuation
            g_dp = _greedy_generate(
                args.model_family, model, base_cfg, conv_w, proj_w,
                variant="dualpage", chunk_size=chunk_size, prompt_ids=audit_ids,
                gen_tokens=min(16, gen_tokens), device=device, dtype=dtype, eos_id=eos_id,
                ttt_update_mode=args.ttt_update_mode,
            )
            g_ref = _greedy_generate(
                args.model_family, model, base_cfg, conv_w, proj_w,
                variant=ref_variant, chunk_size=chunk_size, prompt_ids=audit_ids,
                gen_tokens=min(16, gen_tokens), device=device, dtype=dtype, eos_id=eos_id,
                ttt_update_mode=args.ttt_update_mode,
            )

            parity_summary = compute_parity_metrics(
                dp_res["_last_logits"],
                ref_res["_last_logits"],
                st_res["_last_logits"],
                chunk_nlls_dp=dp_res["chunk_nlls"],
                chunk_nlls_ref=ref_res["chunk_nlls"],
                chunk_nlls_static=st_res["chunk_nlls"],
                tokens_dp=g_dp["generated_ids"],
                tokens_ref=g_ref["generated_ids"],
            )
            parity_summary.update(
                {
                    "audit_len": audit_len,
                    "static_mean_nll": st_res["mean_nll"],
                    "official_ttt_mean_nll": ref_res["mean_nll"],
                    "dualpage_mean_nll": dp_res["mean_nll"],
                    "dualpage_path": dp_res["actual_path"],
                    "official_path": ref_res["actual_path"],
                }
            )
            rec = {
                "schema_version": SCHEMA_VERSION,
                "model_family": args.model_family,
                "model_name": model_name,
                "benchmark": "parity_audit",
                "item_id": "parity_0",
                "variant": "dualpage_vs_official",
                "context_len": audit_len,
                "status": "ok",
                **parity_summary,
            }
            append_jsonl(rec_path, rec)
            newly_written += 1
            print(
                f"[R4Parity:{args.model_family}] max|dNLL|={parity_summary['max_abs_delta_nll']:.6f} "
                f"delta_cos={parity_summary['delta_cosine']:.6f} tok_match={parity_summary['token_match_rate']:.3f} "
                f"static-dp_NLL={parity_summary['static_minus_dp_nll']}",
                flush=True,
            )

        # 2) Domain-Shift Streaming PPL (TIDE Fig. 11 style)
        if "domain_shift_ppl" in benchmarks and not budget.check_exhausted(reserve_s=15.0):
            docs, doc_src = build_domain_shift_documents(
                n_domain, min_chars=ppl_len * 6, offline_only=offline_ds, seed=args.seed
            )
            variants_ppl = ("static", "official_ttt", "dualpage")
            nll_by_var: Dict[str, List[float]] = {v: [] for v in variants_ppl}
            late_gain_list: List[float] = []
            max_dnll_dp_ref: List[float] = []

            for d_obj in docs:
                if budget.check_exhausted(reserve_s=15.0):
                    break
                toks_raw = tokenizer.encode(d_obj["text"], add_special_tokens=False)
                if len(toks_raw) < ppl_len:
                    toks_raw = (toks_raw * ((ppl_len // max(1, len(toks_raw))) + 2))[:ppl_len]
                doc_ids = torch.tensor(toks_raw[:ppl_len], dtype=torch.long)

                per_var_res: Dict[str, Dict[str, Any]] = {}
                for var in variants_ppl:
                    rkey = (args.model_family, "domain_shift_ppl", d_obj["doc_id"], var, ppl_len)
                    if rkey in done_keys:
                        continue
                    res_p = _eval_streaming_chunk_nlls(
                        args.model_family, model, base_cfg, conv_w, proj_w,
                        variant=var, chunk_size=chunk_size, doc_ids=doc_ids,
                        device=device, dtype=dtype, ttt_update_mode=args.ttt_update_mode,
                    )
                    per_var_res[var] = res_p
                    nll_by_var[var].append(float(res_p["mean_nll"]))
                    rec = {
                        "schema_version": SCHEMA_VERSION,
                        "model_family": args.model_family,
                        "model_name": model_name,
                        "benchmark": "domain_shift_ppl",
                        "dataset_source": doc_src,
                        "item_id": d_obj["doc_id"],
                        "variant": var,
                        "context_len": ppl_len,
                        "chunk_size": chunk_size,
                        "mean_nll": res_p["mean_nll"],
                        "ppl": res_p["ppl"],
                        "chunk_nlls": res_p["chunk_nlls"],
                        "chunk_ppls": res_p["chunk_ppls"],
                        "actual_path": res_p["actual_path"],
                        "peak_vram_mb": res_p["peak_vram_mb"],
                        "status": "ok",
                    }
                    append_jsonl(rec_path, rec)
                    done_keys.add(rkey)
                    newly_written += 1

                if "static" in per_var_res and "dualpage" in per_var_res:
                    st_c = per_var_res["static"]["chunk_nlls"]
                    dp_c = per_var_res["dualpage"]["chunk_nlls"]
                    half = max(1, len(st_c) // 2)
                    late_st = sum(st_c[half:]) / float(max(1, len(st_c[half:])))
                    late_dp = sum(dp_c[half:]) / float(max(1, len(dp_c[half:])))
                    late_gain_list.append(late_st - late_dp)
                if "official_ttt" in per_var_res and "dualpage" in per_var_res:
                    r_c = per_var_res["official_ttt"]["chunk_nlls"]
                    dp_c = per_var_res["dualpage"]["chunk_nlls"]
                    diffs = [abs(a - b) for a, b in zip(dp_c, r_c)]
                    if diffs:
                        max_dnll_dp_ref.append(max(diffs))

            benchmark_summaries["domain_shift_ppl"] = {
                "dataset_source": doc_src,
                "ppl_len": ppl_len,
                "num_docs": len(docs),
                "mean_nll_by_variant": {
                    v: round(sum(xs) / len(xs), 6) if xs else None for v, xs in nll_by_var.items()
                },
                "late_chunks_nll_gain_vs_static": (
                    round(sum(late_gain_list) / len(late_gain_list), 6) if late_gain_list else None
                ),
                "max_abs_delta_nll_dp_vs_official": round(max(max_dnll_dp_ref), 6) if max_dnll_dp_ref else None,
            }

        # 3) LongBench-v2 Hard Long-Context Code & Multi-Doc QA
        if "longbench_v2" in benchmarks and not budget.check_exhausted(reserve_s=15.0):
            lb_items, lb_src = load_longbench_v2_items(n_lb, offline_only=offline_ds, seed=args.seed)
            variants_lb = ("static", "official_ttt", "dualpage")
            scores_lb: Dict[str, List[float]] = {v: [] for v in variants_lb}
            passes_lb: Dict[str, List[bool]] = {v: [] for v in variants_lb}

            for item in lb_items:
                if budget.check_exhausted(reserve_s=15.0):
                    break
                ctx_ids = tokenizer.encode(item["context"], add_special_tokens=False)
                q_ids = tokenizer.encode("\n" + item["question"], add_special_tokens=False)
                ctx_budget = max(16, lb_len - len(q_ids))
                if len(ctx_ids) > ctx_budget:
                    # Keep head + tail of long document so both early definitions & late facts remain
                    half_b = ctx_budget // 2
                    ctx_ids = ctx_ids[:half_b] + ctx_ids[-(ctx_budget - half_b):]
                prompt_ids = torch.tensor(ctx_ids + q_ids, dtype=torch.long)

                for var in variants_lb:
                    rkey = (args.model_family, "longbench_v2", item["item_id"], var, int(prompt_ids.shape[0]))
                    if rkey in done_keys:
                        continue
                    g_res = _greedy_generate(
                        args.model_family, model, base_cfg, conv_w, proj_w,
                        variant=var, chunk_size=chunk_size, prompt_ids=prompt_ids,
                        gen_tokens=gen_tokens, device=device, dtype=dtype, eos_id=eos_id,
                        ttt_update_mode=args.ttt_update_mode,
                    )
                    decoded = tokenizer.decode(g_res["generated_ids"], skip_special_tokens=True)
                    sc, ok, extracted = score_longbench_response(
                        decoded, item["expected"], task_type=item["task_type"]
                    )
                    degen = detect_degeneration(g_res["generated_ids"], eos_token_id=eos_id)
                    scores_lb[var].append(sc)
                    passes_lb[var].append(ok)
                    rec = {
                        "schema_version": SCHEMA_VERSION,
                        "model_family": args.model_family,
                        "model_name": model_name,
                        "benchmark": "longbench_v2",
                        "dataset_source": lb_src,
                        "domain": item["domain"],
                        "item_id": item["item_id"],
                        "variant": var,
                        "context_len": int(prompt_ids.shape[0]),
                        "score": sc,
                        "exact_pass": ok,
                        "extracted_answer": extracted,
                        "expected": item["expected"],
                        "is_degenerate": degen["is_degenerate"],
                        "actual_path": g_res["actual_path"],
                        "peak_vram_mb": g_res["peak_vram_mb"],
                        "status": "ok",
                    }
                    append_jsonl(rec_path, rec)
                    append_jsonl_gz(
                        gen_path,
                        {
                            "model_family": args.model_family,
                            "benchmark": "longbench_v2",
                            "item_id": item["item_id"],
                            "variant": var,
                            "expected": item["expected"],
                            "generated_ids": g_res["generated_ids"],
                            "decoded_text": decoded,
                            "score": sc,
                        },
                    )
                    done_keys.add(rkey)
                    newly_written += 1

            mean_lb = {v: round(sum(xs) / len(xs), 6) if xs else None for v, xs in scores_lb.items()}
            lb_delta = (
                round(mean_lb["dualpage"] - mean_lb["static"], 6)
                if (mean_lb.get("dualpage") is not None and mean_lb.get("static") is not None)
                else None
            )
            lb_paired = (
                paired_bootstrap_ci(scores_lb["dualpage"], scores_lb["static"], n_boot=2000, seed=args.seed)
                if (len(scores_lb["dualpage"]) == len(scores_lb["static"]) and len(scores_lb["dualpage"]) > 0)
                else None
            )
            lb_mcnemar = (
                exact_mcnemar_pvalue(passes_lb["dualpage"], passes_lb["static"])
                if (len(passes_lb["dualpage"]) == len(passes_lb["static"]) and len(passes_lb["dualpage"]) > 0)
                else None
            )
            benchmark_summaries["longbench_v2"] = {
                "dataset_source": lb_src,
                "num_items": len(lb_items),
                "mean_score_by_variant": mean_lb,
                "ttt_minus_static_acc": lb_delta,
                "paired_bootstrap_dp_vs_static": lb_paired,
                "mcnemar_dp_vs_static": lb_mcnemar,
            }

        # 4) Hard 16K-32K Multi-Hop Conflicting-Facts Paired Fork QA
        if "hard_fork_qa" in benchmarks and not budget.check_exhausted(reserve_s=15.0):
            prose_docs, prose_src = load_long_docs(4, min_chars=(fork_pre + fork_post) * 6, offline_only=offline_ds)
            prose_pool: List[int] = []
            for pd in prose_docs:
                prose_pool.extend(tokenizer.encode(pd["text"], add_special_tokens=False))
            variants_fork = ("static", "prefix_only_ttt", "official_ttt", "dualpage")
            fork_scores: Dict[str, List[float]] = {v: [] for v in variants_fork}
            fork_passes: Dict[str, List[bool]] = {v: [] for v in variants_fork}
            fork_crosstalk: Dict[str, List[int]] = {v: [] for v in variants_fork}
            fork_stale: Dict[str, List[int]] = {v: [] for v in variants_fork}

            for s_idx in range(n_fork):
                if budget.check_exhausted(reserve_s=15.0):
                    break
                pair = build_hard_fork_qa_pair(
                    tokenizer,
                    s_idx,
                    prefix_len=fork_pre,
                    post_len=fork_post,
                    prose_token_pool=prose_pool,
                    seed=args.seed,
                )
                tot_len = fork_pre + fork_post
                for var in variants_fork:
                    rkey = (args.model_family, "hard_fork_qa", f"fork_pair_{s_idx}", var, tot_len)
                    if rkey in done_keys:
                        continue
                    out_a, out_b = _run_paired_fork_variant(
                        args.model_family, model, base_cfg, conv_w, proj_w,
                        variant=var, chunk_size=chunk_size,
                        prefix_ids=pair["prefix_ids"],
                        post_a_ids=pair["branch_a"]["post_ids"],
                        post_b_ids=pair["branch_b"]["post_ids"],
                        gen_tokens=gen_tokens, device=device, dtype=dtype, eos_id=eos_id,
                        ttt_update_mode=args.ttt_update_mode,
                    )
                    for b_tag, b_out, b_spec in (
                        ("A", out_a, pair["branch_a"]),
                        ("B", out_b, pair["branch_b"]),
                    ):
                        dec = tokenizer.decode(b_out["generated_ids"], skip_special_tokens=True)
                        low_d = dec.lower()
                        hit_gold = b_spec["expected"].lower() in low_d
                        hit_ct = b_spec["crosstalk_target"].lower() in low_d
                        hit_stale = pair["stale_code"].lower() in low_d
                        sc = 1.0 if (hit_gold and not hit_ct) else 0.0
                        fork_scores[var].append(sc)
                        fork_passes[var].append(bool(sc >= 1.0))
                        fork_crosstalk[var].append(1 if hit_ct else 0)
                        fork_stale[var].append(1 if hit_stale else 0)
                        append_jsonl_gz(
                            gen_path,
                            {
                                "model_family": args.model_family,
                                "benchmark": "hard_fork_qa",
                                "item_id": f"fork_pair_{s_idx}_{b_tag}",
                                "variant": var,
                                "expected": b_spec["expected"],
                                "crosstalk_target": b_spec["crosstalk_target"],
                                "stale_code": pair["stale_code"],
                                "generated_ids": b_out["generated_ids"],
                                "decoded_text": dec,
                                "score": sc,
                                "crosstalk_hit": hit_ct,
                                "stale_hit": hit_stale,
                            },
                        )

                    pair_acc = sum(fork_scores[var][-2:]) / 2.0
                    pair_ct = sum(fork_crosstalk[var][-2:]) / 2.0
                    rec = {
                        "schema_version": SCHEMA_VERSION,
                        "model_family": args.model_family,
                        "model_name": model_name,
                        "benchmark": "hard_fork_qa",
                        "prose_source": prose_src,
                        "item_id": f"fork_pair_{s_idx}",
                        "variant": var,
                        "context_len": tot_len,
                        "prefix_len": fork_pre,
                        "post_len": fork_post,
                        "pair_accuracy": round(pair_acc, 4),
                        "crosstalk_rate": round(pair_ct, 4),
                        "actual_path": out_a["actual_path"],
                        "status": "ok",
                    }
                    append_jsonl(rec_path, rec)
                    done_keys.add(rkey)
                    newly_written += 1

            mean_fork = {v: round(sum(xs) / len(xs), 6) if xs else None for v, xs in fork_scores.items()}
            ct_fork = {v: round(sum(xs) / len(xs), 6) if xs else 0.0 for v, xs in fork_crosstalk.items()}
            fork_delta = (
                round(mean_fork["dualpage"] - mean_fork["static"], 6)
                if (mean_fork.get("dualpage") is not None and mean_fork.get("static") is not None)
                else None
            )
            benchmark_summaries["hard_fork_qa"] = {
                "num_pairs": n_fork,
                "prefix_len": fork_pre,
                "post_len": fork_post,
                "mean_acc_by_variant": mean_fork,
                "crosstalk_rate_by_variant": ct_fork,
                "dualpage_crosstalk_rate": ct_fork.get("dualpage", 0.0),
                "ttt_minus_static_acc": fork_delta,
                "bootstrap_ci_dualpage": bootstrap_ci(fork_scores["dualpage"]) if fork_scores["dualpage"] else None,
            }
    finally:
        release_model_obj(model)

    # Resume-safe rebuild of summaries from complete L1 JSONL on disk
    disk_parity, disk_bms = aggregate_quality_records_from_jsonl(
        rec_path, args.model_family, seed=args.seed
    )
    if not parity_summary and disk_parity:
        parity_summary = disk_parity
    for bm_name, bm_val in disk_bms.items():
        benchmark_summaries[bm_name] = bm_val

    scout_gate: Optional[Dict[str, Any]] = None
    if run_profile == "scout":
        scout_gate = evaluate_scout_stop_loss(parity_summary, benchmark_summaries)
        write_json(out_dir / "r4_scout_gate.json", scout_gate)
        print(
            f"[R4ScoutGate:{args.model_family}] decision={scout_gate['decision']} | {scout_gate['reason']}",
            flush=True,
        )

    summary = {
        "schema_version": SCHEMA_VERSION,
        "profile": run_profile,
        "meta": collect_run_metadata(
            {
                "args": vars(args),
                "model_inspection": model_insp,
                "resolved_chunk_size": chunk_size,
                "resolved_ppl_len": ppl_len,
                "resolved_longbench_len": lb_len,
                "resolved_fork_prefix_len": fork_pre,
                "resolved_fork_post_len": fork_post,
            }
        ),
        "newly_written": newly_written,
        "parity_summary": parity_summary,
        "benchmark_summaries": benchmark_summaries,
        "scout_gate": scout_gate,
        "budget": budget.to_dict(),
    }
    write_json(out_dir / "r4_quality_summary.json", summary)
    print(
        f"[R4Quality:{args.model_family}:{run_profile}] Done newly={newly_written} "
        f"elapsed={budget.elapsed_s():.2f}s -> {out_dir}"
    )


if __name__ == "__main__":
    main()
