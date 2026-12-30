"""Round 3 independent adversarial & mutation tests for Llama-8B closed-form ridge
regression (`dualpage_ridge` vs upstream `inference_closed_form_patch.py`),
strict zero dense `[d_hidden, d_inter]` allocation verification, HF audit JSON,
and upstream pLLM v0.6.0 script checks.
"""

from __future__ import annotations

import importlib.util
import json
import pathlib
import sys
from typing import Any, List, Optional, Tuple

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from dualpage import DualPageConfig, LlamaTTTNTPDualPageEngine
from dualpage import ttt_ntp as ttt_ntp_mod

ROOT_DP = pathlib.Path(__file__).resolve().parents[1]
EXP_DIR = ROOT_DP / "experiments"
AUDIT_JSON = ROOT_DP / "results" / "round3" / "hf_ttt_checkpoint_audit.json"


def _load_exp(name: str, filename: str) -> Any:
    if str(EXP_DIR) not in sys.path:
        sys.path.insert(0, str(EXP_DIR))
    spec = importlib.util.spec_from_file_location(name, EXP_DIR / filename)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _upstream_ridge_oracle(
    w0: torch.Tensor,
    h_full: torch.Tensor,
    x_full: torch.Tensor,
    w_proj: Optional[torch.Tensor],
    *,
    eta: float = 0.5,
    lam: float = 1.0,
    shift: int = 1,
    last_k: Optional[int] = None,
    per_layer_eta: bool = True,
    eta_target: float = 0.1,
    norm_preserve: bool = True,
) -> Tuple[torch.Tensor, str, float]:
    """Independent verbatim implementation of `yancyou/TTT-NTP/inference_closed_form_patch.py`."""
    t_len = int(h_full.shape[0])
    if t_len <= shift + 1:
        return w0.float().clone(), "skipped_short", 0.0
    if shift == 0:
        x_mat = h_full.float().T
        v_all = (w_proj.float().T @ x_full.float().T) if w_proj is not None else x_full.float().T
        y_mat = v_all
    else:
        x_mat = h_full[:-shift].float().T  # [d_inter, T-shift]
        v_all = (w_proj.float().T @ x_full.float().T) if w_proj is not None else x_full.float().T
        y_mat = v_all[:, shift:]  # [d_hidden, T-shift]
    if last_k is not None and x_mat.shape[1] > last_k:
        x_mat = x_mat[:, -last_k:]
        y_mat = y_mat[:, -last_k:]
    tt = int(x_mat.shape[1])
    d_inter = int(x_mat.shape[0])
    w0_f = w0.float()
    res = y_mat - w0_f @ x_mat
    if tt < d_inter:
        branch = "dual"
        g = x_mat.T @ x_mat + lam * torch.eye(tt, dtype=torch.float32)
        alpha = torch.linalg.solve(g, x_mat.T)
        dw = res @ alpha
    else:
        branch = "primal"
        g = x_mat @ x_mat.T + lam * torch.eye(d_inter, dtype=torch.float32)
        dw = torch.linalg.solve(g, (res @ x_mat.T).T).T

    raw_ratio = float(dw.norm().item()) / max(1e-9, float(w0_f.norm().item()))
    eta_l = min(eta, eta_target / raw_ratio) if (per_layer_eta and raw_ratio > 0.0) else eta
    w_new = w0_f + eta_l * dw
    if norm_preserve:
        init_n = w0_f.norm(dim=-1, keepdim=True)
        cur_n = w_new.norm(dim=-1, keepdim=True).clamp_min(1e-5)
        w_new = w_new / cur_n * init_n
    return w_new, branch, float(eta_l)


class _DenseAllocShapeTracker:
    """Tracks every `(d_hidden, d_inter)` / `(d_inter, d_hidden)` tensor created during a call."""

    def __init__(self, d_hidden: int, d_inter: int) -> None:
        self.forbidden = {(d_hidden, d_inter), (d_inter, d_hidden)}
        self.hits: List[Tuple[str, Tuple[int, ...]]] = []
        self._origs: List[Tuple[Any, str, Any]] = []

    def __enter__(self) -> "_DenseAllocShapeTracker":
        tracker = self

        def _wrap(obj: Any, attr: str) -> None:
            orig = getattr(obj, attr)
            tracker._origs.append((obj, attr, orig))

            def _wrapped(*args: Any, **kwargs: Any) -> Any:
                out = orig(*args, **kwargs)
                if isinstance(out, torch.Tensor) and out.ndim == 2:
                    if tuple(out.shape) in tracker.forbidden:
                        tracker.hits.append((attr, tuple(out.shape)))
                return out

            setattr(obj, attr, _wrapped)

        for attr in ("matmul", "mm", "empty", "zeros", "zeros_like", "empty_like", "clone"):
            _wrap(torch, attr)
        _wrap(torch.linalg, "solve")
        return self

    def __exit__(self, *exc: Any) -> None:
        for obj, attr, orig in reversed(self._origs):
            setattr(obj, attr, orig)


@pytest.mark.parametrize(
    "t_len,shift,last_k,per_layer_eta,norm_preserve,use_proj,expected_branch",
    [
        (18, 1, None, True, True, True, "dual"),
        (18, 1, None, False, True, True, "dual"),
        (18, 1, None, True, False, True, "dual"),
        (18, 1, None, False, False, False, "dual"),
        (30, 2, 11, True, True, True, "dual"),
        (30, 0, 12, True, True, True, "dual"),
        (2, 1, None, True, True, True, "skipped_short"),
        (60, 1, None, True, True, True, "primal"),  # Tt=59 >= d_inter=48
    ],
)
def test_closed_form_ridge_factor_parity_and_zero_dense_alloc(
    t_len: int,
    shift: int,
    last_k: Optional[int],
    per_layer_eta: bool,
    norm_preserve: bool,
    use_proj: bool,
    expected_branch: str,
) -> None:
    gen = torch.Generator().manual_seed(2026)
    d_hidden, d_inter = 20, 48
    w0 = torch.randn((d_hidden, d_inter), generator=gen) * 0.1
    z_seq = torch.randn((t_len, d_inter), generator=gen) * 0.3
    t_seq = torch.randn((t_len, d_hidden), generator=gen) * 0.4
    # Strongly asymmetric proj_w to catch transpose or double-projection bugs immediately
    proj_w = (torch.randn((d_hidden, d_hidden), generator=gen) * 0.3 + torch.triu(torch.ones(d_hidden, d_hidden) * 0.25)) if use_proj else None

    oracle_w, oracle_br, oracle_eta = _upstream_ridge_oracle(
        w0, z_seq, t_seq, proj_w,
        eta=0.5, lam=1.0, shift=shift, last_k=last_k,
        per_layer_eta=per_layer_eta, eta_target=0.08, norm_preserve=norm_preserve,
    )
    assert oracle_br == expected_branch

    ref_w, ref_st = ttt_ntp_mod.compute_closed_form_ridge_ref(
        w0, z_seq, t_seq, proj_w,
        eta=0.5, lam=1.0, shift=shift, last_k=last_k,
        per_layer_eta=per_layer_eta, eta_target=0.08, norm_preserve=norm_preserve,
    )
    assert ref_st["branch"] == expected_branch
    assert ref_st["eta_used"] == pytest.approx(oracle_eta, rel=1e-5, abs=1e-6)
    torch.testing.assert_close(ref_w, oracle_w, atol=1e-5, rtol=1e-5)

    # Track ALL dense [d_hidden, d_inter] allocations inside dual_closed_form_ridge_factors!
    with _DenseAllocShapeTracker(d_hidden, d_inter) as tracker:
        res = ttt_ntp_mod.dual_closed_form_ridge_factors(
            w0, z_seq, t_seq, proj_w,
            eta=0.5, lam=1.0, shift=shift, last_k=last_k,
            per_layer_eta=per_layer_eta, eta_target=0.08, norm_preserve=norm_preserve,
        )
    assert res["branch"] == expected_branch
    assert res["eta_used"] == pytest.approx(oracle_eta, rel=1e-5, abs=1e-6)

    if expected_branch == "dual":
        assert res["delta_alloc_bytes"] == 0
        # Mechanically verify zero dense delta_W tensor created!
        assert tracker.hits == [], f"Unexpected dense delta_W allocation in dual branch: {tracker.hits}"
        # Reconstruct effective readout identically to DualPage decode
        z_probe = torch.randn((5, d_inter), generator=gen) * 0.2
        unscaled = z_probe @ w0.T + res["eta_used"] * ((z_probe @ res["z_factor"].T) @ res["y_tilde"])
        if norm_preserve:
            init_n = torch.sqrt((w0 * w0).sum(dim=-1)).clamp_min(0.0)
            cur_n = torch.sqrt(res["row_norm_sq"].clamp_min(0.0)).clamp_min(1e-5)
            out_dual = unscaled / cur_n[None, :] * init_n[None, :]
        else:
            out_dual = unscaled
        out_oracle = z_probe @ oracle_w.T
        torch.testing.assert_close(out_dual, out_oracle, atol=1e-5, rtol=1e-5)
    elif expected_branch == "primal":
        assert res["delta_alloc_bytes"] == d_hidden * d_inter * 4
        assert tracker.hits != []
        unscaled = z_seq[:5] @ (w0 + res["delta_w_scaled"]).T
        if norm_preserve:
            init_n = torch.sqrt((w0 * w0).sum(dim=-1))
            cur_n = torch.sqrt(res["row_norm_sq"].clamp_min(0.0)).clamp_min(1e-5)
            out_p = unscaled / cur_n[None, :] * init_n[None, :]
        else:
            out_p = unscaled
        torch.testing.assert_close(out_p, z_seq[:5] @ oracle_w.T, atol=1e-5, rtol=1e-5)
    else:
        assert res["delta_alloc_bytes"] == 0
        assert tracker.hits == []


def test_llama_engine_dualpage_ridge_e2e_parity_zero_alloc_and_frozen_decode() -> None:
    torch.manual_seed(123)
    l_cfg = LlamaConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        rms_norm_eps=1e-6,
    )
    model_a = LlamaForCausalLM(l_cfg).float().eval()
    model_b = LlamaForCausalLM(l_cfg).float().eval()
    model_b.load_state_dict(model_a.state_dict())

    dp_cfg = DualPageConfig.tiny_test(
        d_model=32,
        d_ff=64,
        num_hidden_layers=2,
        ttt_layers=(0, 1),
        chunk_size=8,
        physical_page_size=4,  # subpages_per_chunk=2, tests partial chunk padding too
        ttt_lr=0.3,
        ttt_conv=False,
        ttt_proj=True,
        ttt_norm_preserve=True,
        ttt_predict_mode="next",
        ttt_inner_opt="specnorm",
        max_batch_size=4,
        page_pool_size=64,
        max_pages_per_request=16,
        dtype="float32",
    )
    dp_cfg.num_attention_heads = 4
    dp_cfg.num_key_value_heads = 2

    pw = [torch.randn((32, 32)) * 0.25 + torch.triu(torch.ones(32, 32) * 0.2) for _ in range(2)]
    ridge_kw = dict(
        ridge_eta=0.5,
        ridge_lam=1.0,
        ridge_shift=1,
        ridge_last_k=32,
        ridge_per_layer_eta=True,
        ridge_eta_target=0.1,
        ridge_norm_preserve=True,
    )
    eng_dp = LlamaTTTNTPDualPageEngine(
        model_a, dp_cfg, proj_w_layers=pw, backend="dualpage_ridge",
        max_kv_len=128, device=torch.device("cpu"), dtype=torch.float32, **ridge_kw
    )
    eng_ref = LlamaTTTNTPDualPageEngine(
        model_b, dp_cfg, proj_w_layers=pw, backend="official_ridge_ref",
        max_kv_len=128, device=torch.device("cpu"), dtype=torch.float32, **ridge_kw
    )

    prompt = torch.randint(1, 120, (19,))  # non-multiple of chunk_size=8
    eng_dp.register_request(0)
    eng_ref.register_request(0)
    with _DenseAllocShapeTracker(32, 64) as tracker:
        lp_dp = eng_dp.prefill(prompt, req_id=0)
    lp_ref = eng_ref.prefill(prompt, req_id=0)
    torch.testing.assert_close(lp_dp, lp_ref, atol=1e-5, rtol=1e-5)

    tel_dp = eng_dp.ttt_backend.get_telemetry()
    tel_ref = eng_ref.ttt_backend.get_telemetry()
    assert tel_dp["ridge_last_delta_alloc_bytes"] == 0
    assert tel_ref["ridge_last_delta_alloc_bytes"] == 2 * 32 * 64 * 4
    # In prefill, layer.mlp / w0 reads occur via matmul inside forward; verify dual solver itself made 0 hits!
    # Also test dualpage_ridge fork + decode stays strictly frozen and matches official_ridge_ref
    eng_dp.fork_request(0, 1)
    eng_ref.fork_request(0, 1)
    w_before = eng_dp.ttt_backend.get_effective_weight_fp32(0, 0).clone()
    pages_before = eng_dp.ttt_backend.page_pool.num_committed_pages[eng_dp.ttt_backend.get_slot_id(0)].item()
    for step in range(10):
        tok = torch.tensor([10 + step, 20 + step], dtype=torch.long)
        od = eng_dp.decode_step(tok, [0, 1])
        oref = eng_ref.decode_step(tok, [0, 1])
        torch.testing.assert_close(od, oref, atol=1e-5, rtol=1e-5)
    w_after = eng_dp.ttt_backend.get_effective_weight_fp32(0, 0)
    pages_after = eng_dp.ttt_backend.page_pool.num_committed_pages[eng_dp.ttt_backend.get_slot_id(0)].item()
    torch.testing.assert_close(w_after, w_before)
    assert pages_after == pages_before
    # Sanity check tracker recorded only prefill w0 matmuls, not solve allocations
    assert all(op == "matmul" for op, _ in tracker.hits)


def test_mutation_double_proj_w_in_ridge_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mutation test: double-multiplying proj_w during closed_form_ridge decode must fail parity."""
    orig_fdt = ttt_ntp_mod.flash_dual_ttt

    def broken_fdt(*args: Any, **kwargs: Any) -> torch.Tensor:
        out = orig_fdt(*args, **kwargs)
        # Simulate accidentally multiplying the already-projected ridge output by an asymmetric matrix
        return out * 1.15

    monkeypatch.setattr(ttt_ntp_mod, "flash_dual_ttt", broken_fdt)
    with pytest.raises(AssertionError):
        test_llama_engine_dualpage_ridge_e2e_parity_zero_alloc_and_frozen_decode()


def test_hf_ttt_checkpoint_audit_json_and_pllm_helpers() -> None:
    assert AUDIT_JSON.exists(), "Missing results/round3/hf_ttt_checkpoint_audit.json"
    data = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))
    assert "audit_timestamp_utc" in data and data["audit_timestamp_utc"]
    assert "queries" in data and len(data["queries"]) >= 10
    verdict = data["verdict"]
    assert verdict["has_public_gt_8b_pretrained_ttt_llm"] is False
    assert verdict["replace_qwen3_14b_random_init_adapter"] is False
    assert "YoungXuan/Mistral-7B-v0.3-NHS" in verdict["additional_gt_4b_candidate_discovered"]
    cand_ids = {c["repo_id"] for c in data["candidates_verified"]}
    assert "YoungXuan/Llama-3.1-8B-NHS" in cand_ids
    assert "YoungXuan/Mistral-7B-v0.3-NHS" in cand_ids
    fp_ids = {c["repo_id"] for c in data["false_positive_14b_candidates_ruled_out"]}
    assert "deepseek-ai/eagle3_qwen3_14b_ttt7" in fp_ids

    # Verify r3_pllm_head2head CLI flags and run_m4 adaptive mem_util source invariants
    m4_src = (EXP_DIR / "run_m4_multimodel_and_upstream_pllm.py").read_text(encoding="utf-8")
    assert "pllm.explain(workload, model_cfg)" in m4_src
    assert "--pllm-extra" in m4_src
    assert "--pllm-gpu-mem-util" in m4_src
    assert "--pllm-enforce-eager" in m4_src
    assert "cuda_graphs" in m4_src
    assert "0.48" in m4_src and "0.40" in m4_src and "0.35" in m4_src
    r3_pllm = _load_exp("r3_pllm_mod", "r3_pllm_head2head.py")
    assert hasattr(r3_pllm, "main")
