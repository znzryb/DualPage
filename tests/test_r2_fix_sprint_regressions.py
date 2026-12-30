"""Independent anti-regression tests for DualPage Round 2 Pre-Big-GPU Fix Sprint.

Covers:
- P0-1: Track T2 `boundary_commit_in_graph` gating in `DualPageStateManager.finish_decode_step`
  (both `subpages_per_chunk=1` and `subpages_per_chunk>1`).
- P0-2: Cached `row_norm_scale` accuracy & zero full-matrix `.norm()` calls on decode readout
  for `CoWRWTTTBaseline` and `CoWPLLMFP32Baseline`, zero-host-sync `build_static_cow_groups` /
  `cow_groups` decode paths (homogeneous `cid==0`, homogeneous `cid!=0`, mixed multi-`cid`),
  and `Qwen3DualPageEngine.sync_cuda_graph_shadow_pos` safety.
- P0-3: `run_m3_continuous_serving._build_workload_specs` chunk-boundary crossing at `C=1024`
  for `l4_pilot` and `g4_marathon` (`w3_tree_bo16` and `w4_settlement_rollback`).
- P1-1: `common.get_git_commit()` fallback chain (`DUALPAGE_GIT_COMMIT` env & `.git_commit` file).
- P1-2: `run_m1_benchmarks` helpers (`_ensure_bos_prefix`, `_check_stop_newline`,
  `_resolve_m1_chunk_size` warning on non-1024 Llama chunk).
- P2-2: AST check that `kernels/flash_dual_ttt.py` records `flash_decode_prefix_split`,
  `flash_decode_prefix_suffix_reduce`, and `flash_decode_prefix_suffix_gqa` via
  `_record_triton_compiled`.
"""

from __future__ import annotations

import ast
import importlib.util
import pathlib
import sys
from typing import Any, List
from unittest import mock

import pytest
import torch

from dualpage.baselines import (
    CoWPLLMFP32Baseline,
    CoWRWTTTBaseline,
    _apply_row_norm_preserve,
)
from dualpage.config import DualPageConfig
from dualpage.manager import DualPageStateManager
from dualpage.qwen3_engine import Qwen3DualPageEngine
from dualpage.reference import compute_chunk_eta_eff

REPO_DUALPAGE = pathlib.Path(__file__).resolve().parents[1]
EXP_DIR = REPO_DUALPAGE / "experiments"


def _load_exp_module(name: str, filename: str) -> Any:
    if str(EXP_DIR) not in sys.path:
        sys.path.insert(0, str(EXP_DIR))
    spec = importlib.util.spec_from_file_location(name, EXP_DIR / filename)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _dense_conv_proj_target(
    t_seq: torch.Tensor, conv_w: torch.Tensor | None, proj_w: torch.Tensor | None
) -> torch.Tensor:
    """First-principles reference target projection matching intra-chunk 5-tap conv + linear proj."""
    if conv_w is not None:
        # t_seq: [L, d_model], conv_w: [d_model, 1, 5], symmetric padding=2
        x = t_seq.float().T.unsqueeze(0)  # [1, d, L]
        y = torch.nn.functional.conv1d(x, conv_w.float(), padding=2, groups=x.shape[1])
        y = y.squeeze(0).T
    else:
        y = t_seq.float()
    if proj_w is not None:
        return torch.matmul(y, proj_w.float())
    return y


def _make_dp_t2(
    *, chunk_size: int, phys_page_size: int, seed: int = 123, clip_norm: float = 1e-4
) -> tuple[DualPageStateManager, List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
    torch.manual_seed(seed)
    cfg = DualPageConfig.tiny_test(
        d_model=32,
        d_ff=48,
        num_hidden_layers=2,
        ttt_layers=(0, 1),
        chunk_size=chunk_size,
        physical_page_size=phys_page_size,
        ttt_lr=0.25,
        track="T2",
        clip_norm=clip_norm,
        ttt_conv=True,
        ttt_proj=True,
        max_batch_size=6,
        page_pool_size=64,
        max_pages_per_request=24,
        promotion_policy="always_dual",
    )
    w0 = [torch.randn(cfg.d_model, cfg.d_ff) * 0.05 for _ in range(2)]
    cw = [torch.randn(cfg.d_model, 1, 5) * 0.2 for _ in range(2)]
    pw = [torch.randn(cfg.d_model, cfg.d_model) * 0.2 for _ in range(2)]
    mgr = DualPageStateManager(cfg, w0, cw, pw, device=torch.device("cpu"), dtype=torch.float32)
    return mgr, w0, cw, pw


# ---------------------------------------------------------------------------
# P0-1: Track T2 `boundary_commit_in_graph` gating
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("chunk_size,phys_page_size", [(8, 8), (8, 4), (12, 4)])
def test_t2_boundary_commit_in_graph_gating_and_eta_exactness(
    chunk_size: int, phys_page_size: int
) -> None:
    mgr, _, cw, pw = _make_dp_t2(chunk_size=chunk_size, phys_page_size=phys_page_size, clip_norm=1e-4)
    sub = chunk_size // phys_page_size
    assert mgr.page_pool.subpages_per_chunk == sub

    req_ids = [0, 1]
    for r in req_ids:
        mgr.register_request(r, reserve_pages=sub + 2)
    slot_ids = torch.tensor([mgr.get_slot_id(r) for r in req_ids], dtype=torch.int32)

    z_steps = [
        [torch.randn(2, mgr.config.d_ff) * 0.2 for _ in range(2)] for _ in range(chunk_size)
    ]
    t_steps = [
        [torch.randn(2, mgr.config.d_model) * 0.2 for _ in range(2)] for _ in range(chunk_size)
    ]

    orig_fn = mgr._apply_t2_eta_masked_device
    call_count = 0

    def spy_apply(*args: Any, **kwargs: Any) -> Any:
        nonlocal call_count
        call_count += 1
        return orig_fn(*args, **kwargs)

    with mock.patch.object(mgr, "_apply_t2_eta_masked_device", side_effect=spy_apply):
        # First chunk_size - 1 tokens are non-boundary: ZERO calls allowed!
        for pos in range(chunk_size - 1):
            for l in range(2):
                mgr.decode_layer_step(
                    l, z_steps[pos][l], t_steps[pos][l], slot_ids, single_anchor_id=0, advance_state=False
                )
            committed = mgr.finish_decode_step(
                slot_ids, in_cuda_graph=True, boundary_commit_in_graph=False
            )
            assert not bool(committed.any())
            assert call_count == 0, f"Unexpected T2 Gram call on non-boundary pos={pos}"

        # Final token hits boundary with boundary_commit_in_graph=True -> called exactly once!
        pos = chunk_size - 1
        for l in range(2):
            mgr.decode_layer_step(
                l, z_steps[pos][l], t_steps[pos][l], slot_ids, single_anchor_id=0, advance_state=False
            )
        committed = mgr.finish_decode_step(
            slot_ids, in_cuda_graph=True, boundary_commit_in_graph=True
        )
        assert bool(committed.all())
        assert call_count == 1

    # Verify eta_pages across every subpage of every request matches independent reference
    for bi, r in enumerate(req_ids):
        sl = mgr.get_slot_id(r)
        assert int(mgr.page_pool.num_committed_pages[sl].item()) == sub
        for l in range(2):
            z_seq = torch.stack([z_steps[p][l][bi] for p in range(chunk_size)], dim=0)
            t_seq = torch.stack([t_steps[p][l][bi] for p in range(chunk_size)], dim=0)
            v_seq = _dense_conv_proj_target(t_seq, cw[l], pw[l])
            expected_eta = compute_chunk_eta_eff(
                v_chunk=v_seq,
                z_chunk=z_seq,
                ttt_lr=mgr.config.ttt_lr,
                track="T2",
                clip_norm=mgr.config.clip_norm,
            )
            for s in range(sub):
                pid = int(mgr.page_pool.page_table[sl, s].item())
                got_eta = float(mgr.page_pool.eta_pages[l, pid].item())
                assert got_eta == pytest.approx(expected_eta, rel=1e-5, abs=1e-7)


def test_t2_non_boundary_disabled_even_if_mask_true_and_re_enabled_when_true() -> None:
    mgr, _, _, _ = _make_dp_t2(chunk_size=8, phys_page_size=4)
    mgr.register_request(0, reserve_pages=6)
    sl = mgr.get_slot_id(0)
    mgr.page_pool.chunk_pos[sl] = 7
    slot_ids = torch.tensor([sl], dtype=torch.int32)
    with mock.patch.object(mgr, "_apply_t2_eta_masked_device") as spy:
        mgr.finish_decode_step(slot_ids, in_cuda_graph=True, boundary_commit_in_graph=False)
        assert spy.call_count == 0
        # Default arg must remain True for backwards compatibility
        mgr.page_pool.chunk_pos[sl] = 7
        mgr.finish_decode_step(slot_ids, in_cuda_graph=True)
        assert spy.call_count == 1


# ---------------------------------------------------------------------------
# P0-2: CoW cached `row_norm_scale`, zero `.norm()`, zero-host-sync `cow_groups`
# ---------------------------------------------------------------------------


def _make_cow_setup(cls: type, *, dtype: torch.dtype = torch.float32, seed: int = 77) -> tuple[Any, DualPageConfig, List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
    torch.manual_seed(seed)
    cfg = DualPageConfig.tiny_test(
        d_model=32,
        d_ff=64,
        num_hidden_layers=2,
        ttt_layers=(0, 1),
        chunk_size=8,
        ttt_lr=0.35,
        ttt_conv=False,
        ttt_proj=True,
        ttt_predict_mode="next",
        ttt_inner_opt="specnorm",
        ttt_norm_preserve=True,
        max_batch_size=8,
    )
    w0 = [(torch.randn(cfg.d_model, cfg.d_ff) * 0.1).to(dtype) for _ in range(2)]
    cw = [None, None]
    pw = [(torch.randn(cfg.d_model, cfg.d_model) * 0.2).to(dtype) for _ in range(2)]
    mgr = cls(cfg, w0, cw, pw, device=torch.device("cpu"), dtype=dtype)
    return mgr, cfg, w0, cw, pw


def _check_cow_scale_vs_dense(mgr: Any, req_id: int, is_pllm: bool, tol: float = 1e-4) -> None:
    cid = mgr.get_anchor_id(req_id)
    entry = mgr._cow_slots[cid]
    assert entry.row_norm_scale is not None
    for l in range(mgr.num_ttt_layers):
        if is_pllm:
            w_cur = mgr.w_down_0[l].float() if cid == 0 else (mgr.w_down_0[l].float() + entry.tensors[l].float())
        else:
            w_cur = entry.tensors[l].float()
        z_probe = torch.randn(3, mgr.config.d_ff)
        ref = _apply_row_norm_preserve(torch.matmul(z_probe, w_cur.T), w_cur, mgr.init_norm[l])
        got = torch.matmul(z_probe, w_cur.T) * entry.row_norm_scale[l]
        assert (got - ref).abs().max().item() < tol
        expected_scale = mgr.init_norm[l] / w_cur.norm(dim=-1).clamp_min(1e-5)
        assert (entry.row_norm_scale[l] - expected_scale).abs().max().item() < tol


@pytest.mark.parametrize("cls,is_pllm", [(CoWRWTTTBaseline, False), (CoWPLLMFP32Baseline, True)])
def test_cow_cached_row_norm_scale_lifecycle_and_zero_decode_norm(
    cls: type, is_pllm: bool
) -> None:
    mgr, cfg, w0, _, _ = _make_cow_setup(cls, dtype=torch.float32, seed=2026 if is_pllm else 2027)
    C = cfg.chunk_size

    # 1) Anchor 0 before any commit
    mgr.register_request(0)
    _check_cow_scale_vs_dense(mgr, 0, is_pllm)

    # 2) After register_shared_anchor
    if is_pllm:
        anchor_tensors = [torch.randn_like(w0[l]) * 0.08 for l in range(2)]
    else:
        anchor_tensors = [w0[l] + torch.randn_like(w0[l]) * 0.08 for l in range(2)]
    shared_cid = mgr.register_shared_anchor(("prefix_A",), anchor_tensors)
    mgr.register_request(1, anchor_id=shared_cid)
    _check_cow_scale_vs_dense(mgr, 1, is_pllm)

    # 3) After prefill_single_layer crossing 2 full chunks
    z_pre = [torch.randn(2 * C + 3, cfg.d_ff) * 0.3 for _ in range(2)]
    t_pre = [torch.randn(2 * C + 3, cfg.d_model) * 0.3 for _ in range(2)]
    mgr.prefill_chunks(0, z_pre, t_pre)
    _check_cow_scale_vs_dense(mgr, 0, is_pllm)
    mgr.snapshot_request(0)

    # 4) Verify ZERO `.norm()` / `torch.linalg.norm()` calls during decode_layer_step
    slots_t = torch.tensor([mgr.get_slot_id(0), mgr.get_slot_id(1)], dtype=torch.int32)
    z_dec = [torch.randn(2, cfg.d_ff) * 0.3 for _ in range(2)]
    t_dec = [torch.randn(2, cfg.d_model) * 0.3 for _ in range(2)]

    orig_norm = torch.Tensor.norm
    orig_la_norm = torch.linalg.norm
    norm_calls = 0

    def forbid_norm(self_t: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        nonlocal norm_calls
        norm_calls += 1
        return orig_norm(self_t, *args, **kwargs)

    def forbid_la_norm(self_t: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        nonlocal norm_calls
        norm_calls += 1
        return orig_la_norm(self_t, *args, **kwargs)

    with mock.patch.object(torch.Tensor, "norm", forbid_norm), mock.patch.object(
        torch.linalg, "norm", forbid_la_norm
    ):
        for l in range(2):
            out = mgr.decode_layer_step(l, z_dec[l], t_dec[l], slots_t)
            assert torch.isfinite(out).all()
    assert norm_calls == 0, f"Full-matrix norm called {norm_calls} times during decode_layer_step!"

    # 5) Complete chunk to trigger boundary commit via finish_decode_step
    for step in range(C - 3 - 1):
        for l in range(2):
            mgr.decode_layer_step(
                l,
                torch.randn(2, cfg.d_ff) * 0.3,
                torch.randn(2, cfg.d_model) * 0.3,
                slots_t,
            )
        mgr.finish_decode_step(slots_t, in_cuda_graph=False)
    for l in range(2):
        mgr.decode_layer_step(
            l, torch.randn(2, cfg.d_ff) * 0.3, torch.randn(2, cfg.d_model) * 0.3, slots_t
        )
    committed = mgr.finish_decode_step(slots_t, in_cuda_graph=False)
    assert committed == 1  # req 0 started at rem=3, hit boundary at step C-3; req 1 was at pos=0
    _check_cow_scale_vs_dense(mgr, 0, is_pllm)

    # 6) After rollback_request
    mgr.rollback_request(0)
    _check_cow_scale_vs_dense(mgr, 0, is_pllm)

    # Also test CoW-pLLM rollback directly to anchor 0 when no snapshot was modified
    if is_pllm:
        mgr.register_request(2)
        mgr.snapshot_request(2)  # snapshot of anchor 0 (empty list)
        mgr.prefill_chunks(2, z_pre, t_pre)
        assert mgr.get_anchor_id(2) != 0
        mgr.rollback_request(2)
        assert mgr.get_anchor_id(2) == 0
        _check_cow_scale_vs_dense(mgr, 2, is_pllm)


@pytest.mark.parametrize("cls,is_pllm", [(CoWRWTTTBaseline, False), (CoWPLLMFP32Baseline, True)])
def test_cow_static_groups_zero_host_sync_and_parity(cls: type, is_pllm: bool) -> None:
    mgr, cfg, w0, _, _ = _make_cow_setup(cls, dtype=torch.float32, seed=99 if is_pllm else 101)
    C = cfg.chunk_size
    z_pre = [torch.randn(C, cfg.d_ff) * 0.3 for _ in range(2)]
    t_pre = [torch.randn(C, cfg.d_model) * 0.3 for _ in range(2)]

    # req 0, 1 stay on anchor 0; req 2 on shared_cid; req 3 private diverged
    mgr.register_request(0)
    mgr.register_request(1)
    a_t = [torch.randn_like(w0[l]) * 0.07 if is_pllm else w0[l] + torch.randn_like(w0[l]) * 0.07 for l in range(2)]
    shared_cid = mgr.register_shared_anchor(("p1",), a_t)
    mgr.register_request(2, anchor_id=shared_cid)
    mgr.register_request(3)
    mgr.prefill_chunks(3, z_pre, t_pre)

    # Test 3 batch patterns: homogeneous cid==0, homogeneous cid!=0, mixed multi-cid
    cases = [
        ("homo_anchor0", [0, 1]),
        ("homo_shared", [2]),
        ("mixed_multi", [0, 2, 3, 1]),
    ]
    for label, rids in cases:
        slots = [mgr.get_slot_id(r) for r in rids]
        slots_t = torch.tensor(slots, dtype=torch.int32)
        cow_groups = mgr.build_static_cow_groups(slots)
        z_b = torch.randn(len(rids), cfg.d_ff) * 0.25
        t_b = torch.randn(len(rids), cfg.d_model) * 0.25

        for l in range(2):
            ref_out = mgr.decode_layer_step(l, z_b, t_b, slots_t, cow_groups=None)
            # Zero-host-sync + zero full-matrix norm verification!
            def _ban(*args: Any, **kwargs: Any) -> Any:
                raise AssertionError(f"Forbidden host-sync/norm call in {label} ({cls.__name__})")

            with (
                mock.patch.object(torch.Tensor, "tolist", _ban),
                mock.patch.object(torch.Tensor, "item", _ban),
                mock.patch.object(torch.Tensor, "cpu", _ban),
                mock.patch.object(torch.Tensor, "norm", _ban),
            ):
                got_out = mgr.decode_layer_step(l, z_b, t_b, slots_t, cow_groups=cow_groups)

            max_err = (got_out - ref_out).abs().max().item()
            assert max_err < 1e-5, f"{label} {cls.__name__} layer {l} max_err={max_err}"


@pytest.mark.parametrize(
    "backend", ["dualpage", "pllm_fp32", "cow_pllm_fp32", "cow_rw_ttt_bf16"]
)
def test_sync_cuda_graph_shadow_pos_safe_empty_and_populated(backend: str) -> None:
    cfg = DualPageConfig.tiny_test(
        d_model=32,
        d_ff=64,
        num_hidden_layers=2,
        ttt_layers=(0, 1),
        chunk_size=8,
        max_batch_size=4,
        page_pool_size=24,
        max_pages_per_request=8,
    )
    eng = Qwen3DualPageEngine.from_synthetic(
        cfg, vocab_size=128, backend=backend, max_kv_len=64, device="cpu", dtype=torch.float32
    )
    try:
        assert hasattr(eng, "sync_cuda_graph_shadow_pos")
        # Empty _graph_bound_slots: must be a safe no-op
        eng._graph_bound_slots = []
        eng._pllm_shadow_pos = {}
        eng.sync_cuda_graph_shadow_pos()
        assert eng._pllm_shadow_pos == {}

        # Populated _graph_bound_slots: must reflect exact device chunk_pos
        eng.register_request(0)
        eng.register_request(1)
        s0, s1 = eng._get_slot(0), eng._get_slot(1)
        if backend == "dualpage":
            eng.ttt_backend.page_pool.chunk_pos[s0] = 3
            eng.ttt_backend.page_pool.chunk_pos[s1] = 6
        else:
            eng.ttt_backend.chunk_pos[s0] = 3
            eng.ttt_backend.chunk_pos[s1] = 6
        eng._graph_bound_slots = [s0, s1]
        eng.sync_cuda_graph_shadow_pos()
        assert eng._pllm_shadow_pos == {s0: 3, s1: 6}
    finally:
        eng.close()


# ---------------------------------------------------------------------------
# P0-3: run_m3 `_build_workload_specs` crosses chunk boundary at C=1024
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("preset", ["l4_pilot", "g4_marathon"])
def test_m3_workload_specs_cross_chunk_boundary_at_c1024(preset: str) -> None:
    m3 = _load_exp_module("qc_m3_mod", "run_m3_continuous_serving.py")
    C = 1024
    prefix_len = 2048

    # w3_tree_bo16: root warmup_tail + full_len MUST cross chunk_size boundary,
    # and parents must stay alive past fork arrival steps.
    specs_w3, _, max_conc_w3, max_suf_w3 = m3._build_workload_specs(
        "w3_tree_bo16", prefix_len=prefix_len, chunk_size=C, preset=preset, qps=1.0, reject_rate=0.2, seed=42
    )
    assert max_conc_w3 == 16
    root = specs_w3[0]
    assert root.prompt_ids is not None
    warmup_tail = len(root.prompt_ids) - prefix_len
    assert warmup_tail > 0
    assert warmup_tail + root.max_new_tokens > C, (
        f"w3 {preset} does not cross C={C}: tail={warmup_tail}, full_len={root.max_new_tokens}"
    )
    assert max_suf_w3 >= warmup_tail + root.max_new_tokens
    # Verify every fork parent is still alive when children arrive
    by_id = {sp.req_id: sp for sp in specs_w3}
    for sp in specs_w3[1:]:
        assert sp.fork_parent_id is not None
        parent = by_id[sp.fork_parent_id]
        assert parent.arrival_step + parent.max_new_tokens > sp.arrival_step

    # w4_settlement_rollback: tail_toks + rb_at > C and rollback crosses back cleanly
    specs_w4, _, max_conc_w4, max_suf_w4 = m3._build_workload_specs(
        "w4_settlement_rollback", prefix_len=prefix_len, chunk_size=C, preset=preset, qps=1.0, reject_rate=0.2, seed=42
    )
    assert max_conc_w4 == 16
    rb_specs = [sp for sp in specs_w4 if sp.rollback_at_step is not None]
    assert len(rb_specs) >= 1
    for sp in rb_specs:
        assert sp.prompt_ids is not None
        tail = len(sp.prompt_ids) - prefix_len
        assert tail + sp.rollback_at_step > C, f"w4 {preset} rb_at before chunk commit"
        assert tail + sp.max_new_tokens > C
        assert sp.rollback_steps > 0
        assert max_suf_w4 >= tail + sp.max_new_tokens


# ---------------------------------------------------------------------------
# P1-1: common.get_git_commit() fallback chain
# ---------------------------------------------------------------------------


def test_common_get_git_commit_fallback_chain(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    common = _load_exp_module("qc_common_mod", "common.py")

    def _git_fail(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("git unavailable")

    monkeypatch.setattr(common.subprocess, "check_output", _git_fail)
    monkeypatch.setattr(common, "REPO_DUALPAGE_ROOT", tmp_path)

    # 1) Env var wins when git fails
    monkeypatch.setenv("DUALPAGE_GIT_COMMIT", "deadbeef1234")
    assert common.get_git_commit() == "deadbeef1234"

    # 2) `.git_commit` file fallback when env var empty
    monkeypatch.delenv("DUALPAGE_GIT_COMMIT", raising=False)
    (tmp_path / ".git_commit").write_text("cafebabe5678\n", encoding="utf-8")
    assert common.get_git_commit() == "cafebabe5678"

    # 3) `"unknown"` when neither git, env, nor file exists
    (tmp_path / ".git_commit").unlink()
    assert common.get_git_commit() == "unknown"


# ---------------------------------------------------------------------------
# P1-2: run_m1_benchmarks helpers (BOS, stop newline, chunk warning)
# ---------------------------------------------------------------------------


def test_m1_bos_prefix_stop_newline_and_chunk_warning(capsys: pytest.CaptureFixture[str]) -> None:
    m1 = _load_exp_module("qc_m1_mod", "run_m1_benchmarks.py")

    class _FakeTok:
        bos_token_id = 128000

        def __init__(self, table: dict[int, str]) -> None:
            self._table = table

        def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
            return "".join(self._table.get(i, "") for i in ids)

    tok = _FakeTok({1: "\n\n", 2: "4465063", 3: "\n", 4: "123\nQuestion"})
    raw = torch.tensor([10, 20, 30], dtype=torch.long)
    out_ids, (p0, p1) = m1._ensure_bos_prefix(tok, raw, 5, 10)
    assert out_ids.tolist() == [128000, 10, 20, 30]
    assert (p0, p1) == (6, 11)
    # Idempotent if BOS already present
    out_ids2, (q0, q1) = m1._ensure_bos_prefix(tok, out_ids, p0, p1)
    assert out_ids2.tolist() == [128000, 10, 20, 30]
    assert (q0, q1) == (6, 11)

    # Stop-on-newline edge cases
    seen, stop = m1._check_stop_newline(tok, 1, False)  # leading blank lines
    assert (seen, stop) == (False, False)
    seen, stop = m1._check_stop_newline(tok, 2, seen)  # answer text
    assert (seen, stop) == (True, False)
    seen, stop = m1._check_stop_newline(tok, 3, seen)  # newline after answer
    assert (seen, stop) == (True, True)
    seen, stop = m1._check_stop_newline(tok, 4, False)  # single token "123\nQuestion"
    assert (seen, stop) == (True, True)

    # Chunk size warning for llama3_ttt_ntp with chunk_size != 1024
    import argparse

    ns = argparse.Namespace(chunk_size=128, model_kind="llama3_ttt_ntp", synthetic=False)
    assert m1._resolve_m1_chunk_size(ns) == 128
    err = capsys.readouterr().err
    assert "chunk_size=128" in err and "1024" in err


# ---------------------------------------------------------------------------
# P2-2: AST check for `_record_triton_compiled` calls on flash_decode_prefix_*
# ---------------------------------------------------------------------------


def test_flash_dual_ttt_records_prefix_decode_kernels() -> None:
    src_path = REPO_DUALPAGE / "src" / "dualpage" / "kernels" / "flash_dual_ttt.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    recorded: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "_record_triton_compiled"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            recorded.add(node.args[0].value)
    expected = {
        "flash_decode_prefix_split",
        "flash_decode_prefix_suffix_reduce",
        "flash_decode_prefix_suffix_gqa",
    }
    missing = expected - recorded
    assert not missing, f"Missing _record_triton_compiled entries: {sorted(missing)}"


@pytest.mark.parametrize("chunk_size,phys_size", [(1024, 1024), (1024, 128), (16, 4)])
@pytest.mark.parametrize("dev_type", ["cpu", "cuda"])
@pytest.mark.parametrize("bsz", [1, 4, 16])
def test_m2_subpage_pool_headroom_formula(chunk_size: int, phys_size: int, dev_type: str, bsz: int) -> None:
    """Verify run_m2_subpage_and_select_ttt Track T1 pool sizing matches manager/engine allocations."""
    plen = 8192 if chunk_size == 1024 else 64
    sub = chunk_size // phys_size
    committed_prefix = (plen + phys_size - 1) // phys_size
    owner_staging = 2
    base_fork_staging = 2 if sub == 1 else 1
    capture_lookahead = (2 if sub > 1 else 4) if dev_type == "cuda" else base_fork_staging
    per_req_staging = max(base_fork_staging, capture_lookahead)
    mid_fork_margin = 4 if sub == 1 else (sub + 4)
    pool_pages = max(
        8,
        committed_prefix + owner_staging + bsz * per_req_staging + mid_fork_margin,
    )
    max_pages_req = max(8, committed_prefix + max(per_req_staging, sub + 2) + 2)

    # Phase 1: attach_shared_prefix + bsz forks + ensure_staging_capacity(req[0], sub+2) + mid_fork_id (+2 max)
    peak_probe_pages = (
        committed_prefix
        + owner_staging
        + bsz * base_fork_staging
        + max(0, max(2, sub + 2) - base_fork_staging)
        + 2
    )
    assert pool_pages >= peak_probe_pages, (
        f"pool_pages={pool_pages} < peak_probe_pages={peak_probe_pages}"
    )

    # Phase 2: after freeing mid_fork_id, capture_decode_graph(capture_boundary_graph=True) for Track T1
    peak_capture_pages = committed_prefix + owner_staging + bsz * capture_lookahead
    assert pool_pages >= peak_capture_pages
    assert max_pages_req >= committed_prefix + max(capture_lookahead, max(2, sub + 2))
    # Verify actual formula in source stays aligned (prevent silent regression)
    src = (EXP_DIR / "run_m2_subpage_and_select_ttt.py").read_text(encoding="utf-8")
    assert (
        "mid_fork_margin" in src
        and "capture_lookahead = (2 if sub > 1 else 4) if device.type == \"cuda\" else base_fork_staging" in src
        and '"max_pages_per_request": max_pages_req' in src
    )


@pytest.mark.parametrize(
    "track,sub,capture_boundary,expected",
    [
        ("T1", 8, True, 2),
        ("T1", 8, False, 2),
        ("T2", 8, True, 18),
        ("T2", 8, False, 2),
        ("T1", 1, True, 4),
        ("T2", 1, True, 4),
    ],
)
def test_qwen3_engine_capture_lookahead_contract(
    track: str, sub: int, capture_boundary: bool, expected: int
) -> None:
    """Evaluate the actual lookahead AST expression inside Qwen3DualPageEngine.capture_decode_graph."""
    src_path = REPO_DUALPAGE / "src" / "dualpage" / "qwen3_engine.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    found_expr = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "capture_decode_graph":
            for stmt in ast.walk(node):
                if (
                    isinstance(stmt, ast.Assign)
                    and len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], ast.Name)
                    and stmt.targets[0].id == "lookahead"
                ):
                    found_expr = ast.Expression(stmt.value)
                    break
    assert found_expr is not None, "Could not locate `lookahead = ...` in capture_decode_graph"

    class _Cfg:
        def __init__(self, tr: str) -> None:
            self.track = tr

    class _Self:
        def __init__(self, tr: str) -> None:
            self.config = _Cfg(tr)

    got = eval(
        compile(found_expr, str(src_path), "eval"),
        {"__builtins__": {}},
        {"self": _Self(track), "sub": sub, "capture_boundary_graph": capture_boundary},
    )
    assert got == expected


class _ReversibleWordTokenizer:
    """Deterministic reversible whitespace/punctuation tokenizer for exact haystack audits."""

    bos_token_id = 1
    eos_token_id = 2

    def __init__(self) -> None:
        self._tok2id: dict[str, int] = {"<bos>": 1, "<eos>": 2}
        self._id2tok: dict[int, str] = {1: "<bos>", 2: "<eos>"}

    def _split(self, text: str) -> List[str]:
        import re

        return re.findall(r"\s+|[^\s\w]+|\w+", text)

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        ids: List[int] = []
        for piece in self._split(text):
            tid = self._tok2id.get(piece)
            if tid is None:
                tid = len(self._id2tok) + 1
                self._tok2id[piece] = tid
                self._id2tok[tid] = piece
            ids.append(tid)
        return ids

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        out: List[str] = []
        for i in ids:
            if skip_special_tokens and i in (1, 2):
                continue
            out.append(self._id2tok.get(int(i), ""))
        return "".join(out)


def test_official_ruler_diverse_haystacks_exact() -> None:
    """Verify official-RULER diverse haystacks eliminate repeated filler on all tasks except niah_single_1."""
    import re

    m1 = _load_exp_module("qc_m1_hay_mod", "run_m1_benchmarks.py")
    r2u = _load_exp_module("qc_r2u_hay_mod", "r2_utils.py")

    tok = _ReversibleWordTokenizer()
    long_docs, _ = r2u.load_long_docs(8, min_chars=80000, offline_only=True)
    prose_pool = m1._tokenize_prose_docs(tok, long_docs)
    squad_pool, _ = r2u.load_qa_pool("squad", 64, offline_only=True)
    hotpot_pool, _ = r2u.load_qa_pool("hotpot_qa", 64, offline_only=True)
    plen = 4096

    # 1) niah_multikey_2: >= 10 unique distractor keys, zero FILLER_SENTENCE
    s_mk2 = m1.build_ruler13_sample(
        "niah_multikey_2", tok, plen, 0,
        squad_pool=squad_pool, hotpot_pool=hotpot_pool, prose_token_pool=prose_pool, seed=2026,
    )
    txt_mk2 = tok.decode(s_mk2["prompt_ids"].tolist())
    assert s_mk2["prompt_ids"].shape[0] == plen
    assert s_mk2["haystack_mode"] == "official_ruler_diverse"
    assert "The grass is green." not in txt_mk2
    mk2_keys = set(re.findall(r"magic numbers for ([a-z]+-[a-z0-9]+) is:", txt_mk2))
    assert len(mk2_keys) >= 10, f"Expected >=10 unique mk2 keys, got {len(mk2_keys)}"

    # 2) niah_multikey_3: >= 10 unique UUIDs, zero FILLER_SENTENCE
    s_mk3 = m1.build_ruler13_sample(
        "niah_multikey_3", tok, plen, 0,
        squad_pool=squad_pool, hotpot_pool=hotpot_pool, prose_token_pool=prose_pool, seed=2026,
    )
    txt_mk3 = tok.decode(s_mk3["prompt_ids"].tolist())
    assert s_mk3["prompt_ids"].shape[0] == plen
    assert s_mk3["haystack_mode"] == "official_ruler_diverse"
    assert "The grass is green." not in txt_mk3
    uuids = set(re.findall(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", txt_mk3))
    assert len(uuids) >= 10, f"Expected >=10 unique UUIDs, got {len(uuids)}"

    # 3) niah_single_2, qa_1, qa_2: zero FILLER_SENTENCE, exact prompt_len
    for task in ("niah_single_2", "qa_1", "qa_2"):
        s = m1.build_ruler13_sample(
            task, tok, plen, 0,
            squad_pool=squad_pool, hotpot_pool=hotpot_pool, prose_token_pool=prose_pool, seed=2026,
        )
        txt = tok.decode(s["prompt_ids"].tolist())
        assert s["prompt_ids"].shape[0] == plen, f"{task} prompt_len mismatch"
        assert s["haystack_mode"] == "official_ruler_diverse"
        assert "The grass is green." not in txt, f"{task} leaked repeated FILLER_SENTENCE"

    # 4) niah_single_1: preserves official RULER repeated FILLER_SENTENCE
    s_s1 = m1.build_ruler13_sample(
        "niah_single_1", tok, plen, 0,
        squad_pool=squad_pool, hotpot_pool=hotpot_pool, prose_token_pool=prose_pool, seed=2026,
    )
    txt_s1 = tok.decode(s_s1["prompt_ids"].tolist())
    assert s_s1["prompt_ids"].shape[0] == plen
    assert s_s1["haystack_mode"] == "official_ruler_diverse"
    assert "The grass is green." in txt_s1


def test_post_fork_qa_hard_zero_filler_sentence() -> None:
    """Verify run_post_fork_qa(hard) emits haystack_mode=official_ruler_diverse and zero FILLER_SENTENCE."""
    import argparse
    import json
    import tempfile

    m1 = _load_exp_module("qc_m1_pf_mod", "run_m1_benchmarks.py")
    r2u = _load_exp_module("qc_r2u_pf_mod", "r2_utils.py")

    # Directly verify via captured prefill/prompt inspection on run_post_fork_qa
    seen_prompts: List[torch.Tensor] = []
    orig_greedy = m1._greedy_run_independent

    def _spy_greedy(*args: Any, **kwargs: Any) -> Any:
        p = kwargs["prompt_ids"] if "prompt_ids" in kwargs else args[5]
        seen_prompts.append(p.detach().cpu().clone())
        return {
            "generated_ids": [1, 2],
            "step_max_logits": [1.0, 1.0],
            "hit_eos": True,
            "hit_stop_newline": False,
            "num_generated": 2,
            "peak_vram_mb": 0.0,
            "actual_path": "mock_prompt_audit",
            "select_ttt_info": None,
        }

    tok = _ReversibleWordTokenizer()
    model, base_cfg, conv_w, proj_w, _ = r2u.load_shared_qwen3(
        "synthetic", device=torch.device("cpu"), dtype=torch.float32, synthetic=True
    )
    with tempfile.TemporaryDirectory() as td, mock.patch.object(m1, "_greedy_run_independent", side_effect=_spy_greedy):
        ns = argparse.Namespace(
            model_kind="qwen3_ttt",
            preset="cpu_smoke",
            lengths="128",
            chunk_size=32,
            samples_per_task=1,
            gen_tokens=4,
            post_fork_difficulty="hard",
            variants="static",
            seed=2026,
            resume=False,
            synthetic=True,
        )
        budget = r2u.WallBudget(60.0)
        summary = m1.run_post_fork_qa(
            ns, model=model, base_cfg=base_cfg, conv_w=conv_w, proj_w=proj_w,
            tokenizer=tok, out_dir=pathlib.Path(td), device=torch.device("cpu"),
            dtype=torch.float32, budget=budget,
        )
        assert summary["haystack_mode"] == "official_ruler_diverse"
        rows = [json.loads(l) for l in (pathlib.Path(td) / "m1_post_fork_qa_records.jsonl").read_text().splitlines() if l.strip()]
        assert rows and all(r.get("haystack_mode") == "official_ruler_diverse" for r in rows)
    assert seen_prompts
    for p_t in seen_prompts:
        decoded = tok.decode(p_t.tolist())
        assert "The grass is green." not in decoded, "post_fork_qa(hard) leaked FILLER_SENTENCE"
        assert "UPDATED POST-FORK FACT:" in decoded


