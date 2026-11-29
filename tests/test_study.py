"""Tests for study/ (our independent validation, analysis, sparsity), the FA1 batch wrapper and session checks.
AI-assisted."""

import sys
import types

import numpy as np
import pandas as pd
import pytest
import torch

from study import analysis, validation
from study.compare import compare_sparsity


# ---- validation ---------------------------------------------------------------------------------
@pytest.mark.parametrize("causal", [False, True])
def test_fp64_reference_matches_torch_sdpa(causal):
    g = torch.Generator().manual_seed(0)
    q, k, v = (torch.randn(2, 3, 40, 16, generator=g, dtype=torch.float64) for _ in range(3))
    want = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=causal)
    assert torch.allclose(validation.attention_fp64(q, k, v, causal=causal), want, atol=1e-12)


@pytest.mark.parametrize("causal", [False, True])
def test_closed_form_gradients_match_autograd(causal):
    g = torch.Generator().manual_seed(1)
    q, k, v = (torch.randn(1, 2, 33, 8, generator=g, dtype=torch.float64, requires_grad=True) for _ in range(3))
    go = torch.randn(1, 2, 33, 8, generator=g, dtype=torch.float64)
    torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=causal).backward(go)
    dq, dk, dv = validation.attention_grads_fp64(q, k, v, go, causal=causal)
    for got, want in ((dq, q.grad), (dk, k.grad), (dv, v.grad)):
        assert torch.allclose(got, want, atol=1e-10)


def test_check_method_reports_forward_and_gradient_error():
    g = torch.Generator().manual_seed(2)
    q, k, v = (torch.randn(1, 2, 64, 16, generator=g) for _ in range(3))
    go = torch.randn(1, 2, 64, 16, generator=g)
    sdpa = lambda a, b, c, causal=False: torch.nn.functional.scaled_dot_product_attention(a, b, c, is_causal=causal)  # noqa: E731
    r = validation.check_method(sdpa, q, k, v, causal=True, grad_out=go)
    assert r["fwd_rel_fro"] < 1e-5 and r["dq_rel_fro"] < 1e-4 and r["dv_rel_fro"] < 1e-4


# ---- analysis -----------------------------------------------------------------------------------
def _runs(heads=8, repeats=6, exponent=2.0, method="naive", factor=1.0):
    rows = []
    for n in (512, 1024, 2048, 4096, 8192):
        for r in range(repeats):
            rows.append(dict(method=method, gpu="G", precision="BF16", mask="causal", pass_type="forward", N=n,
                             batch_size=1, head_dim=128, repeat=r, runtime_ms=factor * 1e-6 * n**exponent * (1 + 0.01 * r),
                             peak_memory_mb=1.0, heads=heads))
    return pd.DataFrame(rows)


def test_audit_enforces_course_requirements():
    assert analysis.audit(_runs()) == []
    assert any("fewer than 5 repeats" in p for p in analysis.audit(_runs(repeats=4)))
    few_sizes = _runs()
    few_sizes = few_sizes[few_sizes.N <= 2048]
    assert any("fewer than 4 input sizes" in p for p in analysis.audit(few_sizes))


def test_heads_are_part_of_configuration_identity():
    df = pd.concat([_runs(heads=8), _runs(heads=128)], ignore_index=True)
    assert analysis.audit(df) == []  # no false "duplicate" between different head counts
    assert len(analysis.summarize(df)) == 10


def test_speedup_and_scaling_slope():
    df = pd.concat([_runs(method="naive", factor=4.0), _runs(method="fast", factor=1.0, exponent=1.0)], ignore_index=True)
    sp = analysis.speedups(df, "naive")
    row = sp[sp.N == 8192].iloc[0]
    assert row.speedup == pytest.approx(4.0 * 8192, rel=1e-6)
    assert row.ci_lo <= row.speedup <= row.ci_hi
    sl = analysis.slopes(analysis.summarize(df), n_min=512).set_index("method").slope
    assert sl["naive"] == pytest.approx(2.0, abs=1e-6) and sl["fast"] == pytest.approx(1.0, abs=1e-6)


# ---- sparsity comparison ------------------------------------------------------------------------
def test_compare_sparsity_flags_direction(tmp_path):
    ours = pd.DataFrame({"length": [128, 128], "dropout": [0.0, 0.5], "median_ms": [1.0, 1.2], "speedup": [1.0, 0.83]})
    theirs = pd.DataFrame({"length": [128, 128], "dropout": [0.0, 0.5], "median_ms": [4.0, 5.0], "speedup": [1.0, 1.3]})
    ours.to_csv(tmp_path / "o.csv", index=False)
    theirs.to_csv(tmp_path / "t.csv", index=False)
    out = compare_sparsity(str(tmp_path / "o.csv"), str(tmp_path / "t.csv"))
    assert list(out.same_direction) == [True, False]


# ---- FA1 wrapper with batch > 1 (official FA1 only runs on Ampere, so its kernel is faked here) -----
def test_fa1_wrapper_batches_without_copy(monkeypatch):
    from bench import methods

    def fake_unpadded(q, k, v, cu_q, cu_k, max_q, max_k, dropout, softmax_scale=None, causal=False):
        outs = []
        for i in range(len(cu_q) - 1):
            s, e = int(cu_q[i]), int(cu_q[i + 1])
            qq, kk, vv = (t[s:e].transpose(0, 1)[None] for t in (q, k, v))  # [1, H, n, d]
            outs.append(torch.nn.functional.scaled_dot_product_attention(qq, kk, vv, is_causal=causal)[0].transpose(0, 1))
        return torch.cat(outs)

    pkg = types.ModuleType("flash_attn")
    pkg.__version__ = "1.0.9"
    iface = types.ModuleType("flash_attn.flash_attn_interface")
    iface.flash_attn_unpadded_func = fake_unpadded
    monkeypatch.setitem(sys.modules, "flash_attn", pkg)
    monkeypatch.setitem(sys.modules, "flash_attn.flash_attn_interface", iface)

    B, H, N, d = 3, 4, 32, 16
    q, k, v, leaves = methods.make_qkv("flash_attn_v1", (B, H, N, d), torch.float32, "cpu", requires_grad=True)
    fn = methods.build("flash_attn_v1", N, d, "cpu")
    out = fn(q, k, v, causal=True)
    want = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert out.shape == (B, H, N, d) and torch.allclose(out, want, atol=1e-5)
    out.sum().backward()
    assert all(t.grad is not None for t in leaves)


# ---- session verification -----------------------------------------------------------------------
def test_verify_sweep_finds_holes_but_accepts_oom_endings(tmp_path):
    from scripts.session import verify_sweep

    d = tmp_path / "x" / "gpu"
    d.mkdir(parents=True)
    cols = "method,mask,pass_type,N\n"
    runs = cols + "".join(f"naive,{m},forward,{n}\n" for m in ("noncausal", "causal") for n in (512, 1024))
    (d / "runs.csv").write_text(runs)
    (d / "oom.csv").write_text(cols + "naive,noncausal,forward,2048\n")  # OOM at 2048 ends that series
    chk = dict(dir="x", methods=["naive"], shape="S1", ns=[512, 1024, 2048, 4096], passes=["forward"])
    problems = verify_sweep(tmp_path, chk)
    assert problems == ["MISSING x: naive causal forward N=2048", "MISSING x: naive causal forward N=4096"]
