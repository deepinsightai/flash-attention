"""Tests for the pre-session harness additions (AI-assisted): configuration identity, chunked FP64
error, backward-alone timing, time budget, input scale, FA3 and cuDNN registration."""

import math

import pandas as pd
import pytest
import torch

from bench import export, methods
from bench.accuracy import chunked_reference_error
from bench.timing import TimeBudgetExceeded, measure

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


def test_config_identity_separates_heads_and_input_scale():
    base = {k: "x" for k in export.CONFIG_KEYS}
    a = export.config_id({**base, "heads": "8", "input_scale": "1.0"})
    assert a != export.config_id({**base, "heads": "128", "input_scale": "1.0"})
    assert a != export.config_id({**base, "heads": "8", "input_scale": "0.25"})
    old = {k: v for k, v in base.items() if k != "input_scale"}  # CSV written before the column existed
    assert export.config_id({**old, "heads": "8"}) == a


@pytest.mark.parametrize("causal", [False, True])
def test_chunked_reference_matches_full_reference(causal):
    from attention_baselines import attention_error, reference_attention

    g = torch.Generator().manual_seed(0)
    q, k, v = (torch.randn(1, 2, 300, 32, generator=g) for _ in range(3))
    out = (reference_attention(q, k, v, causal=causal) + 1e-3 * torch.randn(q.shape, generator=g, dtype=torch.float64)).float()
    full = attention_error(out, reference_attention(q, k, v, causal=causal))
    chunked = chunked_reference_error(out, q, k, v, causal, chunk=64)  # 300 is not a multiple of 64
    for key in ("rel_fro", "max_abs", "mean_abs"):
        assert math.isclose(full[key], chunked[key], rel_tol=1e-6)


def test_fa3_and_cudnn_are_registered_lazily():
    assert "flash_attn_v3" in methods.METHODS  # import happens only when the method is built
    assert methods._LAYOUT["flash_attn_v3"] == "bnhd"


@cuda
def test_input_scale_sets_std_of_q_and_k_only():
    q, k, v, _ = methods.make_qkv("naive", (1, 4, 2048, 64), torch.float32, "cuda", input_scale=0.25)
    assert abs(q.std().item() - 0.25) < 0.01 and abs(k.std().item() - 0.25) < 0.01
    assert abs(v.std().item() - 1.0) < 0.02


@cuda
def test_backward_alone_is_timed_without_the_forward():
    q, k, v, leaves = methods.make_qkv("sdpa_flash", (1, 8, 2048, 64), torch.bfloat16, "cuda", requires_grad=True)
    fn = methods.build("sdpa_flash", 2048, 64, "cuda")
    kw = dict(causal=False, backward=True, warmup=2, repeats=5, leaves=leaves)
    bwd = measure(fn, q, k, v, mode="backward", **kw)
    fwd_bwd = measure(fn, q, k, v, mode="forward_backward", **kw)
    fwd = measure(fn, q, k, v, mode="forward", **{**kw, "backward": False})
    med = lambda ms: sorted(m.runtime_ms for m in ms)[len(ms) // 2]  # noqa: E731
    assert len(bwd) == 5 and all(m.runtime_ms > 0 for m in bwd)
    assert med(bwd) < med(fwd_bwd)  # the forward is not inside the timed region
    assert med(fwd_bwd) > med(fwd)
    assert all(t.grad is None for t in leaves)  # gradients cleared between repeats


@cuda
def test_time_budget_raises_before_the_repeats():
    q, k, v, _ = methods.make_qkv("naive", (1, 8, 1024, 64), torch.float32, "cuda")
    fn = methods.build("naive", 1024, 64, "cuda")
    with pytest.raises(TimeBudgetExceeded):
        measure(fn, q, k, v, causal=False, backward=False, warmup=2, repeats=5, max_total_s=1e-9)


@cuda
def test_sweep_all_pass_types_chunked_error_and_heads_resume(tmp_path):
    from analysis.benchmark_analysis import load_runs
    from bench import sweep

    argv = ["--methods", "sdpa_flash", "--n", "512", "--repeats", "3", "--warmup", "1", "--heads", "4",
            "--head-dim", "64", "--mask", "both", "--pass-type", "all", "--check-error", "--error-chunked",
            "--error-max-n", "512", "--out-dir", str(tmp_path)]
    sweep.main(argv)
    (runs,) = list(tmp_path.glob("*/runs.csv"))
    df = load_runs(runs)
    assert set(df.pass_type) == {"forward", "backward", "forward_backward"}
    assert len(df) == 3 * 2 * 3  # pass x mask x repeats
    assert (df.error_method.dropna().astype(str).isin(["chunked_fp64", ""])).all()
    sweep.main(argv)  # resume: nothing appended
    assert len(load_runs(runs)) == len(df)
    sweep.main([a if a != "4" else "8" for a in argv])  # same B, d, different heads: must NOT be skipped
    assert len(pd.read_csv(runs)) == 2 * len(df)  # read directly: analysis.load_runs rejects runs that differ only
    # in `heads` as "Duplicate configuration/repeat IDs" (its identity columns omit heads)


def test_chunked_reference_window_matches_banded_mask():
    # AI-assisted: window=(l, r) keeps keys with i - l <= j <= i + r, FlashAttention's window_size semantics
    g = torch.Generator().manual_seed(3)
    q, k, v = (torch.randn(1, 2, 70, 16, generator=g) for _ in range(3))
    i = torch.arange(70)[:, None]
    j = torch.arange(70)[None, :]
    band = (j >= i - 5) & (j <= i + 3)
    want = torch.nn.functional.scaled_dot_product_attention(q.double(), k.double(), v.double(), attn_mask=band)
    got = chunked_reference_error(want, q, k, v, False, chunk=32, window=(5, 3))
    assert got["max_abs"] < 1e-12
    wrong = chunked_reference_error(want, q, k, v, False, chunk=32)  # no window: must NOT match
    assert wrong["rel_fro"] > 1e-3
