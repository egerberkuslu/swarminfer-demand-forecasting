"""Tests of fm_infer.py (BUILD_SPEC.md "Tests that must pass"; REPAIR_PREREG_REV1.md 3.1, 3.3, 3.5).

Data: the CESNET development trace, train/val-A/val-B only (test part sliced away before any use), scaled by the train mean
and SD. GPU tests are marked `gpu` and skipped without CUDA. Run:
  Z/.tsfm-venv/bin/python -m pytest tests/test_fm.py -q            (all models)
  FM_TEST_MODELS=chronos_bolt_small,tirex_zs ... -m pytest ...    (subset)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import fm_infer as F  # noqa: E402

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the GPU")
MODELS = (
    os.environ.get("FM_TEST_MODELS", "").split(",")
    if os.environ.get("FM_TEST_MODELS")
    else F.AVAILABLE
)
H = 24


@pytest.fixture(scope="module")
def dev():
    return F._cesnet_dev()


def _hist(x, t):
    return len(F.context(x, t, 10**9))


# ----------------------------------------------------------------------------- CPU tests of the context rule


def test_context_rule():
    """3.2/3.3: start after the latest gap longer than 24, carry forward over shorter gaps, never read after t."""
    x = np.arange(200, dtype=float)
    x[50:80] = np.nan  # 30-step gap: history starts at 80
    x[150:160] = np.nan  # 10-step gap: carried forward from x[149]
    c = F.context(x, 170, 10**9)
    assert len(c) == 91 and c[0] == 80
    assert np.all(c[150 - 80 : 160 - 80] == 149)
    assert len(F.context(x, 170, 40)) == 40
    y = x.copy()
    y[171:] = np.nan
    assert np.array_equal(F.context(y, 170, 512), F.context(x, 170, 512))
    z = np.arange(100, dtype=float)
    z[90:] = np.nan  # trailing gap of 10 at t = 99: filled; of 30: empty
    assert len(F.context(z, 99, 512)) == 100
    z2 = np.r_[np.arange(10.0), np.full(30, np.nan)]
    assert len(F.context(z2, 39, 512)) == 0


def test_context_maxima_recorded():
    """3.3: every available model has its configured maximum in env_rev1.json, read at the pinned revision."""
    env = F._read_env()
    for n in F.AVAILABLE:
        rec = env["models"][n]
        assert rec["revision"] == F.MODELS[n]["rev"] and len(rec["revision"]) == 40
        assert rec["context"]["max_context"] >= 512
    assert F.max_context("chronos_bolt_small", H) == 2048
    assert F.max_context("chronos2_zs", H) == 8192
    assert F.max_context("tirex_zs", H) == 2048
    assert F.max_context("chronos_zs", H) == 512 and F.max_context("ttm_zs", H) == 512


def test_check_weights():
    """3.1: hashes recomputed and equal to env_rev1.json; Chronos-Bolt-small, Chronos-2 and TiRex equal to FM2_FROZEN."""
    seen = F.check_weights()
    assert len(seen) >= len(F.AVAILABLE)


def test_check_weights_raises(tmp_path, monkeypatch):
    env = F._read_env()
    env["models"] = {"chronos_bolt_tiny": env["models"]["chronos_bolt_tiny"]}
    env["models"]["chronos_bolt_tiny"]["weights_sha256"] = {
        "model.safetensors": "0" * 64
    }
    p = tmp_path / "env.json"
    p.write_text(__import__("json").dumps(env))
    monkeypatch.setattr(F, "ENV_PATH", p)
    with pytest.raises(RuntimeError):
        F.check_weights()


# ----------------------------------------------------------------------------- GPU tests, one per model


@gpu
@pytest.mark.parametrize("name", MODELS)
def test_model(name, dev):
    x, parts = dev
    cap = F.max_context(name, H)
    spec = {"model": name}
    handle = F.fit(spec, x, parts, H, 42)
    # windows: 5,000 past points (val-B) and 600 past points (train); plus three val-A windows
    t_long, t_short = 4999, 599
    assert _hist(x, t_long) >= 5000 - 1 and _hist(x, t_short) == 600
    va = np.array(
        [parts["vala"][0] + 10, parts["vala"][0] + 200, parts["vala"][1] - H - 1]
    )
    t_ends = np.r_[t_long, t_short, va]
    a = F.predict(handle, spec, x, t_ends, H)
    b = F.predict(handle, spec, x, t_ends, H)
    # same input twice, identical output
    for k in a:
        assert np.array_equal(a[k], b[k]), f"{name}: {k} differs between two runs"
    # exact context lengths
    assert a["ctx_len"][0] == min(cap, _hist(x, t_long))
    assert a["ctx_len"][1] == min(cap, 600)
    # no value after t is read: replace everything after t by NaN, output unchanged
    for i, t in enumerate(t_ends[:3]):
        y = x.copy()
        y[t + 1 :] = np.nan
        alone = F.predict(handle, spec, x, [t], H)
        c = F.predict(handle, spec, y, [t], H)
        for k in a:
            assert np.array_equal(
                c[k][0], alone[k][0]
            ), f"{name}: {k} changes when values after t={t} are NaN"
            # fixed batch size: a window's forecast does not depend on the other windows of its call
            # (except Chronos-T5, whose 20 samples come from one random stream per call)
            if F.MODELS[name]["kind"] != "t5":
                assert np.array_equal(
                    alone[k][0], a[k][i]
                ), f"{name}: {k} depends on the other windows of the call"
    # quantiles monotone in the level, median is the point forecast
    assert a["p"].shape == (len(t_ends), H) and np.isfinite(a["p"]).all()
    if "q" in a:
        assert a["q"].shape == (len(t_ends), 9, H)
        assert np.all(np.diff(a["q"], axis=1) >= 0)
        assert np.array_equal(a["p"], a["q"][:, 4])
    if name == "ttm_zs":
        assert "q" not in a and "p_mean" not in a
    if name in ("tirex_zs", "flowstate_zs", "timesfm_zs"):
        assert "p_mean" in a and np.isfinite(a["p_mean"]).all()


@gpu
def test_model_receives_exact_tensor_length(dev, monkeypatch):
    """The tensor handed to the model call has exactly the 3.3 length (5,000 and 600 past points)."""
    x, _ = dev
    seen = []
    real = F._run

    def spy(name, obj, X, h, seed):
        seen.append(X.shape[1])
        return real(name, obj, X, h, seed)

    monkeypatch.setattr(F, "_run", spy)
    for name in [n for n in MODELS if n != "chronos_ft"]:
        seen.clear()
        F.predict(None, {"model": name}, x, [4999, 599], H)
        cap = F.max_context(name, H)
        want = sorted({min(cap, _hist(x, 4999)), min(cap, 600)})
        assert (
            sorted(set(seen)) == want
        ), f"{name}: model received {seen}, expected {want}"
