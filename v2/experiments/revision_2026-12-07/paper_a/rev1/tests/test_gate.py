"""Tests of the learned-weight mixture rules CHA-L and CHA-LR (DEVIATIONS_REV1 C31).
Synthetic arrays only."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R))
import learned_gate as lg  # noqa: E402

H = 6


def cell(m=900, n=300, seed=0):
    """Fit and eval rows: lookbacks with a daily cycle, two forecasts whose
    relative accuracy depends on the lookback's level, some missing targets."""
    r = np.random.default_rng(seed)

    def rows(k):
        lvl = r.normal(size=(k, 1))
        ctx = (
            lvl
            + np.sin(2 * np.pi * np.arange(168) / 24)[None, :]
            + 0.3 * r.normal(size=(k, 168))
        )
        y = lvl + r.normal(size=(k, H))
        good = (lvl > 0).astype(float)
        dec = y + (0.2 + 0.8 * (1 - good)) * r.normal(size=(k, H))
        fm = y + (0.2 + 0.8 * good) * r.normal(size=(k, H))
        return y, dec, fm, ctx

    yf, df, ff, cf = rows(m)
    yf[r.random(yf.shape) < 0.03] = np.nan
    ye, de, fe, ce = rows(n)
    return (yf, df, ff, cf), (ye, de, fe, ce)


def test_eval_rows_do_not_influence_gate():
    fit, ev = cell()
    a = lg.gate_arms(*fit, *ev, H, 42)
    r = np.random.default_rng(9)
    noise = tuple(r.normal(0, 5, x.shape) for x in ev)
    k = 100  # the first k eval rows stay, the rest becomes noise
    ev2 = tuple(np.concatenate([x[:k], z[k:]]) for x, z in zip(ev, noise))
    b = lg.gate_arms(*fit, *ev2, H, 42)
    for kind in ("cha_l", "cha_lr"):
        assert np.array_equal(a["w_" + kind][:k], b["w_" + kind][:k])
        assert np.array_equal(a[kind][:k], b[kind][:k])
    # same gate on the fit rows, whatever the eval rows were
    f = lg._context_features(fit[3])
    m1, _ = lg.fit_gate("cha_lr", f, fit[1], fit[2], fit[0], 42)
    c = lg.gate_arms(*fit, *noise, H, 42)
    assert np.array_equal(
        lg.apply_gate(m1, lg._context_features(noise[3])), c["w_cha_lr"]
    )


def test_weight_in_unit_interval_and_shapes():
    fit, ev = cell()
    out = lg.gate_arms(*fit, *ev, H, 1)
    for kind in ("cha_l", "cha_lr"):
        w = out["w_" + kind]
        assert w.shape == (300,) and out[kind].shape == (300, H)
        assert np.all((w >= 0) & (w <= 1))
        lo = np.minimum(ev[1], ev[2])
        hi = np.maximum(ev[1], ev[2])
        assert np.all(out[kind] >= lo - 1e-12) and np.all(out[kind] <= hi + 1e-12)
    # extreme lookbacks saturate the sigmoid, but stay inside [0, 1]
    ext = tuple(x.copy() for x in ev)
    ext[3][:] *= 1e4
    out = lg.gate_arms(*fit, *ext, H, 1)
    assert all(np.all((out[k] >= 0) & (out[k] <= 1)) for k in ("w_cha_l", "w_cha_lr"))


def test_identical_experts_give_them():
    fit, ev = cell()
    fit = (fit[0], fit[1], fit[1].copy(), fit[3])
    ev = (ev[0], ev[1], ev[1].copy(), ev[3])
    out = lg.gate_arms(*fit, *ev, H, 42)
    assert np.array_equal(out["cha_l"], ev[1]) and np.array_equal(out["cha_lr"], ev[1])


def test_deterministic_for_seed():
    fit, ev = cell()
    a = lg.gate_arms(*fit, *ev, H, 7)
    torch.manual_seed(123)  # the global generator does not matter
    b = lg.gate_arms(*fit, *ev, H, 7)
    c = lg.gate_arms(*fit, *ev, H, 8)
    for k in a:
        assert np.array_equal(a[k], b[k])
    assert not np.array_equal(a["w_cha_l"], c["w_cha_l"])


@pytest.mark.parametrize("kind", ["cha_l", "cha_lr"])
@pytest.mark.parametrize("restore", [True, False])
def test_best_epoch_restore(kind, restore, monkeypatch):
    """Fit rows where the decomposition forecast is exact in the first 80 % and
    the frozen expert in the last 20 %: training pushes the weight up and the
    held-out loss rises, so the best epoch is early and must be restored."""
    monkeypatch.setattr(lg, "_RESTORE_BEST", restore)
    r = np.random.default_rng(0)
    m = 500
    ctx = r.normal(size=(m, 168))
    y = r.normal(size=(m, H))
    noise = r.normal(size=(m, H))
    cut = int(0.8 * m)
    dec = np.where(np.arange(m)[:, None] < cut, y, y + noise)
    fm = np.where(np.arange(m)[:, None] < cut, y + noise, y)
    f = lg._context_features(ctx)
    mlp, info = lg.fit_gate(kind, f, dec, fm, y, 42)
    curve = info["holdout_curve"]
    assert info["cut"] == cut and info["best_epoch"] < len(curve) - 1
    assert curve[-1] > min(curve) + 1e-3
    a = lg.apply_gate(mlp, f[cut:])
    mix = a[:, None] * dec[cut:] + (1 - a[:, None]) * fm[cut:]
    mse = float(np.mean((mix - y[cut:]) ** 2))
    target = min(curve) if restore else curve[-1]
    assert abs(mse - target) <= 1e-5 * target


def test_masked_targets_and_too_few_rows():
    fit, ev = cell()
    y = fit[0].copy()
    y[:, :] = np.nan
    with pytest.raises(ValueError):
        lg.gate_arms(y, *fit[1:], *ev, H, 42)
    small = tuple(
        x[:9] for x in fit
    )  # cut = 8 of 9 rows ... one held-out row may be all missing
    small[0][8] = np.nan
    with pytest.raises(ValueError):
        lg.gate_arms(*small, *ev, H, 42)


def test_seconds_per_call():
    fit, ev = cell(m=1000, n=1000)
    t0 = time.perf_counter()
    lg.gate_arms(*fit, *ev, H, 42)
    assert time.perf_counter() - t0 < 10
