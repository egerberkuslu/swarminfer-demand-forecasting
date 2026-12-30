"""Tests of the baselines (REPAIR_PREREG_REV1 3.3 and 3.4; deep_base.py, stat_base.py).

1. best-epoch restore (darts, verified against darts' own checkpoint of the best epoch; PatchTST)
2. a fit whose val-A yields no window raises
3. sample_configs is deterministic, configuration 1 is the published one (prints the twelve)
4. no model reads a value after t; fits read train and val-A only
5. every model returns finite forecasts of shape (n, h) on a short synthetic series
All deep fits run on the CPU and are small (the budget is overridden through the spec).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ["REV1_DEEP_DEVICE"] = "cpu"  # keep the shared GPU free

import numpy as np
import pytest
import torch

R = Path(__file__).resolve().parents[1]
Z = R.parents[3]
sys.path.insert(0, str(R))
import deep_base as D  # noqa: E402
import rev1_lib as RL  # noqa: E402
import stat_base as S  # noqa: E402

torch.set_num_threads(4)
H = 6
N = 1400
PARTS = RL.make_parts(N)  # train 0-840, vala 840-980, valb 980-1190, test 1190-1400
TINY = {"n_epochs": 2, "patience": 2}


def synth(n=N, seed=0, gaps=True):
    """Daily cycle, slow trend and noise; two short gaps (filled for inputs, masked as
    targets), one in train and one in val-B."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    x = np.sin(2 * np.pi * t / 24) + 0.3 * np.sin(2 * np.pi * t / 168) + 1e-4 * t
    x = x + 0.2 * rng.standard_normal(n)
    if gaps:
        x[300:305] = np.nan
        x[1050:1053] = np.nan
    return x


def ends(part, n_max=12, need=168):
    return S.window_ends(synth(), PARTS, part, H, need)[:n_max]


# ------------------------------------------------------------------ 1. best epoch
def _restore_series(n=N):
    """White noise: a fit with a large learning rate first learns the mean and then
    overfits train, so the val-A loss has a clear minimum before the last epoch."""
    return np.random.default_rng(1).standard_normal(n)


@pytest.mark.parametrize("family,lr", [("dlinear", 3e-2), ("patchtst", 3e-3)])
def test_best_epoch_restore(family, lr):
    """3.4: the weights of the epoch with the lowest val-A loss are the ones used. The val-A
    MSE of the restored model, recomputed through predict() on every val-A window, equals
    the minimum of the val-A losses logged during training, not the last one; for darts the
    restored file is darts' own ModelCheckpoint of the best epoch."""
    x = _restore_series()
    spec = {**D.published(family, 0), "n_epochs": 12, "patience": 12, "lr": lr}
    hd = D.fit(spec, x, PARTS, H, 42)
    v = np.array(hd["val_losses"])
    print(family, "val-A losses", np.round(v, 4), "best epoch", hd["best_epoch"])
    assert hd["epochs_run"] == 12
    assert hd["best_epoch"] < hd["epochs_run"] - 1, "no minimum before the last epoch"
    assert v[-1] > v.min() * 1.02
    a, b = PARTS["vala"]
    tv = np.arange(a - 1, b - H)  # every val-A window (inputs reach into train)
    p = D.predict(hd, spec, x, tv, H)["p"]
    mse = float(np.mean((RL.targets(x, tv, H) - p) ** 2))
    assert mse == pytest.approx(v.min(), rel=1e-4)
    assert hd["n_val_windows"] == tv.size
    if family != "patchtst":
        assert hd["best_checkpoint"].startswith(f"best-epoch={hd['best_epoch']}-")


# ------------------------------------------------------------------ 2. val-A without a window
@pytest.mark.parametrize("family", ["lstm", "patchtst"])
def test_no_vala_window_raises(family):
    x = synth()
    x[PARTS["vala"][0] - 10 : PARTS["vala"][1]] = np.nan  # val-A lost entirely
    with pytest.raises(RuntimeError, match="val-A yields no window"):
        D.fit({**D.published(family, 0), **TINY}, x, PARTS, H, 42)


def test_vala_shorter_than_horizon_raises():
    parts = {
        "train": (0, 900),
        "vala": (900, 904),
        "valb": (904, 1150),
        "test": (1150, N),
    }
    with pytest.raises(RuntimeError, match="val-A yields no window"):
        D.fit({**D.published("dlinear", 0), **TINY}, synth(), parts, H, 42)


# ------------------------------------------------------------------ 3. configurations
def test_sample_configs_deterministic_and_published():
    from src.training.grid import DEEP_DEFAULTS, MODEL_CONFIGS

    for fi, fam in enumerate(D.FAMILIES):
        for ti, trace in enumerate(D.DEV_TRACES):
            a, b = D.sample_configs(fam, ti), D.sample_configs(fam, ti)
            assert a == b and len(a) == 12
            (base,) = [c for r, v, c, _ in MODEL_CONFIGS if r == fam and v == fam]
            want = {k: v for k, v in base.items() if k not in DEEP_DEFAULTS}
            f = D.ABASE_SEARCH / f"{trace}_{fam}_h6.json"
            if f.exists():  # the six families tuned by ABASE: their h = 6 choice
                ch = json.loads(f.read_text())["chosen"]
                want.update({k: v for k, v in ch.items() if k not in DEEP_DEFAULTS})
            assert a[0] == {"model": fam, "lr": 1e-3, "input_chunk_length": 168, **want}
            wkey, widths = D.WIDTH[fam]
            combos = set()
            for c in a[1:]:
                assert 1e-4 <= c["lr"] <= 3e-3 and c["input_chunk_length"] in (168, 512)
                assert c[wkey] in widths
                for dk in D.DEPTH[fam]:
                    assert c[dk] in (1, 2, 3)
                if fam != "dlinear":
                    assert c["dropout"] in (0.0, 0.1, 0.2, 0.3)
                combos.add(
                    tuple(c[k] for k in (wkey, *D.DEPTH[fam], "input_chunk_length"))
                    + (c.get("dropout"),)
                )
            assert len(combos) == (6 if fam == "dlinear" else 11)  # without replacement
            assert len({c["lr"] for c in a[1:]}) == 11
    # draws do not depend on the trace, only the published first configuration does
    assert D.sample_configs("lstm", 0)[1:] == D.sample_configs("lstm", 4)[1:]
    assert D.sample_configs("lstm", 0)[0]["hidden_dim"] == 64  # cesnet ABASE choice
    assert (
        D.sample_configs("lstm", 4)[0]["hidden_dim"] == 32
    )  # nab_twitter ABASE choice
    print("\nsample_configs('tft', 0):")
    for i, c in enumerate(D.sample_configs("tft", 0), 1):
        print(i, json.dumps(c, sort_keys=True))


# ------------------------------------------------------------------ 4 and 5. deep models
@pytest.mark.parametrize("family", D.FAMILIES)
def test_deep_shape_finite_no_lookahead(family):
    """One small fit per family: finite (n, h) forecasts, the forecast at t unchanged when
    every value after t is NaN or noise; TFT also gives (n, 9, h) quantiles
    whose 0.5 row is the point forecast (quantiles may cross; they are not sorted)."""
    x = synth()
    spec = {**D.published(family, 0), **TINY}
    hd = D.fit(spec, x, PARTS, H, 42)
    for part in ("vala", "valb"):
        tv = ends(part)
        out = D.predict(hd, spec, x, tv, H)
        assert out["p"].shape == (tv.size, H) and np.isfinite(out["p"]).all()
        if family == "tft":
            assert out["q"].shape == (tv.size, 9, H)
            assert np.allclose(out["q"][:, 4], out["p"])
    t = int(ends("valb")[5])
    base = D.predict(hd, spec, x, [t], H)["p"]
    for fill in (np.nan, 99.0):
        y = x.copy()
        y[t + 1 :] = fill
        assert np.array_equal(D.predict(hd, spec, y, [t], H)["p"], base)


def test_deep_fit_reads_train_and_vala_only():
    x = synth()
    spec = {**D.published("dlinear", 0), **TINY}
    y = x.copy()
    y[PARTS["vala"][1] :] = np.random.default_rng(5).standard_normal(
        N - PARTS["vala"][1]
    )
    tv = ends("vala")
    a = D.predict(D.fit(spec, x, PARTS, H, 42), spec, x, tv, H)["p"]
    b = D.predict(D.fit(spec, y, PARTS, H, 42), spec, x, tv, H)["p"]
    assert np.allclose(a, b, atol=1e-6)


def test_deep_contexts_equal_rev1_context():
    x = synth()
    for L in (168,):
        for t in ends("valb", 4):
            assert np.allclose(D.contexts(x, [t], L)[0], RL.context(x, t, L), atol=1e-6)
        a, b = PARTS["train"]
        for idx, val in S.segments(x, a, b, L + H):
            t = int(idx[L + 3])
            assert np.allclose(val[3 + 1 : L + 3 + 1], RL.context(x, t, L))


# ------------------------------------------------------------------ 4 and 5. statistical models
STAT_SPECS = [
    {"model": "naive", "length": 168},
    {"model": "seasonal_naive", "length": 168},
    {"model": "arima", "length": 168, "order": (1, 1, 1)},
    {"model": "farima", "length": 168, "arma_order": (1, 1)},
    {"model": "holt_winters", "length": 168},
    {"model": "theta", "length": 168},
    {"model": "xgboost", "length": 168, "max_depth": 3},
    {"model": "theta", "length": 512},
]


@pytest.mark.parametrize(
    "spec", STAT_SPECS, ids=lambda s: f"{s['model']}-{s['length']}"
)
def test_stat_shape_finite_no_lookahead(spec):
    x = synth()
    hd = S.fit(spec, x, PARTS, H, 42)
    tv = ends("valb", 6, need=spec["length"])
    out = S.predict(hd, spec, x, tv, H)
    assert out["p"].shape == (tv.size, H) and np.isfinite(out["p"]).all()
    t = int(tv[3])
    base = S.predict(hd, spec, x, [t], H)["p"]
    for fill in (np.nan, 99.0):
        y = x.copy()
        y[t + 1 :] = fill
        assert np.array_equal(S.predict(hd, spec, y, [t], H)["p"], base)


def test_stat_fits_read_train_only():
    """ARIMA, FARIMA and XGBoost fit on train windows only (val-A enters only via select)."""
    x = synth()
    y = x.copy()
    y[PARTS["train"][1] :] = 5.0
    tv = ends("valb", 4)
    for spec in STAT_SPECS:
        a = S.predict(S.fit(spec, x, PARTS, H, 42), spec, x, tv, H)["p"]
        b = S.predict(S.fit(spec, y, PARTS, H, 42), spec, x, tv, H)["p"]
        assert np.array_equal(a, b), spec


def test_seasonal_naive_is_one_day_back():
    x = synth(gaps=False)
    t = 1100
    p = S.predict(None, {"model": "seasonal_naive", "length": 168}, x, [t], 30)["p"][0]
    want = [x[t + 1 + k - 24 * (1 + k // 24)] for k in range(30)]
    assert np.allclose(p, want)


def test_controls_on_any_series():
    """K1 (seasonal-naive) and K2 (Theta) need no fit and run on any series."""
    x = synth(n=900, seed=3, gaps=False) * 7 + 2
    parts = RL.make_parts(900)
    tv = S.window_ends(x, parts, "valb", 24, 512)
    for m in ("seasonal_naive", "theta"):
        spec = {"model": m, "length": 168}
        assert S.fit(spec, x, parts, 24, 42) is None
        assert np.isfinite(S.predict(None, spec, x, tv[:3], 24)["p"]).all()


def test_select_ties_and_choice():
    x = synth()
    res = S.select("xgboost", x, PARTS, H)
    rmse = [r["vala_rmse"] for r in res["rows"]]
    assert res["chosen"] == res["rows"][int(np.argmin(rmse))]["spec"]
    assert [r["spec"]["length"] for r in res["rows"]] == [168, 168, 512, 512]


def test_window_without_full_context_raises():
    x = synth()
    with pytest.raises(ValueError, match="gap-free points"):
        S.predict(None, {"model": "theta", "length": 512}, x, [400], H)


def test_auto_order_needs_pmdarima():
    try:
        import pmdarima  # noqa: F401
    except ImportError:
        with pytest.raises(ImportError):
            S.fit({"model": "arima", "length": 168}, synth(), PARTS, H, 42)
    else:
        pytest.skip("pmdarima installed")
