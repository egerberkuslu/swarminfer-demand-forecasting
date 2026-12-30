"""Tests of the decomposition expert (REPAIR_PREREG_REV1 3.4 and 3.6; BUILD_SPEC tests).

1. no look-ahead (V2, V3)       2. train and predict paths agree (V2, V3)
3. V1 fidelity to the published validation forecast
4. best-epoch restore            5. a val-A without a window raises
All fits run on the CPU and are small.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

R = Path(__file__).resolve().parents[1]
Z = R.parents[3]
sys.path.insert(0, str(R))
import dec_expert as de  # noqa: E402

H = 6
PARTS = {"train": (0, 700), "vala": (700, 800), "valb": (800, 900), "test": (900, 1000)}
SPEC = {
    "V2": {"variant": "V2", "device": "cpu"},
    "V3": {"variant": "V3", "device": "cpu"},
}


def synth(n=1000, seed=0):
    r = np.random.default_rng(seed)
    t = np.arange(n)
    x = (
        0.002 * t
        + np.sin(2 * np.pi * t / 24)
        + 0.3 * np.sin(2 * np.pi * t / 168)
        + 0.2 * r.standard_normal(n)
    )
    x[300:305] = np.nan  # short gap: carried forward for inputs, masked as target
    x[650] = np.nan
    x[760] = np.nan  # a missing val-A target
    return x


@pytest.fixture(autouse=True)
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr(de, "CACHE_DIR", tmp_path / "cache")
    return tmp_path


@pytest.fixture(scope="module")
def handles(tmp_path_factory):
    old = de.CACHE_DIR
    de.CACHE_DIR = tmp_path_factory.mktemp("cache_fit")
    s = synth()
    out = {v: de.fit(SPEC[v], s, PARTS, H, 42) for v in ("V2", "V3")}
    de.CACHE_DIR = old
    return s, out


def _fresh_cache(monkeypatch, tmp_path, name):
    monkeypatch.setattr(de, "CACHE_DIR", tmp_path / name)


# --- 1. no look-ahead -------------------------------------------------------


@pytest.mark.parametrize("v", ["V2", "V3"])
def test_no_lookahead_samples(v, monkeypatch, tmp_path):
    s = synth()
    L = de.LOOKBACK[v]
    key = de.series_key(s, PARTS)
    orig = de.origins_in(s, PARTS["train"], H, L)
    assert len(orig) > 50
    rng = np.random.default_rng(1)
    for t in orig[[0, len(orig) // 3, len(orig) // 2, -1]]:
        _fresh_cache(monkeypatch, tmp_path, f"a{t}")
        X1, Y1 = de.samples(s, [t], L, H, key)
        s2 = s.copy()
        s2[t + H + 1 :] = rng.normal(5, 3, len(s) - t - H - 1)
        _fresh_cache(monkeypatch, tmp_path, f"b{t}")
        X2, Y2 = de.samples(s2, [t], L, H, key)
        assert np.array_equal(X1, X2) and np.array_equal(Y1, Y2, equal_nan=True)
        s3 = s.copy()
        s3[t + H] += 1.0  # the last target itself does change the target
        _, Y3 = de.samples(s3, [t], L, H, key)
        assert not np.array_equal(Y1, Y3, equal_nan=True)


@pytest.mark.parametrize("v", ["V2", "V3"])
def test_no_lookahead_fit_reads_nothing_after_vala(v, handles):
    s, hd = handles
    s2 = s.copy()
    s2[PARTS["vala"][1] :] = 100.0
    h2 = de.fit(SPEC[v], s2, PARTS, H, 42)
    assert h2["info"]["val_curve"] == hd[v]["info"]["val_curve"]


@pytest.mark.parametrize("v", ["V2", "V3"])
def test_no_lookahead_predict(v, handles, monkeypatch, tmp_path):
    s, hd = handles
    rng = np.random.default_rng(2)
    for t in (805, 850, 900, 990):
        _fresh_cache(monkeypatch, tmp_path, f"p{t}")
        p1 = de.predict(hd[v], SPEC[v], s, [t], H)["p"]
        s2 = s.copy()
        s2[t + 1 :] = rng.normal(-4, 2, len(s) - t - 1)
        _fresh_cache(monkeypatch, tmp_path, f"q{t}")
        p2 = de.predict(hd[v], SPEC[v], s2, [t], H)["p"]
        p3 = de.predict(hd[v], SPEC[v], s[: t + 1], [t], H)["p"]
        assert p1.shape == (1, H)
        assert np.array_equal(p1, p2) and np.array_equal(p1, p3)


# --- 2. train and predict paths agree --------------------------------------


@pytest.mark.parametrize("v", ["V2", "V3"])
def test_train_predict_paths_agree(v, handles, monkeypatch, tmp_path):
    s, hd = handles
    L = de.LOOKBACK[v]
    key = hd[v]["key"]
    sv = s[: PARTS["vala"][1]]
    orig = de.origins_in(sv, PARTS["train"], H, L)
    pick = orig[[0, len(orig) // 2, -1]]
    _fresh_cache(monkeypatch, tmp_path, "train")
    Xtr, Ytr = de.samples(sv, pick, L, H, key)

    seen = []
    model = hd[v]["model"]
    hook = model.register_forward_hook(lambda m, i, o: seen.append(i[0].cpu().numpy()))
    try:
        for j, t in enumerate(pick):
            _fresh_cache(monkeypatch, tmp_path, f"pred{t}")  # cold cache, short series
            de.predict(hd[v], SPEC[v], s[: t + 1], [t], H)
            assert np.array_equal(seen[-1][0], Xtr[j])  # bit for bit
    finally:
        hook.remove()

    trend, seas, _ = de.per_origin(sv, pick, L, key)
    y = sv[pick[:, None] + np.arange(1, H + 1)[None, :]]
    rec = trend[:, :H].astype(np.float64) + seas[:, :H].astype(np.float64) + Ytr
    ok = np.isfinite(y)
    assert np.abs(rec[ok] - y[ok]).max() < 1e-6


def test_cache_hit_equals_computation(monkeypatch, tmp_path):
    s = synth()
    key = de.series_key(s, PARTS)
    t = np.array([400, 500, 690])
    a = de.per_origin(s, t, 168, key)
    b = de.per_origin(s, t, 168, key)  # read from the cache written by the first call
    for x, y in zip(a, b):
        assert np.array_equal(x, y)
    s2 = s.copy()
    s2[495] += 1.0  # a changed context must not be served from the cache
    c = de.per_origin(s2, t, 168, key)
    assert np.array_equal(c[2][0], a[2][0]) and not np.array_equal(c[2][1], a[2][1])


def test_context_is_core_library():
    import rev1_lib

    assert de.context is rev1_lib.context


# --- 3. V1 fidelity ---------------------------------------------------------

CKPT = Z / "outputs/checkpoints/cesnet__cha_hybrid_v3__h6__s42.pt"
VALF = Z / "experiments/fix_2026-10-11/val_forecasts/cesnet__h6__s42.npz"
SCALED = Z / "data/processed/splits/cesnet/series_scaled.parquet"


PUBLISHED = CKPT.exists() and VALF.exists() and SCALED.exists()


def _published():
    """CESNET as the published pipeline saw it (scaled, gaps filled), its split
    70/15/15 (train 4703, val 1008 points) and the published val windows (last
    target in val), h = 6, seed 42."""
    import pandas as pd

    s = pd.read_parquet(SCALED)["value"].to_numpy(np.float64)
    parts = {"train": (0, 4703), "vala": (4703, 5711), "test": (5711, len(s))}
    t_ends = np.arange(4703, 5711) - H
    ref = np.load(VALF)
    y = s[t_ends[:, None] + np.arange(1, H + 1)[None, :]]
    assert np.abs(y - ref["y_val"]).max() < 1e-6  # same windows as the saved file
    return s, parts, t_ends, ref["dec_val"]


@pytest.mark.skipif(
    not (PUBLISHED and torch.cuda.is_available()), reason="published files, GPU"
)
def test_v1_fidelity_retrain(monkeypatch):
    """V1 fitted by this module (train-prefixed val-A, restore switched off) on
    the published split reproduces the published validation forecast: one GPU
    fit of about 8 s, as the published model was trained on the GPU."""
    monkeypatch.setattr(de, "_RESTORE_BEST", False)
    s, parts, t_ends, ref = _published()
    hd = de.fit({"variant": "V1", "device": "cuda"}, s, parts, H, 42)
    p = de.predict(hd, {"variant": "V1"}, s, t_ends, H)["p"]
    assert p.shape == ref.shape
    assert np.abs(p - ref).max() < 1e-4
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)[
        "lstm_residual_state_dict"
    ]
    sd = hd["model"].model.state_dict()
    assert all(torch.equal(sd[k].cpu(), ck[k]) for k in ck)  # the very same weights


@pytest.mark.skipif(not PUBLISHED, reason="published files")
def test_v1_fidelity_published_checkpoint(monkeypatch):
    """The published residual-LSTM weights loaded into this module's V1: STL,
    Theta (made for h = 24 and sliced), seasonal repeat, windowing and the darts
    predict path give the saved forecast on the CPU."""
    monkeypatch.setattr(de, "_RESTORE_BEST", False)
    s, parts, t_ends, ref = _published()
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    model = de._v1_from_state_dict(ck["lstm_residual_state_dict"], H, 42, 168, "cpu")
    hd = {
        "variant": "V1",
        "L": 168,
        "h": H,
        "seed": 42,
        "key": de.series_key(s, parts),
        "device": "cpu",
        "model": model,
    }
    p = de.predict(hd, {"variant": "V1"}, s, t_ends, H)["p"]
    assert p.shape == ref.shape
    assert np.abs(p - ref).max() < 1e-4


# --- 4. best-epoch restore --------------------------------------------------


def _conflict_data(seed=0):
    r = np.random.default_rng(seed)
    X = r.normal(size=(512, 48)).astype(np.float32)
    f = 3.0 * X[:, -5:].mean(axis=1, keepdims=True) * np.ones((1, H))
    Xv = r.normal(size=(256, 48)).astype(np.float32)
    fv = -3.0 * Xv[:, -5:].mean(axis=1, keepdims=True) * np.ones((1, H))
    return X, f, Xv, fv


@pytest.mark.parametrize("restore", [True, False])
def test_best_epoch_restore_v2_head(restore, monkeypatch):
    monkeypatch.setattr(de, "_RESTORE_BEST", restore)
    X, Y, Xv, Yv = _conflict_data()
    model, info = de.train_head(X, Y, Xv, Yv, H, 42, "cpu")
    curve = info["val_curve"]
    assert int(np.argmin(curve)) < len(curve) - 1 and curve[-1] > 1.05 * min(curve)
    t = lambda a: torch.as_tensor(a, dtype=torch.float32)  # noqa: E731
    loss = de._eval_loss(model, t(Xv), t(Yv), t(np.ones_like(Yv)))
    target = min(curve) if restore else curve[-1]
    assert abs(loss - target) <= 1e-6 * target


def test_best_epoch_restore_v1_darts():
    """V1 on a series whose train part has lag-1 correlation +0.9 and whose
    val-A has -0.9: the val-A loss rises after the first epochs. The val-A part
    gives exactly 64 windows (one darts batch), so the recomputed MSE equals the
    logged val_loss of the restored epoch."""
    r = np.random.default_rng(0)
    L, h, ntr, nva = 48, 1, 700, 64
    e = r.normal(size=ntr + nva)
    x = np.zeros(ntr + nva)
    for i in range(1, ntr + nva):
        x[i] = (0.9 if i < ntr else -0.9) * x[i - 1] + e[i]
    parts = {"train": (0, ntr), "vala": (ntr, ntr + nva)}
    hd = de.fit({"variant": "V1", "lookback": L, "device": "cpu"}, x, parts, h, 42)
    curve = hd["info"]["val_curve"]
    assert int(np.argmin(curve)) < len(curve) - 1 and curve[-1] > 1.02 * min(curve)
    va = de._v1_residual_series(
        de._fill_short_gaps(x[ntr - L :]), np.isfinite(x[ntr - L :])
    )
    v = va[0][0].values().ravel()
    W = np.lib.stride_tricks.sliding_window_view(v, L + h)
    assert len(W) == 64
    mod = hd["model"].model.eval()
    with torch.no_grad():
        out = mod((torch.as_tensor(W[:, :L, None], dtype=torch.float32), None, None))
    mse = float(((out.reshape(-1, h).numpy() - W[:, L:]) ** 2).mean())
    assert abs(mse - min(curve)) <= 1e-5 * min(curve)


# --- 5. val-A without a window raises ---------------------------------------


@pytest.mark.parametrize("v", ["V1", "V2", "V3"])
def test_short_vala_raises(v):
    s = synth()
    short = {
        "train": (0, 700),
        "vala": (700, 704),
        "valb": (704, 900),
        "test": (900, 1000),
    }
    with pytest.raises(RuntimeError, match="val-A yields no window"):
        de.fit({"variant": v, "device": "cpu"}, s, short, H, 42)
    gap = s.copy()
    gap[690:800] = np.nan  # val-A entirely missing
    with pytest.raises(RuntimeError, match="val-A yields no window"):
        de.fit({"variant": v, "device": "cpu"}, gap, PARTS, H, 42)


def test_cache_add_memory_and_content(tmp_path):
    """Merging into a cache of several thousand rows keeps memory linear in the rows (the first version grew with their
    square and exhausted the machine), replaces rows of the same origin and keeps the rows sorted by origin.
    """
    import resource

    import dec_expert as D

    L, n_old, n_new = 512, 4000, 1500
    rng = np.random.default_rng(0)
    path = tmp_path / "k_L512.npz"

    def rows(ts, seed):
        g = np.random.default_rng(seed)
        m = len(ts)
        return (
            ts,
            g.integers(0, 2**40, m),
            g.normal(size=(m, D.H_MAX)).astype(np.float32),
            g.normal(size=(m, D.H_MAX)).astype(np.float32),
            g.normal(size=(m, L)).astype(np.float32),
        )

    t_old = np.arange(1000, 1000 + n_old)
    old = rows(t_old, 1)
    D._cache_add(path, *old)
    t_new = np.concatenate(
        [
            np.arange(1000 + n_old - 100, 1000 + n_old),
            np.arange(9000, 9000 + n_new - 100),
        ]
    )
    t_new = rng.permutation(t_new)
    new = rows(t_new, 2)
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    D._cache_add(path, *new)
    grew_mb = (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before) / 1024
    assert grew_mb < 400, grew_mb  # the quadratic version needed tens of gigabytes here
    with np.load(path) as z:
        T, H, TR, SE, RE = z["t"], z["chash"], z["trend"], z["seas"], z["resid"]
    assert len(T) == n_old + n_new - 100 and np.all(np.diff(T) > 0)
    pos = {int(x): i for i, x in enumerate(T)}
    for j in (
        0,
        57,
        n_new - 1,
    ):  # new rows are stored as given, also where they replace an old origin
        i = pos[int(t_new[j])]
        assert (
            H[i] == new[1][j]
            and np.array_equal(RE[i], new[4][j])
            and np.array_equal(TR[i], new[2][j])
        )
    for j in (0, 1234, n_old - 101):  # untouched old rows survive
        i = pos[int(t_old[j])]
        assert (
            H[i] == old[1][j]
            and np.array_equal(RE[i], old[4][j])
            and np.array_equal(SE[i], old[3][j])
        )
