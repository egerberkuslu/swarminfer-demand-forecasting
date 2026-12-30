"""Decomposition expert with a seasonal period and lookback given in the spec (stage C2, REPAIR_PREREG_REV1.md section 6;
DEVIATIONS_REV1.md D3).

dec_expert.py fixes the STL period at 24 (module constant PERIOD) and reads the lookback of a variant from LOOKBACK
(spec["lookback"] overrides it for tests only). On the 5-minute traces of stage C2 the period is one day in steps (288)
and, by D3, the lookback is 1,024. This module is the same expert with spec["period"] (default 24) and spec["lookback"]
(default the variant's): every helper of dec_expert that does not depend on the period is called as it is (STL, Theta
trend, seasonal repeat, contexts, cache merge, head and its training, the darts V1 model and its best-state callback);
only the functions that used the constant PERIOD are restated here with the period as an argument:
  _one_origin, per_origin, samples          (V2, V3: window STL, Theta trend, seasonal repeat; own cache file per period)
  _v1_residual_series, _fit_v1              (V1: whole-train STL residual, minimum chunk 2 * period + 8)
For period 24 and the variant's lookback the forecasts equal those of dec_expert (tests/test_c1.py checks V1 and V2).

Interface (BUILD_SPEC addendum): fit(spec, series, parts, h, seed) -> handle; predict(handle, spec, series, t_ends, h).
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

import dec_expert as D

CACHE_DIR = Path(__file__).resolve().parent / "out" / "cache_dec_period"


def _one_origin(ctx32: np.ndarray, period: int):
    """dec_expert._one_origin with the STL period and the seasonal repeat at `period`."""
    tr, se, re = D._stl_decompose(ctx32, period=period)
    return (
        D._trend_forecast_theta(tr, D.H_MAX, seasonality=1),
        D._seasonal_forecast(se, D.H_MAX, period),
        re,
    )


def per_origin(series, t_ends, L: int, key: str, period: int):
    """dec_expert.per_origin with the period (cache file <key>_P<period>_L<L>.npz in CACHE_DIR, rows used only when the
    hash of the cached context equals the recomputed one)."""
    t_ends = np.asarray(t_ends, dtype=np.int64)
    X = D._contexts(series, t_ends, L)
    hashes = np.array([D._ctx_hash(x) for x in X], dtype=np.int64)
    n = len(t_ends)
    trend = np.empty((n, D.H_MAX), np.float32)
    seas = np.empty((n, D.H_MAX), np.float32)
    resid = np.empty((n, L), np.float32)
    path = CACHE_DIR / f"{key}_P{int(period)}_L{L}.npz"
    cached = {}
    if path.exists():
        with np.load(path) as z:
            ct, ch = z["t"], z["chash"]
            ctr, cse, cre = z["trend"], z["seas"], z["resid"]
        cached = {int(t): j for j, t in enumerate(ct)}
    todo = []
    for i, (t, hh) in enumerate(zip(t_ends, hashes)):
        j = cached.get(int(t))
        if j is not None and ch[j] == hh:
            trend[i], seas[i], resid[i] = ctr[j], cse[j], cre[j]
        else:
            todo.append(i)
    for i in todo:
        trend[i], seas[i], resid[i] = _one_origin(X[i], period)
    if todo:
        D._cache_add(
            path, t_ends[todo], hashes[todo], trend[todo], seas[todo], resid[todo]
        )
    assert (
        np.isfinite(trend).all()
        and np.isfinite(seas).all()
        and np.isfinite(resid).all()
    )
    return trend, seas, resid


def samples(series, t_ends, L: int, h: int, key: str, period: int):
    """dec_expert.samples with the period."""
    trend, seas, resid = per_origin(series, t_ends, L, key, period)
    base = trend[:, :h].astype(np.float64) + seas[:, :h].astype(np.float64)
    idx = np.asarray(t_ends)[:, None] + np.arange(1, h + 1)[None, :]
    Y = np.asarray(series, dtype=np.float64)[idx] - base
    assert resid.shape == (len(t_ends), L) and Y.shape == (len(t_ends), h)
    return resid, Y


def _fit_v23(s, parts, h, seed, L, key, device, period):
    """dec_expert._fit_v23 with the period."""
    t0 = time.perf_counter()
    o_tr = D.origins_in(s, parts["train"], h, L)
    o_va = D.origins_in(s, parts["vala"], h, L)
    Xtr, Ytr = samples(s, o_tr, L, h, key, period)
    Xva, Yva = samples(s, o_va, L, h, key, period)
    t1 = time.perf_counter()
    keep = np.isfinite(Ytr).any(axis=1)
    model, info = D.train_head(Xtr[keep], Ytr[keep], Xva, Yva, h, seed, device)
    info.update(
        n_train=int(keep.sum()),
        n_vala=int(len(o_va)),
        precompute_seconds=t1 - t0,
        train_seconds=time.perf_counter() - t1,
    )
    return model, info


def _v1_residual_series(filled, observed, period):
    """dec_expert._v1_residual_series with the period."""
    chunk = D._largest_finite_chunk(filled, min_len=2 * period + 8)
    if chunk is None:
        return None
    a, b = chunk
    _, _, r = D._stl_decompose(filled[a:b].astype(np.float32), period=period)
    full = np.full(filled.shape, np.nan, dtype=np.float32)
    full[a:b] = r
    return D._chunks_with_weights(full, observed.astype(np.float32))


def _fit_v1(s, parts, h, seed, L, device, period):
    """dec_expert._fit_v1 with the period."""
    t0 = time.perf_counter()
    tr0, tr1 = parts["train"]
    va0, va1 = parts["vala"]
    filled = D._fill_short_gaps(s[:va1])
    observed = np.isfinite(s[:va1])
    tr = _v1_residual_series(filled[tr0:tr1], observed[tr0:tr1], period)
    if tr is None:
        raise RuntimeError(
            "dec_period V1: no contiguous train chunk long enough for STL"
        )
    tr = [c for c in tr if len(c[0]) >= L + h]
    if not tr:
        raise RuntimeError("dec_period V1: no training chunk long enough")
    lo = max(va0 - L, tr0)
    va = _v1_residual_series(filled[lo:va1], observed[lo:va1], period) or []
    va = [c for c in va if len(c[0]) >= L + h]
    if not va:
        raise RuntimeError("dec_period V1: val-A yields no window (3.4)")
    cb = D._BestState()
    m = D._darts_v1(h, seed, L, device, [cb])
    m.fit(
        series=[c[0] for c in tr],
        sample_weight=[c[1] for c in tr],
        val_series=[c[0] for c in va],
        val_sample_weight=[c[1] for c in va],
        verbose=False,
    )
    if D._RESTORE_BEST:
        m.model.load_state_dict(cb.state)
    return m, {
        "best_epoch": cb.epoch,
        "epochs_run": len(cb.curve),
        "val_curve": cb.curve,
        "precompute_seconds": 0.0,
        "train_seconds": time.perf_counter() - t0,
    }


def fit(spec: dict, series, parts: dict, h: int, seed: int) -> dict:
    """dec_expert.fit with spec["period"] (default 24) and spec["lookback"] (default the variant's); train and val-A only."""
    D._check_parts(parts)
    v = spec["variant"]
    period = int(spec.get("period", D.PERIOD))
    L = int(spec.get("lookback", D.LOOKBACK[v]))
    device = spec.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    assert 1 <= h <= D.H_MAX and period >= 2
    s = np.asarray(series, dtype=np.float64)[: parts["vala"][1]]
    key = D.series_key(series, parts)
    t0 = time.perf_counter()
    if v == "V1":
        model, info = _fit_v1(s, parts, h, seed, L, device, period)
    elif v in ("V2", "V3"):
        model, info = _fit_v23(s, parts, h, seed, L, key, device, period)
    else:
        raise ValueError(f"unknown variant {v}")
    info["fit_seconds"] = time.perf_counter() - t0
    info["period"] = period
    return {
        "variant": v,
        "L": L,
        "h": h,
        "seed": seed,
        "key": key,
        "device": device,
        "model": model,
        "info": info,
        "period": period,
    }


def predict(handle: dict, spec: dict, series, t_ends, h: int) -> dict:
    """dec_expert.predict with the period of the handle."""
    assert h == handle["h"], "a handle predicts the horizon it was fitted for"
    t_ends = np.asarray(t_ends, dtype=np.int64)
    L = handle["L"]
    trend, seas, resid = per_origin(
        np.asarray(series, dtype=np.float64), t_ends, L, handle["key"], handle["period"]
    )
    if handle["variant"] == "V1":
        preds = handle["model"].predict(
            n=h, series=D._lookbacks_to_series_list(resid), verbose=False
        )
        if not isinstance(preds, list):
            preds = [preds]
        r = np.stack(
            [np.asarray(p.values(), dtype=np.float32).ravel()[:h] for p in preds]
        )
    else:
        model = handle["model"]
        model.eval()
        with torch.no_grad():
            r = np.concatenate(
                [
                    model(torch.as_tensor(resid[i : i + 1024], device=handle["device"]))
                    .cpu()
                    .numpy()
                    for i in range(0, len(resid), 1024)
                ]
            ).astype(np.float32)
    p = trend[:, :h] + seas[:, :h] + r
    assert p.shape == (len(t_ends), h) and np.isfinite(p).all()
    return {"p": p.astype(np.float64)}


def warm(series, parts, L, period, pred_parts, need, h_max=1, stride=1):
    """Fills the cache of one series, lookback and period for the train and val-A origins and the windows of pred_parts
    (stage_common.warm_job for this module)."""
    import rev1_lib as R

    key = D.series_key(series, parts)
    o = [
        D.origins_in(series, parts["train"], h_max, L),
        D.origins_in(series, parts["vala"], h_max, L),
    ]
    o += [R.window_ends(parts, p, 1, need, stride, series=series) for p in pred_parts]
    o = np.unique(np.concatenate(o))
    o = o[R.history_length(series)[o] >= L]
    per_origin(series, o, L, key, period)
    return int(len(o))
