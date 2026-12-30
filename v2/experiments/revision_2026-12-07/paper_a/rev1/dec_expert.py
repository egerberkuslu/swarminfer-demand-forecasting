"""Decomposition expert of CHA-S v3, variants V1, V2 and V3.

Implements REPAIR_PREREG_REV1.md section 3.6 (first bullet) under the tuning
rules of section 3.4 and the missing-value rules of section 3.2:

* V1  the published decomposition expert (residual LSTM trained by darts on the
      STL residual of the whole train part, prediction from an STL fitted to each
      window) with the two repairs of 3.4: the early-stopping series is val-A
      preceded by the last L train points, and the weights of the epoch with the
      lowest val-A loss are restored. A fit whose val-A yields no window raises.
* V2  a plain PyTorch LSTM of the published size trained on one sample per
      training origin: input the STL residual (period 24, robust off) of the
      L = 168 lookback, target the observed next h values minus the Theta trend
      forecast and the seasonal repeat of the same window. Prediction is trend
      plus seasonal repeat plus head output.
* V3  V2 with L = 512.

Interface (BUILD_SPEC addendum): ``fit(spec, series, parts, h, seed) -> handle``
and ``predict(handle, spec, series, t_ends, h) -> {"p": (n, h)}``.

Per-origin trend and seasonal forecasts are computed for h = 24 and sliced
(3.6); together with the window residual they are cached on disk per series and
lookback under ``out/cache_dec/``. A cached row is used only when the hash of
its context equals the hash of the context recomputed from the series given, so
the cache can never feed a value the current series does not imply.

Run ``python dec_expert.py --probe`` for the timing and val-A probe on the
CESNET development cell (h = 6, seed 42); it writes ``out/dec_probe_cesnet_h6.json``.
"""

from __future__ import annotations

import copy
import fcntl
import hashlib
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pytorch_lightning.callbacks import Callback
from torch import nn

R = Path(__file__).resolve().parent
sys.path.insert(0, str(R))

CACHE_DIR = R / "out" / "cache_dec"
PERIOD = 24  # STL period (published: stl_period 24, robust off)
H_MAX = 24  # per-origin trend and seasonal forecasts are made for h = 24 and sliced
FILL_MAX = 24  # gaps of at most 24 steps are carried forward (3.2)
LOOKBACK = {"V1": 168, "V2": 168, "V3": 512}

# published residual-LSTM configuration (grid.py lines 352-372)
HIDDEN = 64
N_LAYERS = 1
DROPOUT = 0.1
BATCH = 64
LR = 1e-3  # darts default optimizer is torch.optim.Adam
EPOCHS = 30
PATIENCE = 6

# internal test flag: the V1 fidelity test switches the best-epoch restore off
_RESTORE_BEST = True

warnings.filterwarnings("ignore", message=".*dropout option adds dropout.*")


# ---------------------------------------------------------------------------
# context of a window: rev1_lib (core builder); whole-train fill for V1
# ---------------------------------------------------------------------------

from rev1_lib import context, history_length  # noqa: E402


def _fill_short_gaps(x: np.ndarray, max_gap: int = FILL_MAX) -> np.ndarray:
    """Fill of a whole stretch for the V1 train target (3.2, 3.6): carry the last
    observation forward over NaN runs of at most ``max_gap`` steps that follow an
    observed point; longer runs and leading NaNs stay NaN in full (as the
    published interpolation left gaps longer than 24 steps). Window inputs do
    not use this function; they come from rev1_lib.context."""
    x = np.asarray(x, dtype=np.float64).copy()
    nan = ~np.isfinite(x)
    if not nan.any():
        return x
    pad = np.concatenate([[False], nan, [False]]).astype(np.int8)
    d = np.diff(pad)
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    for a, b in zip(starts, ends):
        if a > 0 and b - a <= max_gap:
            x[a:b] = x[a - 1]
    return x


# ---------------------------------------------------------------------------
# copies from Z/src/models (unchanged bodies unless stated)
# ---------------------------------------------------------------------------


# COPY of Z/src/models/cha_hybrid.py::_stl_decompose (line 64), unchanged.
def _stl_decompose(values: np.ndarray, period: int):
    """Apply STL and return (trend, seasonal, residual) arrays."""
    from statsmodels.tsa.seasonal import STL

    if values.size < 2 * period:
        return values.copy(), np.zeros_like(values), np.zeros_like(values)
    try:
        res = STL(values.astype(np.float64), period=period, robust=False).fit()
        return (
            np.asarray(res.trend, dtype=np.float32),
            np.asarray(res.seasonal, dtype=np.float32),
            np.asarray(res.resid, dtype=np.float32),
        )
    except Exception:
        return (
            values.astype(np.float32),
            np.zeros_like(values, dtype=np.float32),
            np.zeros_like(values, dtype=np.float32),
        )


# COPY of Z/src/models/cha_hybrid.py::_trend_forecast_linear (line 79), unchanged.
def _trend_forecast_linear(trend: np.ndarray, h: int, tail: int = 24) -> np.ndarray:
    """Degree-1 polynomial extrapolation on the last `tail` points of the trend."""
    n = trend.size
    tail = min(tail, n)
    x = np.arange(n - tail, n, dtype=np.float64)
    y = trend[-tail:].astype(np.float64)
    if np.allclose(y, y[0]):
        return np.full(h, float(y[-1]), dtype=np.float32)
    slope, intercept = np.polyfit(x, y, 1)
    x_fut = np.arange(n, n + h, dtype=np.float64)
    return (slope * x_fut + intercept).astype(np.float32)


# COPY of Z/src/models/cha_hybrid.py::_seasonal_forecast (line 104), unchanged.
def _seasonal_forecast(seasonal: np.ndarray, h: int, period: int) -> np.ndarray:
    """Seasonal-naive forecast: copy seasonal[t - period + (t mod period)]."""
    L = seasonal.size
    if L < period:
        return np.full(h, 0.0, dtype=np.float32)
    out = np.empty(h, dtype=np.float32)
    for t in range(h):
        out[t] = seasonal[-period + (t % period)]
    return out


# COPY of Z/src/models/cha_hybrid.py::_largest_finite_chunk (line 369), unchanged.
def _largest_finite_chunk(arr: np.ndarray, min_len: int = 1):
    """Return (start, end_exclusive) of the longest run of finite values."""
    finite = np.isfinite(arr)
    if not finite.any():
        return None
    pad = np.concatenate([[False], finite, [False]])
    diff = np.diff(pad.astype(np.int8))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]
    if starts.size == 0:
        return None
    lens = ends - starts
    i = int(np.argmax(lens))
    if int(lens[i]) < min_len:
        return None
    return int(starts[i]), int(ends[i])


# COPY of Z/src/models/cha_hybrid_v2.py::_trend_forecast_theta (line 42), unchanged.
def _trend_forecast_theta(
    trend: np.ndarray, h: int, seasonality: int = 1
) -> np.ndarray:
    """Forecast the STL trend component with the Theta method (statsforecast)."""
    from statsforecast.models import Theta as SFTheta

    try:
        m = SFTheta(season_length=seasonality)
        m.fit(trend.astype(np.float64))
        return np.asarray(m.predict(h=h)["mean"], dtype=np.float32)
    except Exception:
        return _trend_forecast_linear(trend, h)


# MODIFIED COPY of Z/src/models/deep_darts.py::_series_to_contiguous_chunks
# (line 63): same chunking (runs between NaNs, runs shorter than 8 dropped,
# synthetic hourly index) but it also returns the matching sample-weight series
# (1 for a point observed in the raw data, 0 for a carried-forward point), so
# that targets missing in the raw data are masked out of the loss (3.2).
def _chunks_with_weights(arr: np.ndarray, weight: np.ndarray):
    from darts import TimeSeries

    arr = np.asarray(arr, dtype=np.float32)
    assert arr.ndim == 1 and arr.shape == weight.shape
    fin = np.isfinite(arr)
    pad = np.concatenate([[False], fin, [False]]).astype(np.int8)
    d = np.diff(pad)
    out = []
    for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        if b - a < 8:
            continue
        idx = pd.date_range("2000-01-01", periods=b - a, freq="h")
        out.append(
            (
                TimeSeries.from_series(pd.Series(arr[a:b], index=idx)),
                TimeSeries.from_series(
                    pd.Series(weight[a:b].astype(np.float32), index=idx)
                ),
            )
        )
    return out


# COPY of Z/src/models/deep_darts.py::_lookbacks_to_series_list (line 91), unchanged.
def _lookbacks_to_series_list(X: np.ndarray, freq: str = "h"):
    """Convert (N, L) lookbacks into N independent TimeSeries (for batched predict)."""
    from darts import TimeSeries

    out = []
    base = pd.date_range("2000-01-01", periods=X.shape[1], freq=freq)
    for i in range(X.shape[0]):
        s = pd.Series(X[i].astype(np.float32), index=base)
        out.append(TimeSeries.from_series(s))
    return out


# ---------------------------------------------------------------------------
# per-origin STL, Theta trend and seasonal repeat, with the disk cache (3.6)
# ---------------------------------------------------------------------------


def series_key(series: np.ndarray, parts: dict) -> str:
    """Identity of a series for the cache: sha256 of its train part."""
    a, b = parts["train"]
    tr = np.ascontiguousarray(np.asarray(series[a:b], dtype=np.float64))
    return hashlib.sha256(tr.tobytes()).hexdigest()[:20]


def _ctx_hash(ctx32: np.ndarray) -> int:
    d = hashlib.blake2b(np.ascontiguousarray(ctx32).tobytes(), digest_size=8)
    return int.from_bytes(d.digest(), "little", signed=True)


def _one_origin(ctx32: np.ndarray):
    """STL of one window, Theta trend forecast and seasonal repeat for h = 24
    (the published _predict_decomposition, cha_hybrid_v2.py line 216, per row)."""
    tr, se, re = _stl_decompose(ctx32, period=PERIOD)
    return (
        _trend_forecast_theta(tr, H_MAX, seasonality=1),
        _seasonal_forecast(se, H_MAX, PERIOD),
        re,
    )


def _contexts(series: np.ndarray, t_ends: np.ndarray, L: int) -> np.ndarray:
    """(n, L) float32 lookbacks from ``context``; every origin must have L
    gap-free past points."""
    X = np.empty((len(t_ends), L), dtype=np.float32)
    for i, t in enumerate(t_ends):
        c = context(series, int(t), L)
        if len(c) != L:
            raise ValueError(f"origin {t}: only {len(c)} gap-free points, need {L}")
        X[i] = np.asarray(c, dtype=np.float64).astype(np.float32)
    assert np.isfinite(X).all()
    return X


def per_origin(series: np.ndarray, t_ends: np.ndarray, L: int, key: str):
    """Trend forecast (n, 24), seasonal repeat (n, 24) and window residual (n, L)
    for each origin, read from the cache when the cached context hash matches,
    computed otherwise and added to the cache (section 3.6)."""
    t_ends = np.asarray(t_ends, dtype=np.int64)
    X = _contexts(series, t_ends, L)
    hashes = np.array([_ctx_hash(x) for x in X], dtype=np.int64)
    n = len(t_ends)
    trend = np.empty((n, H_MAX), np.float32)
    seas = np.empty((n, H_MAX), np.float32)
    resid = np.empty((n, L), np.float32)

    path = CACHE_DIR / f"{key}_L{L}.npz"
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
        trend[i], seas[i], resid[i] = _one_origin(X[i])
    if todo:
        _cache_add(
            path, t_ends[todo], hashes[todo], trend[todo], seas[todo], resid[todo]
        )
    assert (
        np.isfinite(trend).all()
        and np.isfinite(seas).all()
        and np.isfinite(resid).all()
    )
    return trend, seas, resid


def _cache_add(path: Path, t, chash, trend, seas, resid) -> None:
    """Merge rows into the cache file under an exclusive lock (workers share it).

    Each array of the file is read once. (The first version read a member of the lazy archive inside a loop over
    rows; every row then kept a full copy of its array alive, memory grew with the square of the number of rows
    and a merge into a cache of a few thousand rows exhausted the machine on 8 December 2026.)
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.asarray(t, dtype=np.int64)
    new = [
        t,
        np.asarray(chash, dtype=np.int64),
        np.asarray(trend, dtype=np.float32),
        np.asarray(seas, dtype=np.float32),
        np.asarray(resid, dtype=np.float32),
    ]
    with open(str(path) + ".lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if path.exists():
            with np.load(path) as z:
                old = [z["t"], z["chash"], z["trend"], z["seas"], z["resid"]]
            keep = ~np.isin(
                old[0], t
            )  # a new row replaces an old row of the same origin
            new = [np.concatenate([o[keep], n]) for o, n in zip(old, new)]
        order = np.argsort(new[0], kind="stable")
        assert len(np.unique(new[0])) == len(new[0])
        tmp = str(path) + f".tmp{os.getpid()}.npz"
        np.savez(
            tmp,
            t=new[0][order],
            chash=new[1][order],
            trend=new[2][order],
            seas=new[3][order],
            resid=new[4][order],
        )
        os.replace(tmp, path)


# ---------------------------------------------------------------------------
# V2 and V3: samples, head, training with early stopping and best-epoch restore
# ---------------------------------------------------------------------------


def origins_in(series: np.ndarray, part: tuple, h: int, L: int) -> np.ndarray:
    """Origins t whose h targets t+1..t+h all lie in ``part`` and whose context
    has L gap-free past points (3.2, 3.6); the grid of rev1_lib.window_ends at
    stride 1 with need_context = L, on a series that may end after val-A."""
    a, b = part
    ts = np.arange(max(a - 1, 0), b - h)
    return ts[history_length(np.asarray(series, np.float64))[ts] >= L].astype(np.int64)


def samples(series: np.ndarray, t_ends: np.ndarray, L: int, h: int, key: str):
    """Head inputs and targets for the given origins (3.6, V2/V3).

    X (n, L) float32: STL residual of the L-step lookback window.
    Y (n, h) float64: observed y[t+1..t+h] minus Theta trend and seasonal repeat
    of the same window; NaN where the target is missing in the series.
    """
    trend, seas, resid = per_origin(series, t_ends, L, key)
    base = trend[:, :h].astype(np.float64) + seas[:, :h].astype(np.float64)
    idx = np.asarray(t_ends)[:, None] + np.arange(1, h + 1)[None, :]
    y = np.asarray(series, dtype=np.float64)[idx]
    Y = y - base
    assert resid.shape == (len(t_ends), L) and Y.shape == (len(t_ends), h)
    return resid, Y


class Head(nn.Module):
    """Residual LSTM of the published size. Mirrors darts 0.44 _BlockRNNModule
    for one target and no covariates (an LSTM with hidden 64, one layer,
    dropout 0.1, and a Linear(64, 1) applied to each of the last h LSTM
    outputs), which is the architecture of the published checkpoints
    (rnn.weight_ih_l0 (256, 1), fc.0.weight (1, 64))."""

    def __init__(self, h: int):
        super().__init__()
        self.h = h
        self.rnn = nn.LSTM(1, HIDDEN, N_LAYERS, batch_first=True, dropout=DROPOUT)
        self.fc = nn.Sequential(nn.Linear(HIDDEN, 1))

    def forward(self, x):  # x (B, L)
        out, _ = self.rnn(x.unsqueeze(-1))
        return self.fc(out[:, -self.h :, :]).squeeze(-1)  # (B, h)


def _masked_mse(p, y, m):
    return ((p - y) ** 2 * m).sum() / m.sum().clamp_min(1.0)


def _eval_loss(model, X, Y, M) -> float:
    """Masked MSE over all val-A targets (one number per epoch, 3.4)."""
    model.eval()
    se, cnt = 0.0, 0.0
    with torch.no_grad():
        for i in range(0, len(X), 1024):
            p = model(X[i : i + 1024])
            se += float((((p - Y[i : i + 1024]) ** 2) * M[i : i + 1024]).sum())
            cnt += float(M[i : i + 1024].sum())
    return se / cnt


def train_head(Xtr, Ytr, Xva, Yva, h, seed, device, epochs=EPOCHS, patience=PATIENCE):
    """Adam (lr 1e-3), batch 64, at most 30 epochs, early stopping with
    patience 6 on the val-A loss, best-epoch restore (3.4). Missing targets are
    masked in both losses. Returns (model, info)."""
    if len(Xva) == 0 or not np.isfinite(Yva).any():
        raise RuntimeError("dec_expert: val-A yields no window (3.4)")
    if len(Xtr) == 0:
        raise RuntimeError("dec_expert: no training sample")
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)

    def tens(X, Y):
        M = np.isfinite(Y)
        return (
            torch.as_tensor(X, dtype=torch.float32, device=device),
            torch.as_tensor(np.where(M, Y, 0.0), dtype=torch.float32, device=device),
            torch.as_tensor(M, dtype=torch.float32, device=device),
        )

    Xt, Yt, Mt = tens(Xtr, Ytr)
    Xv, Yv, Mv = tens(Xva, Yva)
    model = Head(h).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    best, best_state, best_ep, wait, curve = float("inf"), None, -1, 0, []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt), generator=gen).to(device)
        for i in range(0, len(Xt), BATCH):
            b = perm[i : i + BATCH]
            loss = _masked_mse(model(Xt[b]), Yt[b], Mt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        v = _eval_loss(model, Xv, Yv, Mv)
        curve.append(v)
        if v < best:  # strict, as pytorch_lightning EarlyStopping with min_delta 0
            best, best_ep, wait = v, ep, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= patience:
                break
    if _RESTORE_BEST:
        model.load_state_dict(best_state)
    model.eval()
    return model, {"best_epoch": best_ep, "epochs_run": len(curve), "val_curve": curve}


def _fit_v23(spec, s, parts, h, seed, L, key, device):
    t0 = time.perf_counter()
    o_tr = origins_in(s, parts["train"], h, L)
    o_va = origins_in(s, parts["vala"], h, L)
    Xtr, Ytr = samples(s, o_tr, L, h, key)
    Xva, Yva = samples(s, o_va, L, h, key)
    t1 = time.perf_counter()
    keep = np.isfinite(Ytr).any(
        axis=1
    )  # a sample with no observed target carries no loss
    model, info = train_head(Xtr[keep], Ytr[keep], Xva, Yva, h, seed, device)
    info.update(
        n_train=int(keep.sum()),
        n_vala=int(len(o_va)),
        precompute_seconds=t1 - t0,
        train_seconds=time.perf_counter() - t1,
    )
    return model, info


# ---------------------------------------------------------------------------
# V1: the published darts residual LSTM with the repairs of 3.4
# ---------------------------------------------------------------------------


class _BestState(Callback):
    """pytorch_lightning callback: keeps a copy of the module weights at the
    epoch with the lowest val_loss (strict improvement, as EarlyStopping with
    min_delta 0; the sanity-check pass is ignored)."""

    def __init__(self):
        self.best, self.state, self.epoch, self.curve = float("inf"), None, -1, []

    def on_validation_end(self, trainer, pl_module):
        if trainer.sanity_checking:
            return
        v = float(trainer.callback_metrics["val_loss"])
        self.curve.append(v)
        if v < self.best:
            self.best, self.epoch = v, trainer.current_epoch
            self.state = {
                k: x.detach().cpu().clone() for k, x in pl_module.state_dict().items()
            }


def _darts_v1(h, seed, L, device, callbacks):
    """darts BlockRNN(LSTM) with the published kwargs (deep_darts.py lines 138-171, 255-266)."""
    from darts.models import BlockRNNModel
    from pytorch_lightning.callbacks.early_stopping import EarlyStopping

    acc = "gpu" if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    return BlockRNNModel(
        input_chunk_length=L,
        output_chunk_length=h,
        batch_size=BATCH,
        n_epochs=EPOCHS,
        optimizer_kwargs={"lr": LR},
        random_state=seed,
        pl_trainer_kwargs={
            "accelerator": acc,
            "devices": 1,
            "enable_progress_bar": False,
            "enable_model_summary": False,
            "logger": False,
            "callbacks": [
                EarlyStopping(monitor="val_loss", patience=PATIENCE, mode="min")
            ]
            + callbacks,
        },
        model="LSTM",
        hidden_dim=HIDDEN,
        n_rnn_layers=N_LAYERS,
        dropout=DROPOUT,
    )


def _v1_residual_series(filled: np.ndarray, observed: np.ndarray):
    """STL residual on the largest finite chunk (min length 2*24+8), NaN elsewhere,
    as the published fit (cha_hybrid_v3.py lines 80-110); weights mark points
    observed in the raw data."""
    chunk = _largest_finite_chunk(filled, min_len=2 * PERIOD + 8)
    if chunk is None:
        return None
    a, b = chunk
    _, _, r = _stl_decompose(filled[a:b].astype(np.float32), period=PERIOD)
    full = np.full(filled.shape, np.nan, dtype=np.float32)
    full[a:b] = r
    return _chunks_with_weights(full, observed.astype(np.float32))


def _fit_v1(spec, s, parts, h, seed, L, device):
    """V1 (3.6) with the two repairs of 3.4. Train target: STL residual of the
    whole train part (largest gap-free chunk after the causal fill of 3.2).
    Early-stopping series: val-A preceded by the last L train points, its STL
    residual computed as the published code did for the validation split."""
    t0 = time.perf_counter()
    tr0, tr1 = parts["train"]
    va0, va1 = parts["vala"]
    filled = _fill_short_gaps(s[:va1])
    observed = np.isfinite(s[:va1])
    tr = _v1_residual_series(filled[tr0:tr1], observed[tr0:tr1])
    if tr is None:
        raise RuntimeError(
            "dec_expert V1: no contiguous train chunk long enough for STL"
        )
    tr = [c for c in tr if len(c[0]) >= L + h]
    if not tr:
        raise RuntimeError("dec_expert V1: no training chunk long enough")
    lo = max(va0 - L, tr0)
    va = _v1_residual_series(filled[lo:va1], observed[lo:va1]) or []
    va = [c for c in va if len(c[0]) >= L + h]
    if not va:
        raise RuntimeError("dec_expert V1: val-A yields no window (3.4)")
    cb = _BestState()
    m = _darts_v1(h, seed, L, device, [cb])
    m.fit(
        series=[c[0] for c in tr],
        sample_weight=[c[1] for c in tr],
        val_series=[c[0] for c in va],
        val_sample_weight=[c[1] for c in va],
        verbose=False,
    )
    if _RESTORE_BEST:
        m.model.load_state_dict(cb.state)
    return m, {
        "best_epoch": cb.epoch,
        "epochs_run": len(cb.curve),
        "val_curve": cb.curve,
        "precompute_seconds": 0.0,
        "train_seconds": time.perf_counter() - t0,
    }


def _v1_from_state_dict(state_dict, h, seed, L, device):
    """Build a V1 darts model and load given residual-LSTM weights (used by the
    fidelity test with a published checkpoint). The darts module is materialised
    by a one-epoch fit on a synthetic series and then overwritten, as
    experiments/fix_2026-10-11/val_expert_forecasts.py did."""
    from darts import TimeSeries

    m = _darts_v1(h, seed, L, device, [])
    x = np.sin(np.arange(L + h + 64) / 4.0).astype(np.float32)
    ts = TimeSeries.from_series(
        pd.Series(x, index=pd.date_range("2000-01-01", periods=x.size, freq="h"))
    )
    m.fit(series=ts, val_series=ts, epochs=1, verbose=False)
    m.model.load_state_dict(state_dict)
    m.model.eval()
    return m


# ---------------------------------------------------------------------------
# interface
# ---------------------------------------------------------------------------


def _check_parts(parts):
    assert (
        parts["train"][1] == parts["vala"][0]
    ), "parts must be half-open and contiguous"


def fit(spec: dict, series: np.ndarray, parts: dict, h: int, seed: int) -> dict:
    """Fit variant ``spec['variant']`` on train and val-A only (3.4, 3.6).

    ``spec['lookback']`` overrides the lookback of the variant (tests only);
    ``spec['device']`` chooses the device (default cuda when available).
    """
    _check_parts(parts)
    v = spec["variant"]
    L = int(spec.get("lookback", LOOKBACK[v]))
    device = spec.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    assert 1 <= h <= H_MAX
    s = np.asarray(series, dtype=np.float64)[: parts["vala"][1]]  # nothing after val-A
    key = series_key(series, parts)
    t0 = time.perf_counter()
    if v == "V1":
        model, info = _fit_v1(spec, s, parts, h, seed, L, device)
    elif v in ("V2", "V3"):
        model, info = _fit_v23(spec, s, parts, h, seed, L, key, device)
    else:
        raise ValueError(f"unknown variant {v}")
    info["fit_seconds"] = time.perf_counter() - t0
    return {
        "variant": v,
        "L": L,
        "h": h,
        "seed": seed,
        "key": key,
        "device": device,
        "model": model,
        "info": info,
    }


def predict(handle: dict, spec: dict, series: np.ndarray, t_ends, h: int) -> dict:
    """Decomposition forecast for the windows ending at ``t_ends``: Theta trend
    plus seasonal repeat plus residual forecast, all from the window itself
    (3.6). Uses series[: t + 1] only for the window ending at t."""
    assert h == handle["h"], "a handle predicts the horizon it was fitted for"
    t_ends = np.asarray(t_ends, dtype=np.int64)
    L = handle["L"]
    trend, seas, resid = per_origin(
        np.asarray(series, dtype=np.float64), t_ends, L, handle["key"]
    )
    if handle["variant"] == "V1":
        preds = handle["model"].predict(
            n=h, series=_lookbacks_to_series_list(resid), verbose=False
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
    p = trend[:, :h] + seas[:, :h] + r  # float32 sum, as the published code
    assert p.shape == (len(t_ends), h) and np.isfinite(p).all()
    return {"p": p.astype(np.float64)}


# ---------------------------------------------------------------------------
# probe: timings and val-A scaled RMSE on the CESNET development cell
# ---------------------------------------------------------------------------


def _probe(out_path: Path) -> None:
    """Timings and val-A scaled RMSE of V1, V2, V3 at h = 6, seed 42, on the
    CESNET development trace (train and val-A of the 60/10/15/15 split only)."""
    import tempfile

    import rev1_lib as lib

    global CACHE_DIR
    h, seed = 6, 42
    raw = lib.load_raw("cesnet")
    parts = lib.make_parts(len(raw))
    series, _ = lib.preprocess(raw, parts)
    series = np.asarray(series, dtype=np.float64)
    series[parts["vala"][1] :] = np.nan  # the probe may read train and val-A only
    t_va = lib.window_ends(parts, "vala", h, 512, 1, series=series)
    rec = {
        "trace": "cesnet",
        "h": h,
        "seed": seed,
        "parts": {k: list(map(int, v)) for k, v in parts.items()},
        "n_vala_windows": int(len(t_va)),
    }
    with tempfile.TemporaryDirectory() as d:
        CACHE_DIR = Path(d)
        key = series_key(series, parts)
        for L in (168, 512):
            t0 = time.perf_counter()
            o = np.concatenate(
                [
                    origins_in(series, parts["train"], h, L),
                    origins_in(series, parts["vala"], h, L),
                ]
            )
            per_origin(series, o, L, key)
            rec[f"precompute_train_vala_L{L}_seconds"] = time.perf_counter() - t0
            rec[f"precompute_train_vala_L{L}_origins"] = int(len(o))
            t0 = time.perf_counter()
            per_origin(series, o, L, key)
            rec[f"cache_read_L{L}_seconds"] = time.perf_counter() - t0
        for v in ("V1", "V2", "V3"):
            hd = fit({"variant": v}, series, parts, h, seed)
            t0 = time.perf_counter()
            p = predict(hd, {"variant": v}, series, t_va, h)["p"]
            idx = t_va[:, None] + np.arange(1, h + 1)[None, :]
            y = series[idx]
            rec[v] = {
                "fit_seconds_warm_cache": hd["info"]["fit_seconds"],
                "train_seconds": hd["info"]["train_seconds"],
                "predict_vala_seconds": time.perf_counter() - t0,
                "best_epoch": hd["info"]["best_epoch"],
                "epochs_run": hd["info"]["epochs_run"],
                "vala_scaled_rmse": float(lib.scaled_rmse(y, p)),
            }
            print(v, rec[v], flush=True)
    rec["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rec, indent=2))
    print(json.dumps(rec, indent=2))


if __name__ == "__main__":
    if "--probe" in sys.argv:
        _probe(R / "out" / "dec_probe_cesnet_h6.json")
