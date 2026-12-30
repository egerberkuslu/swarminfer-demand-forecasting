"""Core library of REV1 (submission/paper_a/contract/REPAIR_PREREG_REV1.md, rev1/BUILD_SPEC.md).

Sections of the registration implemented here:
  data            load_raw, load_ip (sections 2, 4, 5.1, 6)
  parts           make_parts, preprocess, unscale, steps_per_day (3.2)
  windows         history_length, window_ends, context, targets (3.2, 3.3)
  scoring         scaled_rmse, mase, smape, peak_threshold, peak_error, daily_peak_error, pinball, coverage (3.8, 3.9)
  weights, arms   closed_form_weight, grid_weight, rolling_weights, hedge_weights, arms, noise_forecast (3.6, 3.7)
  statistics      cr2_interval, decide, equivalence_margin, cluster_bootstrap, pw_block_length, block_bootstrap, holm (3.9, 5.4, 5.5)
  gates, log      require_stage, require_commit, assert_sealed, progress (7)

Conventions: every series is a 1-D float64 array in scaled units with NaN where the raw data are missing (or where the outlier rule of 3.2
flagged a point); nothing is filled except inside `context`. A window is identified by t, the index of its last observed point (origin);
its h targets are t + 1, ..., t + h. Every mixture weight is the weight on the decomposition forecast: a * dec + (1 - a) * fm.
"""

from __future__ import annotations

import functools
import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps
from scipy.special import expit

HERE = Path(__file__).resolve().parent
Z = HERE.parents[3]
RAW = Z / "data" / "raw"
OUT = HERE / "out"
LOG = OUT / "PROGRESS_REV1.md"
PREREG = Z / "submission" / "paper_a" / "contract" / "REPAIR_PREREG_REV1.md"
COMMITTED = HERE / "PREREG_REV1_COMMITTED"
SEL_GLOB = "sel_rev1_*.json"  # selection files of stage dev-val, in HERE (section 4)
POOL_FILE = HERE / "pool_rev1.json"  # pool file of stage pool (section 5.1)
SEALED_DIRS = (OUT / "c1" / "test",)
IP_CACHE = (
    Z
    / "experiments"
    / "repair_2026-10-12"
    / "fresh_cells"
    / "cache"
    / "cesnet_ipfull_admissible_hourly.parquet"
)

PARTS = ("train", "vala", "valb", "test")
STAGES = ("smoke", "dev-val", "dev-test", "pool", "valb", "test")
DEV_TRACES = ("cesnet", "abilene", "geant", "nab_aws_cpu", "nab_twitter")
AI_TRACES = (
    "burstgpt_s1_1h",
    "burstgpt_s1_5min",
    "burstgpt_s2_1h",
    "burstgpt_s2_5min",
    "burstgpt_s3_1h",
    "burstgpt_s3_5min",
    "azure_conv_5min",
    "azure_code_5min",
    "alibaba_pai_1h",
)
MAX_FILL = 24  # 3.2: gaps of at most 24 steps are filled for model inputs
OUTLIER_FACTOR = 100.0  # 3.2
DENOM_MIN = 1e-12  # 3.6
SEED = 20261207  # 3.7 K3, 5.4
QUANTILES = np.round(np.arange(1, 10) / 10, 1)  # 3.5: 0.1 ... 0.9


class SealError(RuntimeError):
    pass


# ----------------------------------------------------------------------------------------------------------------------------------- data


def _src_loaders():
    if str(Z) not in sys.path:
        sys.path.insert(0, str(Z))
    import src.data_loaders as dl

    return dl


def _load_dev(name: str) -> pd.Series:
    """One development trace through its loader in Z/src/data_loaders, stopped after the aggregation to the hour, before
    `flag_extreme_outliers` and before any interpolation. NAB AWS-CPU is a CPU percentage: it is aggregated as the hourly MEAN
    of the 5-minute values (the published loader sums them, which is meaningless for a percentage). The other four are hourly
    sums with `min_count=1` as in `BaseLoader.aggregate` (an hour without any native value is NaN).
    """
    dl = _src_loaders()
    cls = {
        "cesnet": dl.CesnetLoader,
        "abilene": dl.AbileneLoader,
        "geant": dl.GeantLoader,
        "nab_aws_cpu": dl.NABAWSCpuLoader,
        "nab_twitter": dl.NABTwitterAAPLLoader,
    }[name]
    # processed_path is never written: run() is not called.
    loader = cls(RAW / name, Z / "data" / "processed" / f"{name}.parquet")
    native = loader.parse()
    loader._validate_native(native)
    if name == "nab_aws_cpu":
        agg = native.resample("1h").mean()
    else:
        agg = loader.aggregate(native)
    return agg["value"]


_BURST_FILES = {
    1: RAW / "burstgpt" / "BurstGPT_1.csv",
    2: RAW / "burstgpt" / "BurstGPT_without_fails_2.csv",
    3: RAW / "burstgpt3" / "BurstGPT_without_fails_3.csv",
}
_BURST_ANCHOR = pd.Timestamp(
    "2023-01-02 00:00:00"
)  # as src/data_loaders/burstgpt.py; one clock for all segments
_AZURE_FILES = {
    "conv": RAW / "azure_llm_2024" / "AzureLLMInferenceTrace_conv_1week.csv",
    "code": RAW / "azure_llm_2024" / "AzureLLMInferenceTrace_code_1week.csv",
}


def _day_counts(seconds: np.ndarray, step: int) -> tuple[float, np.ndarray]:
    """Event counts in bins of `step` seconds over the whole days spanned by the events (day 0 = the clock origin)."""
    day = 86400
    lo = np.floor(seconds.min() / day) * day
    hi = (np.floor(seconds.max() / day) + 1) * day
    nb = int(round((hi - lo) / step))
    b = ((seconds - lo) // step).astype(np.int64)
    assert b.min() >= 0 and b.max() < nb
    return lo, np.bincount(b, minlength=nb).astype(np.float64)


def _load_burstgpt(seg: int, freq: str) -> pd.Series:
    """Request count of one BurstGPT segment (section 6). Copied from src/data_loaders/burstgpt.py and changed: one segment per
    series (the published loader concatenates files 1 and 2), every row of the file is one request (file 1 contains failed
    requests, files 2 and 3 do not, as published), and the bins cover the whole days of the segment on the clock of the
    published loader (anchor 2023-01-02, seconds since trace start); an empty bin is 0 (event-count semantics).
    """
    df = pd.read_csv(_BURST_FILES[seg], usecols=["Timestamp"])
    sec = pd.to_numeric(df["Timestamp"], errors="coerce").dropna().to_numpy(np.float64)
    step = int(pd.Timedelta(freq).total_seconds())
    lo, counts = _day_counts(sec, step)
    idx = pd.date_range(
        _BURST_ANCHOR + pd.Timedelta(seconds=lo),
        periods=len(counts),
        freq=freq,
    )
    return pd.Series(counts, index=idx)


def _load_azure(endpoint: str) -> pd.Series:
    """Request count of one Azure LLM 2024 endpoint at 5 minutes (section 6). Copied from
    src/data_loaders/azure_llm_2024_5m.py and changed: one endpoint per series (the published loader sums conv and code), bins
    over the whole UTC days spanned by the requests; an empty bin is 0."""
    df = pd.read_csv(_AZURE_FILES[endpoint], usecols=["TIMESTAMP"])
    ts = pd.to_datetime(df["TIMESTAMP"], format="ISO8601", utc=True).dt.tz_localize(
        None
    )
    origin = ts.min().floor("D")
    sec = (ts - origin).dt.total_seconds().to_numpy(np.float64)
    lo, counts = _day_counts(sec, 300)
    idx = pd.date_range(
        origin + pd.Timedelta(seconds=lo), periods=len(counts), freq="5min"
    )
    return pd.Series(counts, index=idx)


def _load_pai() -> pd.Series:
    """Alibaba PAI job submissions per hour through src/data_loaders/alibaba_pai.py (its own aggregate: empty hour = 0; the
    loader has no outlier rule)."""
    dl = _src_loaders()
    loader = dl.AlibabaPAILoader(
        RAW / "alibaba_pai", Z / "data" / "processed" / "alibaba_pai.parquet"
    )
    native = loader.parse()
    loader._validate_native(native)
    return loader.aggregate(native)["value"]


@functools.lru_cache(maxsize=None)
def _load_raw_cached(name: str) -> pd.Series:
    if name in DEV_TRACES:
        s = _load_dev(name)
    elif name.startswith("burstgpt_s"):
        seg, freq = name[len("burstgpt_s") :].split("_")
        s = _load_burstgpt(int(seg), freq)
    elif name in ("azure_conv_5min", "azure_code_5min"):
        s = _load_azure(name.split("_")[1])
    elif name == "alibaba_pai_1h":
        s = _load_pai()
    else:
        raise KeyError(f"unknown trace {name!r}; known: {DEV_TRACES + AI_TRACES}")
    s = s.astype(np.float64).rename(name)
    s.index.name = "timestamp"
    assert s.index.is_monotonic_increasing and s.index.freq is not None, name
    return s


def load_raw(name: str) -> pd.Series:
    """Raw series of one trace (sections 4 and 6): regular DatetimeIndex, float64, NaN where data are missing, before any outlier
    rule and before any filling. Names: DEV_TRACES (hourly) and AI_TRACES (suffix gives the step). See _load_dev (NAB AWS-CPU is
    the hourly MEAN of a percentage, the others hourly sums), _load_burstgpt, _load_azure, _load_pai. Cached per process.
    """
    return _load_raw_cached(name).copy()


def load_ip(series_id) -> pd.Series:
    """Hourly series of one CESNET-TS24 IP address from the admissible cache of round 10 (section 5.1). Reads only the column of
    this id and the time stamps. CAUTION: the cache is not raw: round10/build_pool10.py stored n_bytes after
    fresh_cells._flag_outliers, i.e. values above 100 x the median of the WHOLE series are already NaN; the raw values are not
    recoverable from the cache. NaN also where the hour is missing in the archive."""
    import pyarrow.parquet as pq

    col = str(int(series_id))
    df = pq.read_table(IP_CACHE, columns=["timestamp", col]).to_pandas()
    if "timestamp" in df.columns:
        df = df.set_index("timestamp")
    s = df[col].astype(np.float64).rename(col)
    n = len(s)
    s = s.asfreq("1h")
    assert len(s) == n, "IP cache index is not a regular hourly grid"
    return s


# ---------------------------------------------------------------------------------------------------------------------------------- parts


def make_parts(n: int, fracs=(0.60, 0.10, 0.15, 0.15)) -> dict[str, tuple[int, int]]:
    """3.2: chronological index ranges [start, end) of train, val-A, val-B and test by row count (cumulative fractions rounded)."""
    assert len(fracs) == 4 and abs(sum(fracs) - 1.0) < 1e-9
    b = [0] + [int(round(n * c)) for c in np.cumsum(fracs)]
    b[-1] = n
    parts = {p: (b[i], b[i + 1]) for i, p in enumerate(PARTS)}
    assert all(lo < hi for lo, hi in parts.values()), parts
    return parts


def preprocess(raw, parts) -> tuple[np.ndarray, dict]:
    """3.2: outlier threshold (100 x median of train; rule off if that median is not positive, as in BaseLoader) and standard
    scaler (mean, population SD) from the train part only, applied to the whole series. A flagged point becomes NaN. The series
    is NOT filled (filling happens per window in `context`)."""
    x = np.array(raw, dtype=np.float64)
    assert x.ndim == 1 and parts["test"][1] == len(x)
    tr = slice(*parts["train"])
    med = float(np.nanmedian(x[tr]))
    thr = OUTLIER_FACTOR * med if np.isfinite(med) and med > 0 else np.inf
    miss = ~np.isfinite(x)
    flag = np.zeros(len(x), bool)
    flag[~miss] = x[~miss] > thr
    x[flag] = np.nan
    mean, sd = float(np.nanmean(x[tr])), float(np.nanstd(x[tr]))
    assert np.isfinite(mean) and sd > 0, "train part constant or empty"
    scaled = (x - mean) / sd
    info = {
        "threshold": thr,
        "train_median": med,
        "mean": mean,
        "sd": sd,
        "n_flagged": {p: int(flag[slice(*parts[p])].sum()) for p in PARTS},
        "n_missing_raw": {p: int(miss[slice(*parts[p])].sum()) for p in PARTS},
    }
    return scaled, info


def unscale(z, info) -> np.ndarray:
    """Back to native units (needed for sMAPE, which is not invariant to the shift of the scaler)."""
    return np.asarray(z, np.float64) * info["sd"] + info["mean"]


def steps_per_day(index: pd.DatetimeIndex) -> int:
    """Seasonal period of one day in steps (sections 3.9 d and 6): 24 hourly, 288 at 5 minutes."""
    step = pd.Timedelta(index.freq) if index.freq is not None else index[1] - index[0]
    k = pd.Timedelta("1D") / step
    assert float(k).is_integer(), step
    return int(k)


# -------------------------------------------------------------------------------------------------------------------------------- windows


def _history_start(x: np.ndarray) -> np.ndarray:
    """start[t]: first index of the history usable at t (3.2, 3.3). The history starts after the latest gap that, as seen at t,
    is longer than MAX_FILL steps (a gap still open at t counts with its length so far), and after the NaN at the head of the
    series. Causal: start[t] depends on x[: t + 1] only."""
    n = len(x)
    idx = np.arange(n)
    isn = ~np.isfinite(x)
    first_of_run = isn & np.r_[True, ~isn[:-1]]
    run_start = np.maximum.accumulate(np.where(first_of_run, idx, 0))
    bad = isn & (idx - run_start >= MAX_FILL)
    fin = np.flatnonzero(~isn)
    bad |= isn & (idx < (fin[0] if len(fin) else n))
    return np.maximum.accumulate(np.where(bad, idx, -1)) + 1


def history_length(series) -> np.ndarray:
    """3.3: number of gap-free past points at each t, i.e. the length of `context(series, t, inf)`."""
    x = np.asarray(series, np.float64)
    return np.arange(len(x)) + 1 - _history_start(x)


def window_ends(parts, part, h, need_context, stride=1, *, series) -> np.ndarray:
    """3.2, 3.3: origins t of the windows whose h targets t+1..t+h all lie inside `part` (straddling windows dropped) and whose
    gap-free history at t (as `context` builds it) has at least `need_context` points. Origins on the grid
    lo - 1, lo - 1 + stride, ... of the part (the grid is laid before the context filter, so it does not depend on gaps).
    `series` is required (it is not in the binding signature of BUILD_SPEC, which cannot check the context otherwise).
    """
    lo, hi = parts[part]
    assert h >= 1 and need_context >= 1 and stride >= 1
    x = np.asarray(series, np.float64)
    assert len(x) == parts["test"][1]
    ts = np.arange(max(lo - 1, 0), hi - h, stride)
    return ts[history_length(x)[ts] >= need_context].astype(np.int64)


def context(series, t, length) -> np.ndarray:
    """3.2, 3.3 and the model interface of BUILD_SPEC: the gap-free history ending at t, at most `length` points. It starts after
    the latest gap longer than MAX_FILL steps, carries the last observation forward over shorter gaps, and never uses a value
    after t. Empty if t lies in a gap that is already longer than MAX_FILL."""
    x = np.asarray(series[: t + 1], np.float64)
    assert 0 <= t < len(series) and len(x) == t + 1 and length >= 1
    hist = x[_history_start(x)[-1] :]
    if len(hist):
        ok = np.isfinite(hist)
        assert ok[0]
        hist = hist[np.maximum.accumulate(np.where(ok, np.arange(len(hist)), 0))]
    out = hist[-length:]
    assert np.isfinite(out).all() and len(out) <= length
    return out


def targets(series, t_ends, h) -> np.ndarray:
    """(n, h) targets series[t+1 .. t+h]; NaN where the point is missing (3.2: such targets are masked from every error and fit)."""
    x = np.asarray(series, np.float64)
    pos = np.asarray(t_ends, np.int64)[:, None] + 1 + np.arange(h)
    assert pos.min() >= 0 and pos.max() < len(x)
    return x[pos]


def target_mask(y) -> np.ndarray:
    """3.2: True where the target was observed."""
    return np.isfinite(np.asarray(y, np.float64))


# -------------------------------------------------------------------------------------------------------------------------------- scoring


def _masked(y, p):
    y, p = np.asarray(y, np.float64), np.asarray(p, np.float64)
    assert y.shape == p.shape, (y.shape, p.shape)
    m = np.isfinite(y)
    assert m.any(), "no observed target"
    assert np.isfinite(p[m]).all(), "forecast is NaN at an observed target"
    return y[m], p[m]


def scaled_rmse(y, p) -> float:
    """3.8, 5.3: RMSE in scaled units over the observed targets."""
    yy, pp = _masked(y, p)
    return float(np.sqrt(np.mean((yy - pp) ** 2)))


def mase(y, p, train, period) -> float:
    """3.9 (d): mean absolute error over the observed targets divided by the in-sample seasonal-naive MAE of the train part
    with `period` = one day in steps (pairs with a missing value are skipped). Invariant to the scaler.
    """
    tr = np.asarray(train, np.float64)
    d = np.abs(tr[period:] - tr[:-period])
    scale = float(np.mean(d[np.isfinite(d)]))
    assert scale > 0
    yy, pp = _masked(y, p)
    return float(np.mean(np.abs(yy - pp)) / scale)


def smape(y, p) -> float:
    """sMAPE in per cent (0..200, Hyndman 2006, as src/evaluation/metrics.py: terms with |y| + |p| = 0 are skipped). Pass
    NATIVE units (`unscale`), not scaled ones."""
    yy, pp = _masked(y, p)
    den = (np.abs(yy) + np.abs(pp)) / 2
    k = den > 0
    return float(100 * np.mean(np.abs(yy - pp)[k] / den[k]))


def peak_threshold(scaled, parts) -> float:
    """3.9 (b): the 90th percentile of the train part (scaled units)."""
    return float(np.nanpercentile(np.asarray(scaled)[slice(*parts["train"])], 90))


def peak_error(y, p, threshold) -> dict:
    """3.9 (b): RMSE over the target points whose observed value exceeds `threshold`, their number, and the share of them with
    forecast below observed."""
    y, p = np.asarray(y, np.float64), np.asarray(p, np.float64)
    assert y.shape == p.shape
    m = np.isfinite(y) & (np.where(np.isfinite(y), y, -np.inf) > threshold)
    if not m.any():
        return {"rmse": float("nan"), "n": 0, "share_under": float("nan")}
    assert np.isfinite(p[m]).all()
    e = p[m] - y[m]
    return {
        "rmse": float(np.sqrt(np.mean(e**2))),
        "n": int(m.sum()),
        "share_under": float(np.mean(e < 0)),
    }


def daily_peak_error(y, p, t_ends, series, index) -> dict:
    """3.9 (b): RMSE over the target cells that fall on each calendar day's peak step of the observed series (argmax of the
    observed values of that day), pooled over all lead times of the windows given."""
    y, p = np.asarray(y, np.float64), np.asarray(p, np.float64)
    x = np.asarray(series, np.float64)
    assert y.shape == p.shape and len(x) == len(index)
    day = pd.DatetimeIndex(index).normalize().asi8
    v = np.where(np.isfinite(x), x, -np.inf)
    df = pd.DataFrame({"day": day, "v": v, "pos": np.arange(len(x))})
    df = df[np.isfinite(x)]
    peaks = df.loc[df.groupby("day")["v"].idxmax(), "pos"].to_numpy()
    pos = np.asarray(t_ends, np.int64)[:, None] + 1 + np.arange(y.shape[1])
    m = np.isin(pos, peaks) & np.isfinite(y)
    if not m.any():
        return {"rmse": float("nan"), "n": 0}
    assert np.isfinite(p[m]).all()
    return {
        "rmse": float(np.sqrt(np.mean((p[m] - y[m]) ** 2))),
        "n": int(m.sum()),
    }


def pinball(y, q) -> np.ndarray:
    """Section 4: mean pinball loss per quantile level (QUANTILES) over the observed targets; y (n, h), q (n, 9, h)."""
    y, q = np.asarray(y, np.float64), np.asarray(q, np.float64)
    assert q.shape == (y.shape[0], len(QUANTILES), y.shape[1])
    m = np.isfinite(y)
    assert m.any()
    d = y[:, None, :] - q
    tau = QUANTILES[None, :, None]
    loss = np.maximum(tau * d, (tau - 1) * d)
    mm = np.broadcast_to(m[:, None, :], loss.shape)
    assert np.isfinite(q[mm]).all()
    return np.array([loss[:, k][m].mean() for k in range(len(QUANTILES))])


def coverage(y, q) -> np.ndarray:
    """Section 4: share of observed targets at or below each quantile forecast; y (n, h), q (n, 9, h)."""
    y, q = np.asarray(y, np.float64), np.asarray(q, np.float64)
    assert q.shape == (y.shape[0], len(QUANTILES), y.shape[1])
    m = np.isfinite(y)
    assert m.any()
    return np.array([np.mean(y[m] <= q[:, k][m]) for k in range(len(QUANTILES))])


# ----------------------------------------------------------------------------------------------------------------------- weights and arms


def _errors(y, p_dec, p_fm):
    y, d, f = (np.asarray(a, np.float64) for a in (y, p_dec, p_fm))
    assert y.shape == d.shape == f.shape, (y.shape, d.shape, f.shape)
    m = np.isfinite(y)
    assert np.isfinite(d[m]).all() and np.isfinite(f[m]).all()
    return (f - y)[m], (d - f)[m]


def closed_form_weight(y, p_dec, p_fm) -> dict:
    """3.6 (Algorithm 1): the weight a minimising the MSE of a * dec + (1 - a) * fm over all observed target cells given;
    alpha_star = -<e_fm, dec - fm> / d with d = <dec - fm, dec - fm>; alpha = alpha_star clipped to [0, 1]; if d <= 1e-12
    (or no cell is observed) alpha = 0 and alpha_star = NaN. m0, mh, m1: the MSE at a = 0, 1/2, 1.
    """
    ef, diff = _errors(y, p_dec, p_fm)
    d = float(np.dot(diff, diff))
    if d <= DENOM_MIN:
        a_star, a = float("nan"), 0.0
    else:
        a_star = float(-np.dot(ef, diff) / d)
        a = float(np.clip(a_star, 0.0, 1.0))
    ms = [
        float(np.mean((ef + c * diff) ** 2)) if len(ef) else float("nan")
        for c in (0.0, 0.5, 1.0)
    ]
    return {
        "alpha_star": a_star,
        "alpha": a,
        "d": d,
        "m0": ms[0],
        "mh": ms[1],
        "m1": ms[2],
    }


def grid_weight(y, p_dec, p_fm, step=0.05) -> dict:
    """3.6 check: the weight on the grid 0, step, ..., 1 with the lowest MSE of a * dec + (1 - a) * fm (first lowest wins, as
    src/models/cha_hybrid_v3.py); also returns the grid and its MSE curve."""
    k = int(round(1 / step))
    assert abs(k * step - 1) < 1e-9
    ef, diff = _errors(y, p_dec, p_fm)
    grid = np.linspace(0.0, 1.0, k + 1)
    mse = np.array([np.mean((ef + a * diff) ** 2) for a in grid])
    return {"alpha": float(grid[int(np.argmin(mse))]), "grid": grid, "mse": mse}


def _check_rows(*arrs):
    y = np.asarray(arrs[0])
    assert y.ndim == 2
    for a in arrs[1:]:
        assert np.asarray(a).shape == y.shape


def rolling_weights(
    y_fit, dec_fit, fm_fit, y_eval, dec_eval, fm_eval, t_fit, t_eval, W=60
) -> np.ndarray:
    """3.7: at each evaluation origin t, the clipped closed-form weight over the last W labelled windows, a window with origin s
    being labelled from time s + h on (s + h <= t). The fit rows (val-B) come first, so the first evaluation windows use the
    last W val-B windows whose targets precede the first evaluation origin. Uses only rows labelled by t.
    """
    _check_rows(y_fit, dec_fit, fm_fit)
    _check_rows(y_eval, dec_eval, fm_eval)
    h = np.asarray(y_fit).shape[1]
    Y = np.vstack([y_fit, y_eval])
    D = np.vstack([dec_fit, dec_eval])
    F = np.vstack([fm_fit, fm_eval])
    T = np.r_[np.asarray(t_fit, np.int64), np.asarray(t_eval, np.int64)]
    assert len(T) == len(Y) and np.all(np.diff(T) > 0), "origins must increase"
    n_lab = np.searchsorted(T + h, np.asarray(t_eval, np.int64), side="right")
    w = np.empty(len(t_eval))
    for i, k in enumerate(n_lab):
        sl = slice(max(0, k - W), k)
        w[i] = closed_form_weight(Y[sl], D[sl], F[sl])["alpha"] if k else 0.0
    return w


def hedge_weights(y_eval, dec_eval, fm_eval, t_eval) -> np.ndarray:
    """3.7: exponentially weighted average (Hedge) of the two forecasts over the T evaluation windows with learning rate
    eta = sqrt(8 ln 2 / T). The loss of a window is its MSE over the observed cells (0 if none); a window with origin s enters
    the cumulative loss at time s + h. Starts from equal weights at the first evaluation window. Returns the weight on dec.
    """
    _check_rows(y_eval, dec_eval, fm_eval)
    y, d, f = (np.asarray(a, np.float64) for a in (y_eval, dec_eval, fm_eval))
    t = np.asarray(t_eval, np.int64)
    assert len(t) == len(y) and np.all(np.diff(t) > 0)
    h = y.shape[1]
    m = np.isfinite(y)
    assert np.isfinite(d[m]).all() and np.isfinite(f[m]).all()
    cnt = np.maximum(m.sum(1), 1)
    l_dec = np.where(m, (d - np.where(m, y, 0)) ** 2, 0).sum(1) / cnt
    l_fm = np.where(m, (f - np.where(m, y, 0)) ** 2, 0).sum(1) / cnt
    eta = np.sqrt(8 * np.log(2) / len(t))
    n_lab = np.searchsorted(t + h, t, side="right")
    cum = np.r_[0.0, np.cumsum(l_dec - l_fm)]
    return expit(-eta * cum[n_lab])


def arms(
    y_fit, dec_fit, fm_fit, y_eval, dec_eval, fm_eval, *, t_fit, t_eval
) -> dict[str, np.ndarray]:
    """3.7: forecasts on the evaluation rows of every arm that is a function of the two forecasts, plus their weights (keys
    'w_*'). Fixed weights are fitted on the fit rows only: CHA-S (clipped closed form), selection (0 or 1 by the lower fit
    RMSE, ties to the expert), least squares with intercept and free weights. The rolling weight and Hedge are online and use
    evaluation rows only after they are labelled (see rolling_weights, hedge_weights). Controls K1, K2 and K3 are this
    function's 'chas' arm with dec replaced by seasonal-naive, Theta or noise_forecast. t_fit, t_eval: window origins.
    """
    _check_rows(y_fit, dec_fit, fm_fit)
    _check_rows(y_eval, dec_eval, fm_eval)
    d, f = np.asarray(dec_eval, np.float64), np.asarray(fm_eval, np.float64)
    a = closed_form_weight(y_fit, dec_fit, fm_fit)["alpha"]
    ef, diff = _errors(y_fit, dec_fit, fm_fit)
    sel = 1.0 if np.mean((ef + diff) ** 2) < np.mean(ef**2) else 0.0
    m = np.isfinite(np.asarray(y_fit, np.float64))
    X = np.column_stack(
        [np.ones(m.sum()), np.asarray(dec_fit)[m], np.asarray(fm_fit)[m]]
    )
    beta = np.linalg.lstsq(X, np.asarray(y_fit, np.float64)[m], rcond=None)[0]
    w_roll = rolling_weights(
        y_fit, dec_fit, fm_fit, y_eval, dec_eval, fm_eval, t_fit, t_eval
    )
    w_hedge = hedge_weights(y_eval, dec_eval, fm_eval, t_eval)
    out = {
        "expert": f.copy(),
        "dec": d.copy(),
        "chas": a * d + (1 - a) * f,
        "average": 0.5 * (d + f),
        "selection": sel * d + (1 - sel) * f,
        "lsq": beta[0] + beta[1] * d + beta[2] * f,
        "rolling": w_roll[:, None] * d + (1 - w_roll[:, None]) * f,
        "hedge": w_hedge[:, None] * d + (1 - w_hedge[:, None]) * f,
        "w_chas": np.array(a),
        "w_selection": np.array(sel),
        "w_lsq": beta,
        "w_rolling": w_roll,
        "w_hedge": w_hedge,
    }
    return out


def noise_forecast(series_id, t_ends, h, mean, sd, n) -> np.ndarray:
    """3.7 control K3: Gaussian noise with the train mean and SD (pass them in the units of the other forecasts), independent
    per window. One generator per series with seed 20261207 + series id draws an (n, 24) array once; window t takes row t,
    first h columns, so the draw does not depend on which windows or parts are requested.
    """
    assert 1 <= h <= 24
    t = np.asarray(t_ends, np.int64)
    assert t.min() >= 0 and t.max() < n
    z = np.random.default_rng(SEED + int(series_id)).standard_normal((n, 24))
    return mean + sd * z[t, :h]


# ----------------------------------------------------------------------------------------------------------------------------- statistics


def cr2_interval(values, clusters, level) -> dict:
    """5.4: mean of the values with the CR2 cluster-robust variance V = sum_g S_g^2 / (1 - n_g / N) / N^2 (S_g the sum of the
    centred values of cluster g) and Student t with N^2 / sum_g n_g^2 degrees of freedom; two-sided interval at `level` and
    two-sided p-value of mean = 0."""
    g = np.asarray(values, np.float64)
    assert g.ndim == 1 and np.isfinite(g).all() and len(g) == len(clusters)
    _, inv = np.unique(np.asarray(clusters), return_inverse=True)
    n_g = np.bincount(inv)
    N = len(g)
    assert len(n_g) >= 2, "CR2 needs at least two clusters"
    mean = float(g.mean())
    S = np.bincount(inv, weights=g - mean)
    V = float(np.sum(S**2 / (1 - n_g / N)) / N**2)
    df = float(N**2 / np.sum(n_g.astype(np.float64) ** 2))
    se = float(np.sqrt(V))
    q = float(sps.t.ppf(1 - (1 - level) / 2, df))
    if se > 0:
        p = float(2 * sps.t.sf(abs(mean) / se, df))
    else:
        p = 1.0 if mean == 0 else 0.0
    return {
        "mean": mean,
        "se": se,
        "df": df,
        "lo": mean - q * se,
        "hi": mean + q * se,
        "p": p,
        "n": N,
        "clusters": int(len(n_g)),
        "level": level,
    }


def decide(L, U, delta) -> str:
    """5.5: the outcome for the interval [L, U] of the mean gain, conditions checked in the registered order."""
    assert L <= U
    if U < 0:
        return "WORSE"
    if L > 0 and U >= delta:
        return "RELEVANT BENEFIT"
    if L > 0 and U < delta:
        return "SMALL BENEFIT"
    if L > -delta and U < delta and L <= 0:
        return "EQUIVALENT"
    return "UNDETERMINED"


def equivalence_margin(L, U) -> float:
    """5.5, section 4: the smallest delta with L > -delta and U < delta (the infimum, max(-L, U))."""
    return float(max(-L, U))


def cluster_bootstrap(
    values, clusters, n=10000, seed=SEED, level=0.975
) -> tuple[float, float]:
    """5.4 sensitivity: institution-cluster percentile bootstrap of the mean over series (clusters drawn with replacement, the
    mean taken over all series of the drawn clusters)."""
    g = np.asarray(values, np.float64)
    assert g.ndim == 1 and np.isfinite(g).all() and len(g) == len(clusters)
    _, inv = np.unique(np.asarray(clusters), return_inverse=True)
    sums, cnt = np.bincount(inv, weights=g), np.bincount(inv)
    draw = np.random.default_rng(seed).integers(0, len(cnt), size=(n, len(cnt)))
    means = sums[draw].sum(1) / cnt[draw].sum(1)
    a = (1 - level) / 2
    lo, hi = np.quantile(means, [a, 1 - a])
    return float(lo), float(hi)


def pw_block_length(d) -> int:
    """3.9 (f): Politis-White automatic block length on the loss differential d, through arch.bootstrap.optimal_block_length
    (column 'circular', which applies to the moving-block bootstrap of block_bootstrap), rounded up. Raises if arch is not
    importable: per the build instructions nothing is installed and no substitute is implemented.
    """
    try:
        from arch.bootstrap import optimal_block_length
    except ImportError as e:
        raise RuntimeError(
            "arch is not importable in this environment: the Politis-White block length of 3.9 (f) is not available "
            "(not installed, no substitute implemented)"
        ) from e
    d = np.asarray(d, np.float64)
    assert d.ndim == 1 and np.isfinite(d).all()
    b = float(optimal_block_length(d)["circular"].iloc[0])
    return max(1, int(np.ceil(b)))


def _mbb_indices(n, block, B, rng):
    """Copied from experiments/fix_2026-10-11/dm_tost_identity.py::mbb_indices (moving-block bootstrap indices)."""
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, max(n - block + 1, 1), size=(B, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(B, -1)[:, :n]
    return np.minimum(idx, n - 1)


def block_bootstrap(
    rows, stat, block, n=10000, seed=SEED, level=0.95
) -> tuple[float, float]:
    """3.9 (f), section 4, section 6: moving-block bootstrap percentile interval of stat(rows) over time-ordered rows (first axis).
    `block` is an int: pw_block_length(d) for the primary choice, h, 2h or 24 for the sensitivities.
    """
    rows = np.asarray(rows)
    assert len(rows) >= 2 and int(block) >= 1
    idx = _mbb_indices(len(rows), int(block), n, np.random.default_rng(seed))
    vals = np.array([stat(rows[i]) for i in idx], np.float64)
    a = (1 - level) / 2
    lo, hi = np.quantile(vals, [a, 1 - a])
    return float(lo), float(hi)


def holm(pvalues) -> np.ndarray:
    """3.9 (e), 5.7: Holm-adjusted p-values (copied from experiments/fix_2026-10-11/_common.py::holm)."""
    p = np.asarray(pvalues, dtype=float)
    o = np.argsort(p)
    adj = np.empty(p.size)
    run = 0.0
    for i, idx in enumerate(o):
        run = max(run, (p.size - i) * p[idx])
        adj[idx] = min(1.0, run)
    return adj


# -------------------------------------------------------------------------------------------------------------------------- gates and log


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def _mem_available_gb() -> float:
    kb = int(
        [ln for ln in open("/proc/meminfo") if ln.startswith("MemAvailable")][
            0
        ].split()[1]
    )
    return kb / 1048576


def progress(msg: str, path=None) -> str:
    """Section 7: one time-stamped line (with MemAvailable) appended to out/PROGRESS_REV1.md and printed."""
    p = Path(path or LOG)
    p.parent.mkdir(parents=True, exist_ok=True)
    line = f"- {time.strftime('%F %T')} [{os.environ.get('REV1_STAGE', '-')}] {msg} | MemAvailable {_mem_available_gb():.0f} GB"
    with open(p, "a") as f:
        f.write(line + "\n")
    print(line, flush=True)
    return line


def assert_sealed(dirs=SEALED_DIRS):
    """Section 7.5: stage valb refuses to run if any file exists under out/c1/test/."""
    bad = [
        str(f)
        for d in dirs
        if Path(d).exists()
        for f in Path(d).rglob("*")
        if f.is_file()
    ]
    if bad:
        raise SealError(f"test output exists: {bad[:5]}")


def _git(repo, *args) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True
    )


def commit_check(repo, files, remote_ref="origin/main", fetch=True) -> dict:
    """Section 7: every file exists, is tracked, is unchanged against HEAD (index and working tree), and, after `git fetch`, the
    last commit that touched it is an ancestor of `remote_ref`. Returns {file: commit}; raises SealError otherwise.
    """
    if fetch:
        r = _git(repo, "fetch", remote_ref.split("/")[0])
        if r.returncode:
            raise SealError(f"git fetch failed: {r.stderr.strip()}")
    out = {}
    for f in map(Path, files):
        if not f.exists():
            raise SealError(f"missing: {f}")
        if _git(repo, "ls-files", "--error-unmatch", str(f)).returncode:
            raise SealError(f"not tracked: {f}")
        if _git(repo, "diff", "--quiet", "HEAD", "--", str(f)).returncode:
            raise SealError(f"changed against HEAD: {f}")
        c = _git(repo, "log", "-1", "--format=%H", "--", str(f)).stdout.strip()
        if not c or _git(repo, "merge-base", "--is-ancestor", c, remote_ref).returncode:
            raise SealError(f"commit {c[:9]} of {f} is not in {remote_ref}")
        out[str(f)] = c
    return out


def gated_files(stage) -> list[Path]:
    """Files bound by the commit gate (section 7): the registration and the selection files, plus the pool file at stage test."""
    sel = sorted(HERE.glob(SEL_GLOB))
    if not sel:
        raise SealError(f"no selection file {SEL_GLOB} in {HERE}")
    files = [PREREG, *sel]
    if stage == "test":
        files.append(POOL_FILE)
    return files


def require_commit() -> dict:
    """Section 7: gate of every test-reading stage (REV1_STAGE dev-test or test). Checks the sha256 of the registration against
    PREREG_REV1_COMMITTED, then commit_check on gated_files(stage) against origin/main after a fetch; logs the result.
    """
    stage = os.environ.get("REV1_STAGE")
    if stage not in ("dev-test", "test"):
        raise SealError(
            f"require_commit needs REV1_STAGE dev-test or test, not {stage!r}"
        )
    rec = COMMITTED.read_text().split()
    if sha256_file(PREREG) not in rec:
        raise SealError("registration differs from the sha256 in PREREG_REV1_COMMITTED")
    res = commit_check(Z, gated_files(stage))
    progress(
        "commit check passed: "
        + ", ".join(f"{Path(f).name}@{c[:9]}" for f, c in res.items())
    )
    return res


def require_stage(name: str) -> None:
    """Section 7: refuse unless REV1_STAGE equals `name`. Stage valb also runs assert_sealed; dev-test and test also run
    require_commit. The entry is logged."""
    if name not in STAGES:
        raise ValueError(f"unknown stage {name!r}; stages: {STAGES}")
    cur = os.environ.get("REV1_STAGE")
    if cur != name:
        raise SealError(f"REV1_STAGE={cur!r}, this program needs {name!r}")
    if name == "valb":
        assert_sealed()
    if name in ("dev-test", "test"):
        require_commit()
    progress(f"stage {name} entered by {Path(sys.argv[0]).name}")
