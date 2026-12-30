"""Statistical baselines and XGBoost of REV1 (registration REPAIR_PREREG_REV1.md, 3.3, 3.4).

Naive, seasonal-naive (one day), ARIMA, fractional ARIMA, Holt-Winters, Theta and XGBoost.
Interface of BUILD_SPEC.md (addendum):

    fit(spec, series, parts, h, seed) -> handle   (None for the models without a fit)
    predict(handle, spec, series, t_ends, h) -> {"p": (n, h)}

Every forecast of a window ending at t uses context(series, t, L) only, L = spec["length"]
in {168, 512}. 3.3: a model family with a shorter native lookback (168 here) chooses 168 or
512 on val-A, see select(); naive and seasonal-naive read at most the last 24 points, so
their context is fixed at 168 and they have no choice. XGBoost chooses max_depth {3, 5} and
the length jointly on val-A (3.4).

Copies, with their changes, all from Z/src (unchanged there):
  * src/models/naive.py (NaiveForecaster, SeasonalNaiveForecaster._predict_arrays)
  * src/models/statistical.py (ArimaForecaster._pick_order and the per-window ARIMA fit,
    HoltWintersForecaster, ThetaForecaster); changed: a failed or non-finite window raises
    instead of falling back to the last value (the published runner failed such runs).
  * src/models/farima.py (hurst_rs, frac_diff, frac_int, FARIMAForecaster); changed as above,
    and a missing pmdarima raises instead of silently using ARMA(1, 1).
  * src/models/xgboost_model.py with the published hyper-parameters of xgboost_lvl
    (experiments/audit_2026-10-18/paper_a/run_audit_a.py XGB_HP: 300 trees, learning rate
    0.05, level normalisation); changed: n_jobs 2 per worker (parallel.py gives two threads).
pmdarima, which ARIMA and FARIMA use to pick their order once on training lookbacks, is not
installed in .tsfm-venv; spec["order"] (ARIMA) or spec["arma_order"] (FARIMA) skips it.
Windows, contexts, targets and errors come from rev1_lib; segments() and train_windows()
build training inputs from rev1_lib.history_length so that a train input equals
rev1_lib.context at the same origin. deep_base.py imports these helpers from here.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")

MODELS = [
    "naive",
    "seasonal_naive",
    "arima",
    "farima",
    "holt_winters",
    "theta",
    "xgboost",
]
STOCHASTIC = {"xgboost"}  # grid.MODEL_CONFIGS: only XGBoost runs the five seeds
LENGTHS = (168, 512)  # 3.3
DEPTHS = (3, 5)  # 3.4
SEASON = 24  # one day
NEED_CONTEXT = 512  # 3.3
# published hyper-parameters: grid.MODEL_CONFIGS and XGB_HP of run_audit_a.py
ARIMA_HP = {"max_order_search": 2, "n_train_samples_for_order": 3}
FARIMA_HP = {"p": 1, "q": 1, "max_order_search": 2, "trunc_K": 100}
XGB_HP = {
    "n_estimators": 300,
    "learning_rate": 0.05,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
    "reg_lambda": 1.0,
}
XGB_THREADS = 2


# ------------------------------------------------------------ shared helpers
import rev1_lib as R  # noqa: E402
from rev1_lib import context, scaled_rmse, targets  # noqa: E402,F401


def contexts(series, t_ends, length: int) -> np.ndarray:
    """(n, length) inputs from rev1_lib.context; fewer than `length` points raises."""
    out = np.empty((len(t_ends), length), dtype=np.float64)
    for k, t in enumerate(t_ends):
        c = context(series, int(t), int(length))
        if c.size != length:
            raise ValueError(
                f"window ending at {t}: {c.size} < {length} gap-free points"
            )
        out[k] = c
    return out


def window_ends(series, parts: dict, part: str, h: int, need: int = NEED_CONTEXT):
    """rev1_lib.window_ends at stride 1 (3.3: `need` gap-free past points)."""
    return R.window_ends(parts, part, h, need, series=series)


def segments(series, start: int, end: int, min_len: int) -> list:
    """Index ranges of the gap-free pieces of [start, end) of at least min_len points, cut
    where rev1_lib.history_length restarts, with the values causally filled as
    rev1_lib.context fills them (seen from series[:end]); list of (index array, values).
    """
    x = np.asarray(series[:end], dtype=np.float64)
    hl = R.history_length(x)
    i = np.arange(x.size)
    filled = x[np.maximum.accumulate(np.where(np.isfinite(x), i, 0))]
    out, s0 = [], None
    for t in range(max(start, 0), end + 1):
        cont = t < end and hl[t] > 0 and s0 is not None and hl[t] == hl[t - 1] + 1
        if not cont:
            if s0 is not None:
                e = t
                while e > s0 and not np.isfinite(x[e - 1]):
                    e -= 1  # a piece ends on an observation: no filled tail as target
                if e - s0 >= min_len:
                    out.append((np.arange(s0, e), filled[s0:e]))
            s0 = t if t < end and hl[t] > 0 else None
    return out


def train_windows(series, parts: dict, L: int, h: int):
    """(X, Y) of every train window at stride 1: X the L gap-free inputs (equal to
    rev1_lib.context at that origin), Y the raw targets (NaN where missing)."""
    a, b = parts["train"]
    raw = np.asarray(series, dtype=np.float64)
    X, Y = [], []
    for idx, val in segments(series, a, b, L + h):
        w = np.lib.stride_tricks.sliding_window_view(np.arange(idx.size), L + h)
        X.append(val[w[:, :L]])
        Y.append(raw[idx[w[:, L:]]])
    if not X:
        raise RuntimeError(f"train yields no window of {L}+{h} points")
    return np.concatenate(X), np.concatenate(Y)


def load_dev(trace: str):
    """(series, parts) of a development trace: rev1_lib.load_raw, make_parts, preprocess."""
    raw = R.load_raw(trace).to_numpy(dtype=np.float64)
    parts = R.make_parts(len(raw))
    scaled, _ = R.preprocess(raw, parts)
    return np.asarray(scaled, dtype=np.float64), parts


# ------------------------------------------------------------ per-window forecasts
def _naive(x, h):
    return np.repeat(x[-1], h)


def _seasonal_naive(x, h):
    """naive.py: step k copies the value SEASON - (k mod SEASON) steps back."""
    if x.size < SEASON:
        raise ValueError("context shorter than one day")
    return np.array([x[-SEASON + (k % SEASON)] for k in range(h)])


def _arima(x, h, order):
    from statsmodels.tsa.arima.model import ARIMA

    res = ARIMA(
        x, order=tuple(order), enforce_stationarity=False, enforce_invertibility=False
    )
    return np.asarray(
        res.fit(method_kwargs={"warn_convergence": False}).forecast(steps=h)
    )


def _holt_winters(x, h):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    m = ExponentialSmoothing(
        x,
        trend="add",
        seasonal="add",
        seasonal_periods=SEASON,
        initialization_method="estimated",
    )
    return np.asarray(m.fit(optimized=True).forecast(h))


def _theta(x, h):
    from statsforecast.models import Theta

    m = Theta(season_length=SEASON)
    m.fit(x)
    return np.asarray(m.predict(h=h)["mean"])


def hurst_rs(x, min_window=16, max_window=None) -> float:
    """Copy of farima.hurst_rs (R/S analysis)."""
    x = np.asarray(x, dtype=np.float64).ravel()
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 64:
        return 0.5
    max_window = max_window or n // 2
    ws = np.unique(
        np.logspace(math.log10(min_window), math.log10(max_window), 20).astype(int)
    )
    rs_vals = []
    for w in ws:
        if w < 4 or w >= n:
            continue
        rs = []
        for c in x[: (n // w) * w].reshape(n // w, w):
            z = np.cumsum(c - c.mean())
            S = c.std(ddof=0)
            if S > 0:
                rs.append((z.max() - z.min()) / S)
        if rs:
            rs_vals.append((w, float(np.mean(rs))))
    if len(rs_vals) < 3:
        return 0.5
    wa = np.array([w for w, _ in rs_vals], dtype=float)
    ra = np.array([r for _, r in rs_vals], dtype=float)
    slope, _ = np.polyfit(np.log(wa), np.log(np.maximum(ra, 1e-12)), 1)
    return float(np.clip(slope, 0.05, 0.95))


def frac_diff(x, d: float, K: int) -> np.ndarray:
    """Copy of farima.frac_diff: truncated (1 - L)^d."""
    x = np.asarray(x, dtype=np.float64).ravel()
    K = min(K, len(x) - 1)
    if K <= 0:
        return x.copy()
    w = np.zeros(K + 1)
    w[0] = 1.0
    for k in range(1, K + 1):
        w[k] = w[k - 1] * (-(d - k + 1) / k)
    out = np.zeros_like(x)
    for t in range(len(x)):
        km = min(K, t)
        out[t] = float(np.dot(w[: km + 1], x[t - km : t + 1][::-1]))
    return out


def _farima(x, h, d, order, K):
    from statsmodels.tsa.arima.model import ARIMA

    K = min(K, x.size - 1)
    xd = frac_diff(x, d, K)
    p, q = order
    m = ARIMA(
        xd, order=(p, 0, q), enforce_stationarity=False, enforce_invertibility=False
    )
    fc = np.asarray(m.fit(method_kwargs={"warn_convergence": False}).forecast(steps=h))
    full = np.concatenate([xd, fc])
    return frac_diff(full, -d, min(FARIMA_HP["trunc_K"], len(full) - 1))[-h:]


# ------------------------------------------------------------ fits on train
def _sample(X, k):
    return X[np.linspace(0, X.shape[0] - 1, num=min(k, X.shape[0])).astype(int)]


def _pick_arima_order(X) -> tuple:
    """Copy of ArimaForecaster._pick_order: majority vote of auto_arima on three evenly
    spaced training lookbacks."""
    import pmdarima as pm  # not installed in .tsfm-venv: raises ImportError

    votes = {}
    m = ARIMA_HP["max_order_search"]
    for x in _sample(X, ARIMA_HP["n_train_samples_for_order"]):
        try:
            o = pm.auto_arima(
                x,
                seasonal=False,
                max_p=m,
                max_q=m,
                max_d=2,
                suppress_warnings=True,
                error_action="ignore",
                stepwise=True,
            ).order
            votes[o] = votes.get(o, 0) + 1
        except Exception:  # noqa: BLE001  (published: a failed sample casts no vote)
            pass
    return max(votes.items(), key=lambda kv: kv[1])[0] if votes else (1, 1, 1)


def _fit_farima(X, spec) -> dict:
    """Copy of FARIMAForecaster._fit_arrays: d from the Hurst exponent of four evenly spaced
    training lookbacks, ARMA order by auto_arima on their fractional difference."""
    cat = np.concatenate(list(_sample(X, 4)))
    d = float(np.clip(hurst_rs(cat) - 0.5, -0.49, 0.49))
    if "arma_order" in spec:
        return {"d": d, "order": tuple(spec["arma_order"])}
    import pmdarima as pm  # not installed in .tsfm-venv: raises ImportError

    m = FARIMA_HP["max_order_search"]
    try:
        xd = frac_diff(cat, d, FARIMA_HP["trunc_K"])
        p, _, q = pm.auto_arima(
            xd,
            seasonal=False,
            max_p=m,
            max_q=m,
            d=0,
            max_d=0,
            suppress_warnings=True,
            error_action="ignore",
            stepwise=True,
        ).order
        order = (int(p), int(q))
    except Exception:  # noqa: BLE001  (published fallback after a failed search)
        order = (FARIMA_HP["p"], FARIMA_HP["q"])
    return {"d": d, "order": order}


def _xgb(spec, seed):
    from sklearn.multioutput import MultiOutputRegressor
    from xgboost import XGBRegressor

    base = XGBRegressor(
        max_depth=int(spec["max_depth"]),
        random_state=int(seed),
        tree_method="hist",
        n_jobs=XGB_THREADS,
        verbosity=0,
        **XGB_HP,
    )
    return MultiOutputRegressor(base, n_jobs=1)


def fit(spec: dict, series, parts: dict, h: int, seed: int):
    """Fits that read train only (none of these models uses val-A except through select):
    ARIMA order, FARIMA d and order, XGBoost trees on level-normalised train windows whose
    targets are all observed. Returns None for naive, seasonal-naive, Holt-Winters, Theta.
    """
    m = spec["model"]
    assert m in MODELS
    if m in ("naive", "seasonal_naive", "holt_winters", "theta"):
        return None
    L = int(spec["length"])
    X, Y = train_windows(series, parts, L, h)
    if m == "arima":
        order = tuple(spec["order"]) if "order" in spec else _pick_arima_order(X)
        return {"order": tuple(int(v) for v in order)}
    if m == "farima":
        return _fit_farima(X, spec)
    keep = np.all(np.isfinite(Y), axis=1)  # 3.2: missing targets never enter a fit
    X, Y = X[keep], Y[keep]
    last = X[:, -1:]
    t0 = time.perf_counter()
    model = _xgb(spec, seed).fit(X - last, Y - last)
    return {
        "model": model,
        "n_train": int(X.shape[0]),
        "fit_seconds": time.perf_counter() - t0,
    }


def forecast_one(spec: dict, handle, x: np.ndarray, h: int) -> np.ndarray:
    """Forecast of one context x (pure function, used per window)."""
    m = spec["model"]
    if m == "naive":
        return _naive(x, h)
    if m == "seasonal_naive":
        return _seasonal_naive(x, h)
    if m == "arima":
        return _arima(x, h, handle["order"])
    if m == "farima":
        return _farima(x, h, handle["d"], handle["order"], FARIMA_HP["trunc_K"])
    if m == "holt_winters":
        return _holt_winters(x, h)
    if m == "theta":
        return _theta(x, h)
    raise ValueError(m)


def predict(handle, spec: dict, series, t_ends, h: int) -> dict:
    """Forecasts of the windows ending at t_ends, each from context(series, t, L)."""
    L = int(spec.get("length", 168))
    X = contexts(series, t_ends, L)
    if spec["model"] == "xgboost":
        last = X[:, -1:]
        p = handle["model"].predict(X - last) + last
    else:
        p = (
            np.stack([forecast_one(spec, handle, x, h) for x in X])
            if len(X)
            else np.zeros((0, h))
        )
    p = np.asarray(p, dtype=np.float64).reshape(len(t_ends), h)
    if not np.all(np.isfinite(p)):
        raise RuntimeError(f"{spec['model']}: non-finite forecast")
    return {"p": p}


def fit_predict(spec, series, parts, h, seed, t_ends) -> dict:
    """One picklable job for parallel.py: fit, then predict."""
    t0 = time.perf_counter()
    hd = fit(spec, series, parts, h, seed)
    t1 = time.perf_counter()
    out = predict(hd, spec, series, t_ends, h)
    meta = {"fit_seconds": t1 - t0, "predict_seconds": time.perf_counter() - t1}
    if spec["model"] in ("arima", "farima"):
        meta.update({k: v for k, v in hd.items()})
    return {**out, "meta": meta}


# ------------------------------------------------------------ choices on val-A
def candidates(model: str) -> list:
    """Specs among which select() chooses on val-A (3.3, 3.4); the first wins ties."""
    if model in ("naive", "seasonal_naive"):
        return [{"model": model, "length": 168}]
    if model == "xgboost":
        return [
            {"model": model, "length": L, "max_depth": d}
            for L in LENGTHS
            for d in DEPTHS
        ]
    return [{"model": model, "length": L} for L in LENGTHS]


def select(
    model: str, series, parts, h: int, seed: int = 42, extra: dict | None = None
):
    """Choice on the val-A windows with 512 gap-free past points (3.3): lowest scaled RMSE,
    ties to the earlier candidate. `extra` is merged into every candidate (e.g. a fixed
    ARIMA order when pmdarima is missing)."""
    cands = [{**c, **(extra or {})} for c in candidates(model)]
    if len(cands) == 1:
        return {"chosen": cands[0], "rows": []}
    tv = window_ends(series, parts, "vala", h)
    if tv.size == 0:
        raise RuntimeError("val-A has no scored window")
    y = targets(series, tv, h)
    rows = []
    for c in cands:
        r = fit_predict(c, series, parts, h, seed, tv)
        rows.append({"spec": c, "vala_rmse": scaled_rmse(y, r["p"]), **r["meta"]})
    best = min(rows, key=lambda r: r["vala_rmse"])
    return {"chosen": best["spec"], "n_vala_windows": int(tv.size), "rows": rows}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["select"])
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--trace", required=True)
    ap.add_argument("--h", type=int, required=True)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    series, parts = load_dev(a.trace)
    res = select(a.model, series, parts, a.h)
    print(json.dumps(res["chosen"], sort_keys=True))
    if a.out:
        a.out.write_text(json.dumps(res, indent=1, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
