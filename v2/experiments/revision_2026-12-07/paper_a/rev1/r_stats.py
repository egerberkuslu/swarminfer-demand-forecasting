"""Statistics of the held-out round R (addition A2 of DEVIATIONS_REV1.md): the interval of the endpoint 5.3 as a percentile
bootstrap over series stratified by family, the rule of 5.5, the two-sided bootstrap p for the Holm family, the tail of
the per-series gains and the repair criterion. Pure functions; `analyze_r.py` reads the files.
"""

import numpy as np
import pandas as pd

import rev1_lib as R

N_BOOT = 10000  # A2
LEVEL_PRIMARY = 0.975  # A2: one two-sided 97.5 % interval for each of RP1 and RP2
LEVEL_SECONDARY = 0.95  # A2
DELTA = 1.0  # 5.5, per cent
HOLM_ALPHA = 0.05
TAIL_Q = 0.05  # A2 (b): fifth percentile over series
TAIL_FLOOR = -1.0  # A2 (b), per cent
NO_HARM = ("EQUIVALENT", "SMALL BENEFIT", "RELEVANT BENEFIT")  # A2 (a)


def finite(g: pd.DataFrame, col="G") -> pd.DataFrame:
    return g[np.isfinite(g[col].to_numpy(np.float64))]


def boot_means(g, col="G", strata="family", n=N_BOOT, seed=R.SEED) -> np.ndarray:
    """A2: series resampled with replacement within each family, mean over all series; the n bootstrap means. Same draws
    as `c1_stats.stratified_series_bootstrap` (strata in sorted order, one generator).
    """
    g = finite(g, col)
    rng = np.random.default_rng(seed)
    vals = g[col].to_numpy(np.float64)
    key = g[strata].to_numpy()
    tot = np.zeros(n)
    for k in sorted(set(key)):
        ix = np.flatnonzero(key == k)
        draw = rng.integers(0, len(ix), size=(n, len(ix)))
        tot += vals[ix][draw].sum(1)
    return tot / len(vals)


def boot_p(means) -> float:
    """Two-sided bootstrap p of a mean of 0: twice the smaller share of bootstrap means on either side of 0, with one
    added to count and total (never 0)."""
    means = np.asarray(means, dtype=float)
    k = min(int((means <= 0).sum()), int((means >= 0).sum()))
    return float(min(1.0, 2 * (k + 1) / (len(means) + 1)))


def interval(g, level, col="G", strata="family", n=N_BOOT, seed=R.SEED) -> dict:
    """Mean over series with the stratified percentile interval at `level` and the bootstrap p."""
    gf = finite(g, col)
    means = boot_means(gf, col, strata, n, seed)
    a = (1 - level) / 2
    lo, hi = np.quantile(means, [a, 1 - a])
    return {
        "mean": float(gf[col].mean()),
        "lo": float(lo),
        "hi": float(hi),
        "p": boot_p(means),
        "n": int(len(gf)),
        "strata": int(gf[strata].nunique()),
        "n_dropped_nonfinite": int(len(g) - len(gf)),
    }


def primary(g, delta=DELTA, level=LEVEL_PRIMARY, col="G", strata="family") -> dict:
    """A2, 5.5: the 97.5 % interval, the outcome with margin delta and the smallest margin that gives equivalence."""
    ci = interval(g, level, col, strata)
    return {
        **ci,
        "decision": R.decide(ci["lo"], ci["hi"], delta),
        "delta": delta,
        "delta_min": R.equivalence_margin(ci["lo"], ci["hi"]),
    }


def holm_family(res: list[dict], alpha=HOLM_ALPHA) -> pd.DataFrame:
    """A2 secondary family: Holm-adjusted p; significant in favour of the first arm when the adjusted p is below alpha
    and the lower bound of the 95 % interval is above 0, against it when the upper bound is below 0.
    """
    df = pd.DataFrame(res)
    df["p_holm"] = R.holm(df["p"].to_numpy(np.float64)) if len(df) else []
    df["significant_favour"] = (df["p_holm"] < alpha) & (df["lo"] > 0)
    df["significant_against"] = (df["p_holm"] < alpha) & (df["hi"] < 0)
    return df


def tail(values, q=TAIL_Q, floor=TAIL_FLOOR) -> dict:
    """Tail of the per-series gains of one arm: the q-quantile (linear interpolation between order statistics), the
    minimum and the share of series below the floor."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    return {
        "p05": float(np.quantile(v, q)),
        "min": float(v.min()),
        "share_below_floor": float((v < floor).mean()),
        "n": int(len(v)),
    }


def repair(
    rp1: dict, guard_tail: dict, control_p05_q95: float, plain: dict, plain_tail: dict
) -> dict:
    """A2, repair criterion. (a) the outcome of RP1 is one of NO_HARM; (b) the fifth percentile over series of the gain of
    the guarded CHA-S is at least -1 per cent; (c) that fifth percentile lies above the 95th percentile of the same
    statistic under the random control of the guard. `plain` is the rule of 5.5 applied to CHA-S without a guard
    (97.5 % interval): if it already meets (a) and (b), no harm occurred on this pool and the guard is not called a
    repair."""
    a = rp1["decision"] in NO_HARM
    b = guard_tail["p05"] >= TAIL_FLOOR
    c = guard_tail["p05"] > control_p05_q95
    plain_ok = plain["decision"] in NO_HARM and plain_tail["p05"] >= TAIL_FLOOR
    if plain_ok:
        verdict = "NO HARM WITHOUT A GUARD"
    elif a and b and c:
        verdict = "REPAIRED"
    else:
        verdict = "NOT REPAIRED"
    return {
        "a_rp1_no_harm": bool(a),
        "b_tail_above_floor": bool(b),
        "c_tail_above_control": bool(c),
        "guard_p05": guard_tail["p05"],
        "control_p05_q95": float(control_p05_q95),
        "plain_decision": plain["decision"],
        "plain_p05": plain_tail["p05"],
        "plain_meets_a_and_b": bool(plain_ok),
        "verdict": verdict,
    }
