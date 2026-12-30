"""Statistics of stage C1 (REPAIR_PREREG_REV1.md sections 3.6, 3.8, 5.3 to 5.8; DEVIATIONS_REV1.md C6, C30).

Pure functions on per-seed metric rows, shared by stage_c1.py (step valb: E2 choice, checks of 5.6 on K4 (D10), power) and
analyze_c1.py (step test: estimand, decision, Holm family, attribution, sensitivities). Nothing here reads a file.

Metric rows (pandas DataFrame, one row per series, expert set, horizon, decomposition seed and arm):
  series (str), institution (int), expert ("E1" or "E2"), h, seed, arm, rmse, mase, smape, peak_rmse, ...
Gain of an arm A against a reference B for series s and horizon h (5.3, 3.8):
  G = 100 (R_B - R_A) / R_B, each R the mean over decomposition seeds of the per-seed metric.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats as sps

import rev1_lib as R

H_C1 = (1, 6, 24)  # 5.2
DEC_SEEDS_C1 = (42, 123, 2024)  # 5.2
DELTA = 1.0  # 5.5, per cent
LEVEL_PRIMARY = 0.975  # 5.5: Bonferroni over P1 and P2
LEVEL_SECONDARY = 0.95  # 3.9 e: two-sided p, Holm at 0.05
HOLM_ALPHA = 0.05
K3_WEIGHT_MAX = 0.05  # 5.6
POWER_SD_MAX, POWER_ICC_MAX = 1.5, 0.4  # 5.8
TRUE_GAINS = (0.5, 1.0, 2.0)  # 5.8 (task): power at these true gains
N_BOOT = 10000  # 5.4
E2_ORDER = ("chronos2_zs", "tirex_zs", "flowstate_zs", "timesfm3_zs")  # 3.6: tie order


# ------------------------------------------------------------------------------------------------------------- E2


def choose_e2(table: dict, hs=H_C1, order=E2_ORDER) -> dict:
    """3.6, frozen expert E2: per series the candidate with the lowest val-A scaled RMSE averaged over the horizons hs;
    exact ties go to the earlier candidate of `order` (Chronos-2, TiRex, FlowState, TimesFM-3.0).
    table[series][candidate][h] = val-A scaled RMSE (inf or NaN for a failed forecast, never chosen).
    Returns {series: {"chosen": name or None, "mean_rmse": {cand: value}}}."""
    out = {}
    for s, row in table.items():
        mean = {}
        for c in order:
            v = [float(row.get(c, {}).get(h, np.nan)) for h in hs]
            mean[c] = float(np.mean(v)) if np.all(np.isfinite(v)) else float("inf")
        ok = [c for c in order if np.isfinite(mean[c])]
        best = min(ok, key=lambda c: (mean[c], order.index(c))) if ok else None
        out[s] = {"chosen": best, "mean_rmse": mean}
    return out


# ---------------------------------------------------------------------------------------------------------- gains


def seed_mean(rows: pd.DataFrame, metric="rmse") -> pd.DataFrame:
    """3.8: the metric of each seed averaged over seeds, per series, expert set, horizon and arm."""
    keys = ["series", "institution", "expert", "h", "arm"]
    return rows.groupby(keys, as_index=False)[metric].mean()


def gains(rows, expert, arm, ref="expert", metric="rmse", hs=H_C1) -> pd.DataFrame:
    """5.3: per series G_h = 100 (R_ref - R_arm) / R_ref for each h in hs, and G = their mean (the series' value of the
    estimand). A series that lacks a horizon or has a non-finite R gets G = NaN (dropped by the callers, and listed).
    """
    m = seed_mean(rows[rows["expert"] == expert], metric)
    a = m[m["arm"] == arm].set_index(["series", "institution", "h"])[metric]
    b = m[m["arm"] == ref].set_index(["series", "institution", "h"])[metric]
    g = (100 * (b - a) / b).rename("G").reset_index()
    w = g.pivot_table(
        index=["series", "institution"], columns="h", values="G", dropna=False
    )
    w = w.reindex(columns=list(hs))
    w.columns = [f"G_h{h}" for h in hs]
    w["G"] = w[[f"G_h{h}" for h in hs]].mean(axis=1, skipna=False)
    return w.reset_index()


def finite(g: pd.DataFrame, col="G") -> pd.DataFrame:
    return g[np.isfinite(g[col].to_numpy(np.float64))]


# --------------------------------------------------------------------------------------------- primary and family


def interval(g: pd.DataFrame, level, col="G") -> dict:
    """5.4: mean over series with the CR2 interval (institutions as clusters, Student t, N^2 / sum n_g^2 df)."""
    g = finite(g, col)
    return R.cr2_interval(
        g[col].to_numpy(np.float64), g["institution"].to_numpy(), level
    )


def primary(g: pd.DataFrame, delta=DELTA, level=LEVEL_PRIMARY, col="G") -> dict:
    """5.4, 5.5: the 97.5 % CR2 interval, the decision with margin delta, and the smallest delta with L > -delta and
    U < delta."""
    ci = interval(g, level, col)
    return {
        **ci,
        "decision": R.decide(ci["lo"], ci["hi"], delta),
        "delta": delta,
        "delta_min": R.equivalence_margin(ci["lo"], ci["hi"]),
    }


def secondary_specs() -> list[dict]:
    """5.7: the family of secondary comparisons. For each expert set: CHA-S against the simple average, selection, least
    squares, Hedge, K1 and K2 (attribution needs K1 and K2 for both experts), and rolling against fixed weight; plus
    CHA-S with E2 against the reference ensemble of three foundation models. Positive G: the first-named arm is better.
    """
    out = []
    for e in ("E1", "E2"):
        for ref in ("average", "selection", "lsq", "hedge", "K1", "K2"):
            out.append(
                {"name": f"{e}:chas_vs_{ref}", "expert": e, "arm": "chas", "ref": ref}
            )
    out.append(
        {
            "name": "E2:chas_vs_ref_ensemble",
            "expert": "E2",
            "arm": "chas",
            "ref": "ref_ensemble",
        }
    )
    for e in ("E1", "E2"):
        out.append(
            {
                "name": f"{e}:rolling_vs_chas",
                "expert": e,
                "arm": "rolling",
                "ref": "chas",
            }
        )
    return out


def holm_family(res: list[dict], alpha=HOLM_ALPHA) -> pd.DataFrame:
    """3.9 e, 5.7: Holm-adjusted p over the family; `res` holds dicts with name, mean, lo, hi (95 %), p. A comparison is
    significant in favour of the first arm when the adjusted p is below alpha and the lower bound is above 0.
    """
    df = pd.DataFrame(res)
    df["p_holm"] = R.holm(df["p"].to_numpy(np.float64)) if len(df) else []
    df["significant_favour"] = (df["p_holm"] < alpha) & (df["lo"] > 0)
    return df


def attribution(decision: str, k1: dict, k2: dict, alpha=HOLM_ALPHA) -> dict:
    """5.7: a benefit (RELEVANT or SMALL BENEFIT) is attributed to the decomposition expert only if CHA-S also beats both
    K1 and K2 for that expert, each with Holm-adjusted p below alpha and a lower bound above 0.
    """
    benefit = decision in ("RELEVANT BENEFIT", "SMALL BENEFIT")
    beats = {
        k: bool(d["p_holm"] < alpha and d["lo"] > 0)
        for k, d in (("K1", k1), ("K2", k2))
    }
    if not benefit:
        return {
            "applies": False,
            "beats": beats,
            "attributed_to_decomposition": None,
            "verdict": f"no benefit ({decision}); the attribution rule does not apply",
        }
    ok = beats["K1"] and beats["K2"]
    return {
        "applies": True,
        "beats": beats,
        "attributed_to_decomposition": ok,
        "verdict": (
            "benefit attributed to the decomposition expert (CHA-S beats K1 and K2)"
            if ok
            else "the gain is that of combining the expert with any second forecast (CHA-S does not beat both K1 and K2)"
        ),
    }


# ----------------------------------------------------------------------------------------------------- sensitivities


def stratified_series_bootstrap(g, n=N_BOOT, seed=R.SEED, level=LEVEL_PRIMARY, col="G"):
    """5.4 sensitivity: series resampled with replacement within each institution, mean over all series; percentile."""
    g = finite(g, col)
    rng = np.random.default_rng(seed)
    vals = g[col].to_numpy(np.float64)
    groups = [
        np.flatnonzero(g["institution"].to_numpy() == k)
        for k in sorted(set(g["institution"]))
    ]
    tot = np.zeros(n)
    for ix in groups:
        draw = rng.integers(0, len(ix), size=(n, len(ix)))
        tot += vals[ix][draw].sum(1)
    means = tot / len(vals)
    a = (1 - level) / 2
    lo, hi = np.quantile(means, [a, 1 - a])
    return float(lo), float(hi)


def institution_weighted(
    g, n=N_BOOT, seed=R.SEED, level=LEVEL_PRIMARY, col="G"
) -> dict:
    """5.4 sensitivity: the mean of the institution means, with a percentile bootstrap over institutions."""
    g = finite(g, col)
    im = g.groupby("institution")[col].mean().to_numpy(np.float64)
    draw = np.random.default_rng(seed).integers(0, len(im), size=(n, len(im)))
    means = im[draw].mean(1)
    a = (1 - level) / 2
    lo, hi = np.quantile(means, [a, 1 - a])
    return {
        "mean": float(im.mean()),
        "lo": float(lo),
        "hi": float(hi),
        "institutions": len(im),
    }


def sensitivities(g, hs=H_C1, delta=DELTA, level=LEVEL_PRIMARY) -> dict:
    """5.4: the four sensitivities (not decisive)."""
    gf = finite(g)
    cb = R.cluster_bootstrap(
        gf["G"].to_numpy(np.float64),
        gf["institution"].to_numpy(),
        n=N_BOOT,
        seed=R.SEED,
        level=level,
    )
    sb = stratified_series_bootstrap(gf, level=level)
    out = {
        "cluster_bootstrap": {
            "lo": cb[0],
            "hi": cb[1],
            "decision": R.decide(cb[0], cb[1], delta),
        },
        "series_bootstrap_stratified": {
            "lo": sb[0],
            "hi": sb[1],
            "decision": R.decide(sb[0], sb[1], delta),
        },
        "institution_weighted": institution_weighted(gf, level=level),
    }
    iw = out["institution_weighted"]
    iw["decision"] = R.decide(iw["lo"], iw["hi"], delta)
    for h in hs:
        out[f"h{h}_alone"] = primary(g, delta, level, col=f"G_h{h}")
    return out


# ------------------------------------------------------------------------------------------ controls K3, K4 and power

K4_SEED_OFFSET = 1_000_000  # D10: generator seed 20261207 + 1,000,000 + series id


def k4_noise(series_id, t_ends, h, sd, n) -> np.ndarray:
    """D10, control K4: independent Gaussian noise with mean 0 and the SD of the train part (scaled units). One generator
    per series with seed 20261207 + 1,000,000 + series id draws an (n, 24) array once; the window with origin t takes row t,
    first h columns, so the draw is the same for every horizon, decomposition seed and set of requested windows.
    """
    assert 1 <= h <= 24 and np.isfinite(sd) and sd > 0
    t = np.asarray(t_ends, np.int64)
    assert t.min() >= 0 and t.max() < n
    z = np.random.default_rng(R.SEED + K4_SEED_OFFSET + int(series_id)).standard_normal(
        (n, 24)
    )
    return sd * z[t, :h]


def mix_control(y_fit, c_fit, f_fit, c_eval, f_eval) -> tuple[np.ndarray, float]:
    """3.7 and D10: a control forecast c mixed with the expert f by the clipped closed-form rule of 3.6 fitted on the fit
    rows (rev1_lib.closed_form_weight); returns the forecast on the evaluation rows and the weight.
    """
    a = R.closed_form_weight(y_fit, c_fit, f_fit)["alpha"]
    return a * np.asarray(c_eval) + (1 - a) * np.asarray(f_eval), float(a)


def k4_arm(y_fit, f_fit, t_fit, f_eval, t_eval, h, series_id, sd, n):
    """D10: K4 = expert + k4_noise, mixed with the expert; forecast on the evaluation rows and weight."""
    c_fit = np.asarray(f_fit) + k4_noise(series_id, t_fit, h, sd, n)
    c_eval = np.asarray(f_eval) + k4_noise(series_id, t_eval, h, sd, n)
    return mix_control(y_fit, c_fit, f_fit, c_eval, f_eval)


def control_check(
    g: pd.DataFrame, weights, level=LEVEL_PRIMARY, w_max=K3_WEIGHT_MAX
) -> dict:
    """5.6 with D10: a control passes when the lower bound of the 97.5 % CR2 interval of its gain (against the expert) is
    not above 0 and the median of its weights (over series and horizons) is at most 0.05; otherwise STOP. The verdict
    of the stage is taken on K4; the same quantities of K3 are reported as the gain of shrinking the expert toward the
    train mean."""
    ci = interval(g, level)
    w = np.asarray(weights, np.float64)
    assert w.ndim == 1 and len(w) and np.isfinite(w).all()
    med = float(np.median(w))
    ok_lo, ok_w = bool(ci["lo"] <= 0), bool(med <= w_max)
    return {
        **ci,
        "median_weight": med,
        "lo_not_above_0": ok_lo,
        "median_weight_at_most_0.05": ok_w,
        "verdict": "PASS" if ok_lo and ok_w else "STOP",
    }


k3_check = control_check  # name used before D10


def icc_anova(values, clusters) -> float:
    """One-way ANOVA estimator of the intra-cluster correlation with unequal cluster sizes, truncated at 0; NaN when no
    cluster has two members."""
    y = np.asarray(values, np.float64)
    _, inv = np.unique(np.asarray(clusters), return_inverse=True)
    n_g = np.bincount(inv)
    N, K = len(y), len(n_g)
    if N == K or K < 2:
        return float("nan")
    mg = np.bincount(inv, weights=y) / n_g
    msb = float(np.sum(n_g * (mg - y.mean()) ** 2) / (K - 1))
    msw = float(np.sum((y - mg[inv]) ** 2) / (N - K))
    n0 = (N - np.sum(n_g**2) / N) / (K - 1)
    sb2 = max(0.0, (msb - msw) / n0)
    return float(sb2 / (sb2 + msw)) if sb2 + msw > 0 else 0.0


def decide_vec(L, U, delta) -> np.ndarray:
    """R.decide on arrays (5.5, conditions in the registered order)."""
    L, U = np.asarray(L), np.asarray(U)
    out = np.full(L.shape, "UNDETERMINED", dtype=object)
    done = np.zeros(L.shape, bool)
    for name, cond in (
        ("WORSE", U < 0),
        ("RELEVANT BENEFIT", (L > 0) & (U >= delta)),
        ("SMALL BENEFIT", (L > 0) & (U < delta)),
        ("EQUIVALENT", (L > -delta) & (U < delta) & (L <= 0)),
    ):
        c = cond & ~done
        out[c] = name
        done |= c
    return out


def power_sim(
    values,
    clusters,
    true_gains=TRUE_GAINS,
    delta=DELTA,
    level=LEVEL_PRIMARY,
    n_sim=N_BOOT,
    seed=R.SEED,
) -> dict:
    """5.8: power by simulation. Gains G_s = mu + b_g + e_s on the institution allocation of the pool, with total SD the
    between-series SD of the val-B gains and intra-institution correlation their ANOVA ICC (b and e normal); each
    simulated pool gets the 97.5 % CR2 interval of 5.4 and the decision of 5.5. Also mu = 0 (chance of EQUIVALENT).
    """
    y = np.asarray(values, np.float64)
    assert y.ndim == 1 and np.isfinite(y).all()
    cl = np.asarray(clusters)
    _, inv = np.unique(cl, return_inverse=True)
    n_g = np.bincount(inv)
    N, K = len(y), len(n_g)
    sd = float(np.std(y, ddof=1))
    icc = icc_anova(y, cl)
    icc_sim = 0.0 if not np.isfinite(icc) else icc
    df = N**2 / float(np.sum(n_g.astype(np.float64) ** 2))
    q = float(sps.t.ppf(1 - (1 - level) / 2, df))
    rng = np.random.default_rng(seed)
    I = np.zeros((N, K))
    I[np.arange(N), inv] = 1.0
    res = {}
    for mu in (0.0, *true_gains):
        b = rng.standard_normal((n_sim, K)) * sd * math.sqrt(icc_sim)
        e = rng.standard_normal((n_sim, N)) * sd * math.sqrt(1 - icc_sim)
        G = mu + b[:, inv] + e
        m = G.mean(1)
        S = (G - m[:, None]) @ I
        se = np.sqrt(np.sum(S**2 / (1 - n_g / N), axis=1) / N**2)
        d = decide_vec(m - q * se, m + q * se, delta)
        shares = {
            k: float(np.mean(d == k))
            for k in (
                "WORSE",
                "RELEVANT BENEFIT",
                "SMALL BENEFIT",
                "EQUIVALENT",
                "UNDETERMINED",
            )
        }
        res[f"mu_{mu:g}"] = {
            "outcomes": shares,
            "p_benefit": shares["RELEVANT BENEFIT"] + shares["SMALL BENEFIT"],
            "mean_half_width": float(np.mean(q * se)),
        }
    return {
        "n_series": N,
        "n_institutions": K,
        "sd_between_series": sd,
        "icc": icc,
        "icc_used": icc_sim,
        "df": df,
        "level": level,
        "delta": delta,
        "n_sim": n_sim,
        "seed": seed,
        "sim": res,
        "flag_sd_above_1.5_or_icc_above_0.4": bool(
            sd > POWER_SD_MAX or (np.isfinite(icc) and icc > POWER_ICC_MAX)
        ),
    }


def weight_blocks(h, stride) -> dict:
    """D1 in windows: blocks of 24 steps, h and 2h steps converted to scored windows at the given stride (C1: 3)."""
    c = lambda k: max(1, int(math.ceil(k / stride)))  # noqa: E731
    return {"b24": c(24), "bh": c(h), "b2h": c(2 * h)}


def checks_56(rows: pd.DataFrame, ws: pd.DataFrame, hs=H_C1) -> dict:
    """5.6 with D10, for E1 and E2: the verdict (PASS or STOP) from control K4; next to it the same quantities for K3,
    read as the gain of shrinking the expert toward the train mean (no verdict). PASS only if K4 passes for both experts.
    Weights are taken once per series and horizon (K3 and K4 do not depend on the decomposition seed).
    """
    out = {
        "registration": "REPAIR_PREREG_REV1.md 5.6 with DEVIATIONS_REV1.md D10 (verdict on K4)"
    }
    for e in ("E1", "E2"):
        out[e] = {}
        for k in ("K4", "K3"):
            label = "K4" if k == "K4" else "K3_shrinkage_toward_train_mean"
            if not len(rows) or e not in set(rows["expert"]):
                out[e][label] = {"verdict": "STOP", "reason": "no rows"}
                continue
            g = finite(gains(rows, e, k, hs=hs))
            w = (
                ws[ws["expert"] == e]
                .drop_duplicates(["series", "h"])[k]
                .to_numpy(np.float64)
            )
            if not len(g) or len(set(g["institution"])) < 2:
                c = {"verdict": "STOP", "reason": "fewer than two institutions"}
            else:
                c = control_check(g, w)
            if k == "K3":
                c = {x: v for x, v in c.items() if x != "verdict"}
            out[e][label] = c
    out["verdict"] = (
        "PASS"
        if all(out[e]["K4"]["verdict"] == "PASS" for e in ("E1", "E2"))
        else "STOP"
    )
    return out
