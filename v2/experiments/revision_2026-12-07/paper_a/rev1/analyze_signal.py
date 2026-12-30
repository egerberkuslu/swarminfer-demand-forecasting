"""The weight as a signal: two descriptive analyses on saved forecasts (DEVIATIONS_REV1.md D12; REPAIR_PREREG_REV1.md
section 4, 3.6, 3.7). No model is run; everything comes from the forecast files of stage D (out/dev/) or of the test
step of C1 (out/c1/test/). Both analyses are exploratory and carry no decision rule.

(a) Degradation sweep (development cells, --part dev). For each cell (trace, horizon) and decomposition seed, the val-B
    and test forecasts of the decomposition expert and of E1 (Chronos-Bolt) are loaded with stage_common.load_group.
    Independent Gaussian noise with SD gamma times the SD of E1's val-B error (observed cells) is added to E1's
    forecasts on val-B and on test, gamma in {0, 0.25, 0.5, 1, 2}, 20 draws per gamma, independent draws for the two
    parts. One generator per cell, numpy.random.default_rng(20261207 + cell index), cell index = position in the
    trace-by-horizon grid (traces in the order of rev1_lib.DEV_TRACES, horizons 1, 3, 6, 12, 24); per gamma (ascending)
    and draw it draws the val-B noise, then the test noise. The same draws serve every decomposition seed. The
    closed-form weight of 3.6 is refitted on the degraded val-B forecasts; on test the weight and the gain
    G = 100 (R_degraded - R_mixture) / R_degraded are recorded. Two reference curves (D12): the same refit and gain with
    the noise control K3 (rev1_lib.noise_forecast, series id of stage_common.SERIES_ID, the draw the arms use) and with
    the seasonal-naive control K1 (its saved forecasts) in place of the decomposition forecast; diff_k3 and diff_k1 are
    the gain of the decomposition expert minus that of the reference (positive: more than shrinkage or a naive second
    forecast would give).
      out/dev/tables/signal_degradation.csv        per cell, seed, gamma: mean, min, max over the draws of weight and gain,
                                                   ref_k3_*, ref_k1_* the same for the references, diff_k3, diff_k1
      out/dev/tables/signal_degradation_trace.csv  per trace and gamma: means over horizons, seeds and draws
    Note: noise added to the expert makes it over-dispersed, so any second forecast centred on the target mean earns a
    shrinkage weight that grows with gamma; the sweep shows that the weight recovers an expert degraded by independent
    noise and says nothing about natural degradation (D12).

(b) Natural bad windows (development cells, --part dev; (c) the series of C1, --part c1). On the test part a window is
    bad when the window error of the expert (RMSE over its observed h steps) is above the 90th percentile of the window
    errors of its cell. Scores of a window, all from windows labelled before it (origin s with s + h <= t; the val-B
    windows precede the test windows, as rolling_weights of 3.7 does):
      weight      the rolling closed-form weight of 3.7 (rev1_lib.rolling_weights, last 60 labelled windows)
      rmse_exp    the RMSE of the expert over the same 60 labelled windows
      log_ratio   log(RMSE of the expert / RMSE of the decomposition expert) over those windows
      last_err    the window error of the last labelled window
    Scores that depend on the decomposition expert (weight, log_ratio) are averaged over its seeds. The area under the
    curve (AUC; probability that a bad window scores above a good one, ties 1/2) is computed per cell and pooled over
    cells as the stratified Mann-Whitney statistic (concordant pairs within cells over all pairs within cells). Null:
    1,000 circular shifts of the bad labels against the scores within every cell (one generator, seed 20261207).
    Interval: percentile bootstrap (10,000 resamples, seed 20261207) over traces (dev) or institutions (c1). The smallest
    AUC detectable with 80 per cent power (one-sided, 5 per cent): the smallest true AUC on a 0.001 grid for which the
    null draws shifted to that mean exceed the null's 95th percentile in at least 80 per cent of cases.
      dev: out/dev/tables/signal_natural.csv, out/dev/tables/signal_summary.json (with the sweep summary)
      c1:  out/c1/tables/signal_natural_c1.csv, out/c1/tables/signal_summary_c1.json (E1 and E2 separately); refuses
           before the test step of C1 has completed (analyze_c1.require_test_done)

  REV1_STAGE=dev-test PYTHONPATH= ../../../../.tsfm-venv/bin/python analyze_signal.py --part dev
  REV1_STAGE=test     PYTHONPATH= ../../../../.tsfm-venv/bin/python analyze_signal.py --part c1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rev1_lib as R  # noqa: E402
import stage_common as SC  # noqa: E402

GAMMAS = (0.0, 0.25, 0.5, 1.0, 2.0)  # D12
N_DRAWS = 20  # D12
W_ROLL = 60  # 3.7
BAD_Q = 90  # D12: bad window above the 90th percentile of the cell
N_NULL = 1000  # D12
N_BOOT = 10000
POWER, ALPHA = 0.8, 0.05
SCORES = ("weight", "rmse_exp", "log_ratio", "last_err")
E1 = SC.EXPERT_E1


# --------------------------------------------------------------------------------------------------- loading


def load_cell(stage, trace, h, seed, expert=E1, dec="dec") -> dict | None:
    """Val-B and test forecasts of the expert and of the decomposition expert for one cell and seed (load_group checks
    equal t_last and targets). None if a file is missing or a part has no window."""
    out = {}
    for part in ("valb", "test"):
        f = [
            SC.fc_path(stage, part, trace, expert, h, SC.DET_SEED),
            SC.fc_path(stage, part, trace, dec, h, seed),
        ]
        if not all(p.exists() for p in f):
            return None
        e, d = SC.load_group(f)
        if len(e["t_last"]) == 0:
            return None
        out[part] = {"y": e["y"], "f": e["p"], "d": d["p"], "t": e["t_last"] - h}
    return out


def _gain(y, base, mix) -> float:
    rb = R.scaled_rmse(y, base)
    return float(100 * (rb - R.scaled_rmse(y, mix)) / rb)


# --------------------------------------------------------------------------------------------- (a) the sweep


def sweep_draws(cell_index, n_valb, n_test, h, gammas=GAMMAS, n_draws=N_DRAWS) -> dict:
    """Standard normal draws of one cell: {gamma: (valb (n_draws, n_valb, h), test (n_draws, n_test, h))}."""
    rng = np.random.default_rng(R.SEED + int(cell_index))
    out = {}
    for g in gammas:
        v = np.empty((n_draws, n_valb, h))
        t = np.empty((n_draws, n_test, h))
        for k in range(n_draws):
            v[k] = rng.standard_normal((n_valb, h))
            t[k] = rng.standard_normal((n_test, h))
        out[g] = (v, t)
    return out


def _summ(prefix, ws, gs) -> dict:
    return {
        f"{prefix}weight_mean": float(np.mean(ws)),
        f"{prefix}weight_min": float(np.min(ws)),
        f"{prefix}weight_max": float(np.max(ws)),
        f"{prefix}gain_mean": float(np.mean(gs)),
        f"{prefix}gain_min": float(np.min(gs)),
        f"{prefix}gain_max": float(np.max(gs)),
    }


def sweep_cell(
    cell, cell_index, gammas=GAMMAS, n_draws=N_DRAWS, draws=None, refs=None
) -> list[dict]:
    """(a) for one cell and seed: per gamma the weight and gain over the draws, for the decomposition expert and, as
    reference curves (D12), for each second forecast in refs ({"k3": {"valb": (n, h), "test": (n, h)}, "k1": ...}):
    the same degraded expert, the same refit and the same gain with the reference in place of the decomposition
    forecast. diff_<ref> = mean gain of the decomposition expert minus mean gain of the reference.
    """
    vb, ts = cell["valb"], cell["test"]
    refs = refs or {}
    h = vb["y"].shape[1]
    m = np.isfinite(vb["y"])
    sd = float(np.std((vb["f"] - vb["y"])[m]))
    assert sd > 0
    draws = draws or sweep_draws(
        cell_index, len(vb["y"]), len(ts["y"]), h, gammas, n_draws
    )
    second = {"": (vb["d"], ts["d"])} | {
        f"ref_{k}_": (v["valb"], v["test"]) for k, v in refs.items() if v is not None
    }
    for k, (a_, b_) in second.items():
        assert a_.shape == vb["y"].shape and b_.shape == ts["y"].shape, k
    rows = []
    for g in gammas:
        zv, zt = draws[g]
        res = {k: ([], []) for k in second}
        for d in range(n_draws):
            fv = vb["f"] + g * sd * zv[d]
            ft = ts["f"] + g * sd * zt[d]
            for k, (cv, ct) in second.items():
                a = R.closed_form_weight(vb["y"], cv, fv)["alpha"]
                res[k][0].append(a)
                res[k][1].append(_gain(ts["y"], ft, a * ct + (1 - a) * ft))
        row = {"gamma": g, "sd_valb_error": sd, "n_draws": n_draws}
        for k, (ws, gs) in res.items():
            row.update(_summ(k, ws, gs))
        for k in ("k3", "k1"):
            row[f"diff_{k}"] = (
                row["gain_mean"] - row[f"ref_{k}_gain_mean"]
                if f"ref_{k}_gain_mean" in row
                else float("nan")
            )
        rows.append(row)
    return rows


def series_info(trace) -> dict:
    """K3 of a development cell exactly as stage_common.mixture_arms draws it: series id of stage_common.SERIES_ID, train
    mean and SD of the scaled series, its length."""
    series, parts, _, _ = SC.load_series(trace)
    tr = series[slice(*parts["train"])]
    return {
        "sid": SC.SERIES_ID.get(trace, 0),
        "mean": float(np.nanmean(tr)),
        "sd": float(np.nanstd(tr)),
        "n": len(series),
    }


def reference_forecasts(stage, trace, h, cell, info) -> dict:
    """D12 reference curves of one cell: K3 (rev1_lib.noise_forecast, the draw the arms use) and K1 (the saved
    seasonal-naive forecasts of val-B and test; None if a file is missing)."""
    refs = {
        "k3": {
            p: R.noise_forecast(
                info["sid"], cell[p]["t"], h, info["mean"], info["sd"], info["n"]
            )
            for p in ("valb", "test")
        }
    }
    k1 = {}
    for p in ("valb", "test"):
        f = SC.fc_path(stage, p, trace, "seasonal_naive", h, SC.DET_SEED)
        if not f.exists():
            k1 = None
            break
        d = SC.load_fc(f)
        if not np.array_equal(d["t_last"] - h, cell[p]["t"]):
            raise ValueError(f"{f}: windows differ from the expert's")
        k1[p] = d["p"]
    refs["k1"] = k1
    return refs


def sweep(
    stage, traces, hs, seeds, gammas=GAMMAS, n_draws=N_DRAWS, info=series_info
) -> tuple[pd.DataFrame, list]:
    rows, missing = [], []
    for i, tr in enumerate(traces):
        inf_ = None
        for j, h in enumerate(hs):
            ci = i * len(hs) + j
            draws = refs = None
            for s in seeds:
                c = load_cell(stage, tr, h, s)
                if c is None:
                    missing.append(f"{tr} h{h} s{s}")
                    continue
                if draws is None:
                    draws = sweep_draws(
                        ci, len(c["valb"]["y"]), len(c["test"]["y"]), h, gammas, n_draws
                    )
                    inf_ = inf_ or info(tr)
                    refs = reference_forecasts(stage, tr, h, c, inf_)
                    if refs["k1"] is None:
                        missing.append(
                            f"{tr} h{h}: seasonal-naive forecasts (K1 reference)"
                        )
                for r in sweep_cell(c, ci, gammas, n_draws, draws, refs):
                    rows.append({"trace": tr, "h": h, "cell_index": ci, "seed": s, **r})
    return pd.DataFrame(rows), missing


# ------------------------------------------------------------------------------------------- (b) natural windows


def window_error(y, p) -> np.ndarray:
    """RMSE of each window over its observed steps (NaN if none)."""
    m = np.isfinite(y)
    se = np.where(m, (p - np.where(m, y, 0)) ** 2, 0).sum(1)
    n = m.sum(1)
    return np.where(n > 0, np.sqrt(se / np.maximum(n, 1)), np.nan)


def rolling_scores(
    y_fit, d_fit, f_fit, t_fit, y_ev, d_ev, f_ev, t_ev, W=W_ROLL
) -> dict:
    """(b) scores of every evaluation window from the windows labelled before it (s + h <= t), over the fit rows (val-B)
    followed by the evaluation rows (test), as rev1_lib.rolling_weights."""
    h = np.asarray(y_fit).shape[1]
    Y = np.vstack([y_fit, y_ev])
    D = np.vstack([d_fit, d_ev])
    F = np.vstack([f_fit, f_ev])
    T = np.r_[np.asarray(t_fit, np.int64), np.asarray(t_ev, np.int64)]
    assert np.all(np.diff(T) > 0)
    w = R.rolling_weights(y_fit, d_fit, f_fit, y_ev, d_ev, f_ev, t_fit, t_ev, W=W)
    n_lab = np.searchsorted(T + h, np.asarray(t_ev, np.int64), side="right")
    ef, ed = window_error(Y, F), window_error(Y, D)
    m = np.isfinite(Y)
    se_f = np.where(m, (F - np.where(m, Y, 0)) ** 2, 0).sum(1)
    se_d = np.where(m, (D - np.where(m, Y, 0)) ** 2, 0).sum(1)
    cnt = m.sum(1)
    out = {k: np.full(len(t_ev), np.nan) for k in SCORES}
    out["weight"] = np.asarray(w, np.float64)
    for i, k in enumerate(n_lab):
        if k == 0:
            continue
        sl = slice(max(0, k - W), k)
        n = cnt[sl].sum()
        if n > 0:
            rf, rd = np.sqrt(se_f[sl].sum() / n), np.sqrt(se_d[sl].sum() / n)
            out["rmse_exp"][i] = rf
            out["log_ratio"][i] = np.log(rf / rd) if rd > 0 and rf > 0 else np.nan
        last = ef[:k][np.isfinite(ef[:k])]
        if len(last):
            out["last_err"][i] = last[-1]
    return out


def auc_counts(score, bad) -> tuple[float, float]:
    """(concordant pairs, pairs): a bad window above a good one counts 1, a tie 1/2."""
    s, b = np.asarray(score, float), np.asarray(bad, bool)
    ok = np.isfinite(s)
    s, b = s[ok], b[ok]
    nb, ng = int(b.sum()), int((~b).sum())
    if nb == 0 or ng == 0:
        return 0.0, 0.0
    r = rankdata(s, method="average")
    u = r[b].sum() - nb * (nb + 1) / 2
    return float(u), float(nb * ng)


def natural_cell(cells_by_seed) -> dict:
    """(b) for one cell: bad labels from the expert's test window errors (90th percentile of the cell), scores averaged
    over decomposition seeds where they depend on them. cells_by_seed: list of load_cell outputs (same windows).
    """
    c0 = cells_by_seed[0]
    ts = c0["test"]
    err = window_error(ts["y"], ts["f"])
    ok = np.isfinite(err)
    bad = err > np.nanpercentile(err, BAD_Q)
    per_seed = [
        rolling_scores(
            c["valb"]["y"],
            c["valb"]["d"],
            c["valb"]["f"],
            c["valb"]["t"],
            c["test"]["y"],
            c["test"]["d"],
            c["test"]["f"],
            c["test"]["t"],
        )
        for c in cells_by_seed
    ]
    sc = {
        k: np.nanmean(np.stack([p[k] for p in per_seed]), axis=0)
        if k in ("weight", "log_ratio")
        else per_seed[0][k]
        for k in SCORES
    }
    return {"bad": np.where(ok, bad, False), "ok": ok, "scores": sc}


def pooled(cells, score) -> tuple[float, np.ndarray]:
    """Stratified AUC over cells and the per-cell (concordant, pairs)."""
    cp = np.array(
        [auc_counts(c["scores"][score][c["ok"]], c["bad"][c["ok"]]) for c in cells]
    )
    return (
        float(cp[:, 0].sum() / cp[:, 1].sum()) if cp[:, 1].sum() > 0 else float("nan")
    ), cp


def shift_null(cells, score, n=N_NULL, seed=R.SEED) -> np.ndarray:
    """Circular-shift null: within every cell the bad labels are shifted by a random offset against the scores."""
    rng = np.random.default_rng(seed)
    out = np.empty(n)
    for k in range(n):
        c_, p_ = 0.0, 0.0
        for c in cells:
            s, b = c["scores"][score][c["ok"]], c["bad"][c["ok"]]
            if len(b) < 2:
                continue
            a, p = auc_counts(s, np.roll(b, int(rng.integers(1, len(b)))))
            c_, p_ = c_ + a, p_ + p
        out[k] = c_ / p_ if p_ > 0 else np.nan
    return out


def group_bootstrap(
    cp, groups, n=N_BOOT, seed=R.SEED, level=0.95
) -> tuple[float, float]:
    """Percentile bootstrap of the pooled AUC over groups (traces or institutions)."""
    g = np.asarray(groups)
    keys = sorted(set(g))
    if len(keys) < 2:
        return float("nan"), float("nan")
    sums = np.array([cp[g == k].sum(0) for k in keys])
    draw = np.random.default_rng(seed).integers(0, len(keys), size=(n, len(keys)))
    tot = sums[draw].sum(1)
    v = tot[:, 0] / np.where(tot[:, 1] > 0, tot[:, 1], np.nan)
    a = (1 - level) / 2
    lo, hi = np.nanquantile(v, [a, 1 - a])
    return float(lo), float(hi)


def min_detectable(null, power=POWER, alpha=ALPHA) -> float:
    """Smallest true AUC (0.001 grid) that the design detects with the given power, one-sided at alpha, by simulation
    from the null spread: the null draws are shifted to mean AUC and compared with the null's (1 - alpha) quantile.
    """
    z = null[np.isfinite(null)]
    crit = np.quantile(z, 1 - alpha)
    for a in np.arange(0.5, 1.0005, 0.001):
        if np.mean(z - z.mean() + a > crit) >= power:
            return float(round(a, 3))
    return float("nan")


def natural(
    stage, units, n_null=N_NULL, group_name="trace"
) -> tuple[pd.DataFrame, dict]:
    """(b)/(c): units = list of dicts {name, group, h, expert, seeds}; returns per-cell rows and the pooled summary."""
    cells, rows, missing = [], [], []
    for u in units:
        cs = [
            load_cell(stage, u["trace"], u["h"], s, expert=u["expert"])
            for s in u["seeds"]
        ]
        cs = [c for c in cs if c is not None]
        if not cs:
            missing.append(f"{u['trace']} h{u['h']} {u['expert']}")
            continue
        c = natural_cell(cs)
        c["group"] = u["group"]
        cells.append(c)
        rec = {
            "trace": u["trace"],
            "h": u["h"],
            "expert": u["expert"],
            group_name: u["group"],
            "n_windows": int(c["ok"].sum()),
            "n_bad": int(c["bad"].sum()),
            "n_seeds": len(cs),
        }
        for k in SCORES:
            a, p = auc_counts(c["scores"][k][c["ok"]], c["bad"][c["ok"]])
            rec[f"auc_{k}"] = a / p if p else np.nan
        rows.append(rec)
    summ = {"n_cells": len(cells), "missing": missing}
    if cells:
        groups = [c["group"] for c in cells]
        for k in SCORES:
            auc, cp = pooled(cells, k)
            null = shift_null(cells, k, n_null)
            lo, hi = group_bootstrap(cp, groups)
            summ[k] = {
                "auc": auc,
                "null_mean": float(np.nanmean(null)),
                "null_lo": float(np.nanquantile(null, 0.025)),
                "null_hi": float(np.nanquantile(null, 0.975)),
                "p_one_sided": float(
                    (1 + np.sum(null >= auc)) / (1 + np.isfinite(null).sum())
                ),
                f"boot_{group_name}_lo": lo,
                f"boot_{group_name}_hi": hi,
                "min_detectable_auc_80": min_detectable(null),
            }
    return pd.DataFrame(rows), summ


# ------------------------------------------------------------------------------------------------------ parts


SUMM_COLS = (
    "weight_mean",
    "gain_mean",
    "ref_k3_weight_mean",
    "ref_k3_gain_mean",
    "ref_k1_weight_mean",
    "ref_k1_gain_mean",
    "diff_k3",
    "diff_k1",
)


def run_dev(
    stage="dev",
    traces=R.DEV_TRACES,
    hs=SC.H_ALL,
    seeds=SC.SEEDS,
    n_null=N_NULL,
    info=series_info,
) -> dict:
    td = SC.stage_dir(stage) / "tables"
    td.mkdir(parents=True, exist_ok=True)
    sw, miss = sweep(stage, traces, hs, seeds, info=info)
    sw.to_csv(td / "signal_degradation.csv", index=False)
    cols = [c for c in SUMM_COLS if c in sw.columns]
    tsum = (
        sw.groupby(["trace", "gamma"], as_index=False)[cols].mean()
        if len(sw)
        else pd.DataFrame()
    )
    tsum.to_csv(td / "signal_degradation_trace.csv", index=False)
    units = [
        {"trace": tr, "h": h, "group": tr, "expert": E1, "seeds": seeds}
        for tr in traces
        for h in hs
    ]
    nat, summ = natural(stage, units, n_null, "trace")
    nat.to_csv(td / "signal_natural.csv", index=False)
    out = {
        "registration": "DEVIATIONS_REV1.md D12 (exploratory, no decision rule)",
        "degradation": {
            "missing": miss,
            "by_gamma": sw.groupby("gamma")[cols].mean().to_dict("index")
            if len(sw)
            else {},
            "by_trace_gamma": {
                f"{r['trace']}|{r['gamma']}": {
                    "weight": r["weight_mean"],
                    "gain": r["gain_mean"],
                    "ref_k3_gain": r.get("ref_k3_gain_mean"),
                    "ref_k1_gain": r.get("ref_k1_gain_mean"),
                    "diff_k3": r.get("diff_k3"),
                    "diff_k1": r.get("diff_k1"),
                }
                for r in tsum.to_dict("records")
            },
        },
        "natural": summ,
    }
    SC.write_json(td / "signal_summary.json", out)
    R.progress(
        f"analyze_signal dev: {len(sw)} sweep rows, {summ['n_cells']} natural cells"
    )
    return out


def run_c1(
    test_dir=None,
    out_dir=None,
    pool_file=R.POOL_FILE,
    sel_e2=HERE / "sel_rev1_c1_e2.json",
    hs=(1, 6, 24),
    seeds=(42, 123, 2024),
    n_null=N_NULL,
) -> dict:
    import analyze_c1 as A1

    test_dir = Path(test_dir or A1.TEST_DIR)
    out_dir = Path(out_dir or A1.OUT_DIR)
    A1.require_test_done(test_dir)
    pool = json.loads(Path(pool_file).read_text())["series"]
    e2 = json.loads(Path(sel_e2).read_text())["choices"]
    td = out_dir / "tables"
    td.mkdir(parents=True, exist_ok=True)
    out = {"registration": "DEVIATIONS_REV1.md D12 (exploratory, no decision rule)"}
    frames = []
    for name in ("E1", "E2"):
        units = []
        for s in pool:
            tr = f"ip{int(s['id'])}"
            m = E1 if name == "E1" else e2.get(tr)
            if m is None:
                continue
            units += [
                {
                    "trace": tr,
                    "h": h,
                    "group": int(s["institution"]),
                    "expert": m,
                    "seeds": seeds,
                }
                for h in hs
            ]
        nat, summ = natural(test_dir, units, n_null, "institution")
        nat.insert(0, "expert_set", name)
        frames.append(nat)
        out[name] = summ
    pd.concat(frames, ignore_index=True).to_csv(
        td / "signal_natural_c1.csv", index=False
    )
    SC.write_json(td / "signal_summary_c1.json", out)
    R.progress("analyze_signal c1: written")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--part", choices=("dev", "c1"), required=True)
    a = ap.parse_args(argv)
    if a.part == "dev":
        R.require_stage("dev-test")  # reads development test parts
        run_dev()
    else:
        import analyze_c1 as A1

        A1.require_test_done()  # refuse before the C1 test step has completed
        R.require_stage("test")
        run_c1()
    return 0


if __name__ == "__main__":
    sys.exit(main())
