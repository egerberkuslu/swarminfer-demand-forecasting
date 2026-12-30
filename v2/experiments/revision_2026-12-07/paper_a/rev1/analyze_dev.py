"""Tables of stage D (REPAIR_PREREG_REV1.md section 4; rules 3.8, 3.9 b, 3.9 d, 3.9 f with DEVIATIONS_REV1 D1).

From the saved forecasts of dev-test (or of the smoke test, where weights are fitted on the first half of val-B and
everything is scored on the second half) it writes CSV and JSON files under out/<stage>/tables/:

  metrics_seed.csv, metrics_cells.csv   per file and per cell (seed mean, rule 3.8): scaled RMSE, MASE, sMAPE, peak error
  rmse_models.csv                       scaled RMSE of every model per cell with the seed SD (sample SD over seeds)
  rank_chas.csv                         rank of CHA-S among the benchmark models per cell (29 on GEANT, TTM not run, D9)
  gain_chas.csv, gain_chas_nonzero.csv  G = 100 (R_expert - R_chas) / R_expert per cell, moving-block bootstrap interval
                                        over the scored windows (block 24, sensitivities h and 2h, D1), the smallest
                                        equivalence margin max(-L, U), and the same on the cells whose weight is not 0
  weights.csv                           weight per cell and seed, its block-bootstrap interval over the fit windows, the
                                        weight that would have been best on the scored rows, and whether 0 < a < 2 a*
  arms_vs_expert.csv                    every arm and control of 3.7 against the expert (RMSE and G)
  peak.csv                              peak error (3.9 b) per model and cell
  quantiles.csv                         pinball loss and coverage at the 0.9 quantile and the provisioning replay
  cost.csv                              fit time, latency per window and memory per model
  window_share.csv                      share of windows removed by the rule of 512 past points and by the rule applied
                                        (168 on GEANT, D6), per series, part and horizon (D7)
  missing.json                          every expected forecast or arm that is absent, with the errors written by jobs
It runs on any partial set of results and lists what is missing.

  REV1_STAGE=dev-test PYTHONPATH= ../../../../.tsfm-venv/bin/python analyze_dev.py --stage dev
  REV1_STAGE=smoke    PYTHONPATH= ../../../../.tsfm-venv/bin/python analyze_dev.py --stage smoke
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rev1_lib as R  # noqa: E402
import stage_common as SC  # noqa: E402

RUN_MODELS = SC.STAT + SC.DEEP + SC.FM_RUN
CONF = {
    "dev": dict(
        mode="test",
        traces=R.DEV_TRACES,
        hs=SC.H_ALL,
        dec_models=("dec",),
        dec_seeds=SC.SEEDS,
        model_seeds=None,
        mask=None,
        gate="dev-test",
    ),
    "smoke": dict(
        mode="valb-half",
        traces=("cesnet",),  # set by smoke.py / --trace
        hs=(6,),
        dec_models=("dec-V1", "dec-V2", "dec-V3"),
        dec_seeds=(42,),
        model_seeds=(42,),
        mask="valb",
        gate="smoke",
    ),
}
BLOCK_MAIN = 24  # D1
N_BOOT = 10000
LEVEL = 0.95


def collect(stage: str):
    """Metrics of every existing forecast file and of every arm, per seed. Returns (DataFrame, arms dict, missing)."""
    c = CONF[stage]
    rows, arms, missing = [], {}, []
    for tr in c["traces"]:
        series, parts, info, index = SC.load_series(tr, c["mask"])
        ctx = dict(series=series, parts=parts, info=info, index=index)
        for h in c["hs"]:
            for model in [
                m for m in RUN_MODELS if SC.runs_on(tr, m)
            ]:  # D9: TTM not on GEANT
                for s in c["model_seeds"] or SC.seeds_of(model):
                    r = SC.eval_rows(stage, c["mode"], tr, model, h, s)
                    if r is None:
                        missing.append(f"forecast {tr} {model} h{h} s{s}")
                        continue
                    row = {"trace": tr, "h": h, "model": model, "dec": "", "seed": s}
                    row.update(SC.file_metrics(r["y"], r["p"], t=r["t"], **ctx))
                    if r["q"] is not None:
                        row.update(SC.quantile_metrics(r["y"], r["q"]))
                    rows.append(row)
            for dm in c["dec_models"]:
                for s in c["dec_seeds"]:
                    try:
                        a = SC.mixture_arms(
                            stage,
                            tr,
                            h,
                            s,
                            dec=dm,
                            mode=c["mode"],
                            mask_after=c["mask"],
                        )
                    except (FileNotFoundError, ValueError) as e:
                        missing.append(f"arms {tr} {dm} h{h} s{s}: {e}")
                        continue
                    missing += [
                        f"arm input {tr} {dm} h{h} s{s} {m}" for m in a["missing"]
                    ]
                    arms[(tr, h, dm, s)] = a
                    for k, p in a["fc"].items():
                        name = k if k in ("chas", "cha_l", "cha_lr") else f"arm:{k}"
                        row = {"trace": tr, "h": h, "model": name, "dec": dm, "seed": s}
                        row.update(SC.file_metrics(a["y"], p, t=a["t"], **ctx))
                        if k == "chas" and a["q_chas"] is not None:
                            row.update(SC.quantile_metrics(a["y"], a["q_chas"]))
                        rows.append(row)
    return pd.DataFrame(rows), arms, missing


def cell_means(m: pd.DataFrame) -> pd.DataFrame:
    """Rule 3.8: every metric is computed per seed and then averaged over the seeds; rmse_sd is the sample SD over seeds."""
    if m.empty:
        return m
    keys = ["trace", "h", "model", "dec"]
    num = [c for c in m.columns if c not in keys + ["seed"]]
    g = m.groupby(keys, sort=False)
    out = g[num].mean().reset_index()
    out["rmse_sd"] = g["rmse"].std(ddof=1).values
    out["n_seeds"] = g["seed"].nunique().values
    return out


# ------------------------------------------------------------------------------------------------------- bootstrap


def _per_window_sse(y, p):
    m = np.isfinite(y)
    return np.where(m, (p - np.where(m, y, 0)) ** 2, 0).sum(1), m.sum(1)


def gain_rows(arm_list):
    """(n, 2 + S) rows per scored window: observed count, SSE of the expert, SSE of CHA-S for each seed."""
    t0 = arm_list[0]["t"]
    cols = []
    for a in arm_list:
        assert np.array_equal(a["t"], t0), "seeds scored on different windows"
    se_e, cnt = _per_window_sse(arm_list[0]["y"], arm_list[0]["fc"]["expert"])
    cols = [cnt, se_e] + [_per_window_sse(a["y"], a["fc"]["chas"])[0] for a in arm_list]
    return np.column_stack(cols).astype(np.float64)


def gain_stat(rows) -> float:
    """G = 100 (R_expert - mean over seeds of R_chas) / R_expert, R the scaled RMSE over the rows (rule 3.8)."""
    n = rows[:, 0].sum()
    re = np.sqrt(rows[:, 1].sum() / n)
    rm = np.mean(np.sqrt(rows[:, 2:].sum(0) / n))
    return float(100 * (re - rm) / re)


def weight_rows(y, dec, fm):
    """(n, 2) rows per fit window: sum of e_fm (dec - fm) and sum of (dec - fm)^2 over the observed cells."""
    m = np.isfinite(y)
    ef = np.where(m, fm - np.where(m, y, 0), 0)
    df = np.where(m, dec - fm, 0)
    return np.column_stack([(ef * df).sum(1), (df * df).sum(1)])


def weight_stat(rows) -> float:
    """The clipped closed-form weight of 3.6 from the per-window sums (0 if the denominator is at most 1e-12)."""
    d = rows[:, 1].sum()
    return 0.0 if d <= R.DENOM_MIN else float(np.clip(-rows[:, 0].sum() / d, 0, 1))


def blocks(h) -> dict:
    return {"b24": BLOCK_MAIN, "bh": int(h), "b2h": int(2 * h)}


# ---------------------------------------------------------------------------------------------------------- tables


def tables(stage: str) -> dict:
    c = CONF[stage]
    td = SC.stage_dir(stage) / "tables"
    td.mkdir(parents=True, exist_ok=True)
    window_share(stage).to_csv(td / "window_share.csv", index=False)  # D7
    m_seed, arms, missing = collect(stage)
    errors = sorted(p.name for p in (SC.stage_dir(stage) / "errors").glob("*.txt"))
    written = []

    def save(df, name):
        df.to_csv(td / name, index=False)
        written.append(name)

    if m_seed.empty:
        SC.write_json(
            td / "missing.json",
            {
                "missing": missing,
                "job_errors": errors,
                "note": "no forecast file found",
            },
        )
        print(f"analyze_dev {stage}: no results yet; {len(missing)} missing")
        return {"written": [], "missing": len(missing)}
    cells = cell_means(m_seed)
    save(m_seed, "metrics_seed.csv")
    save(cells, "metrics_cells.csv")
    bench = cells[
        (cells["dec"] == "") | cells["model"].isin(["chas", "cha_l", "cha_lr"])
    ]
    save(
        bench[
            ["trace", "h", "model", "dec", "rmse", "rmse_sd", "n_seeds", "n_windows"]
        ],
        "rmse_models.csv",
    )

    # rank of CHA-S per cell (one ranking per decomposition model name)
    rk = []
    base = cells[cells["dec"] == ""]
    mix = cells[cells["model"].isin(["chas", "cha_l", "cha_lr"])]
    for (tr, h, dm), g in mix.groupby(["trace", "h", "dec"]):
        if not (g["model"] == "chas").any():
            continue
        pool = pd.concat([base[(base["trace"] == tr) & (base["h"] == h)], g])
        r = pool["rmse"].rank(method="min")
        rk.append(
            {
                "trace": tr,
                "h": h,
                "dec": dm,
                "rank_chas": int(r[pool["model"] == "chas"].iloc[0]),
                "n_models": len(pool),
                "n_models_registered": len(SC.BENCHMARK)
                - sum(t == tr for t, _ in SC.NOT_RUN),
                "note": "; ".join(
                    f"{m} not run ({w})" for (t, m), w in SC.NOT_RUN.items() if t == tr
                ),
            }
        )
    save(pd.DataFrame(rk), "rank_chas.csv")

    # G, weights, arms per cell
    gain, wrows, arm_tab = [], [], []
    for tr in c["traces"]:
        for h in c["hs"]:
            for dm in c["dec_models"]:
                al = [arms[k] for k in sorted(arms) if k[:3] == (tr, h, dm)]
                if not al:
                    continue
                rows = gain_rows(al)
                g = {
                    "trace": tr,
                    "h": h,
                    "dec": dm,
                    "n_seeds": len(al),
                    "n_windows": len(rows),
                    "G": gain_stat(rows),
                }
                n = rows[:, 0].sum()
                g["R_expert"] = float(np.sqrt(rows[:, 1].sum() / n))
                g["R_chas"] = float(np.mean(np.sqrt(rows[:, 2:].sum(0) / n)))
                for bk, b in blocks(h).items():
                    lo, hi = R.block_bootstrap(
                        rows, gain_stat, b, n=N_BOOT, level=LEVEL
                    )
                    g[f"lo_{bk}"], g[f"hi_{bk}"] = lo, hi
                g["eq_margin_b24"] = R.equivalence_margin(g["lo_b24"], g["hi_b24"])
                ws = [a["weights"]["chas"] for a in al]
                g["weight_mean"], g["weight_nonzero_seeds"] = float(np.mean(ws)), int(
                    np.sum(np.array(ws) > 0)
                )
                gain.append(g)
                for k, a in zip([k for k in sorted(arms) if k[:3] == (tr, h, dm)], al):
                    wr = weight_rows(a["y_fit"], a["dec_fit"], a["fm_fit"])
                    best = R.closed_form_weight(
                        a["y"], a["fc"]["dec"], a["fc"]["expert"]
                    )
                    w = {
                        "trace": tr,
                        "h": h,
                        "dec": dm,
                        "seed": k[3],
                        "weight": a["weights"]["chas"],
                        "alpha_star": a["weights"]["chas_alpha_star"],
                        "grid_check": a["weights"]["grid_check"],
                        "weight_from_rows": weight_stat(wr),
                    }
                    for bk, b in blocks(h).items():
                        w[f"lo_{bk}"], w[f"hi_{bk}"] = R.block_bootstrap(
                            wr, weight_stat, b, n=N_BOOT, level=LEVEL
                        )
                    w["best_alpha_star_eval"], w["best_alpha_eval"] = (
                        best["alpha_star"],
                        best["alpha"],
                    )
                    s_ = best["alpha_star"]
                    w["gain_expected"] = bool(
                        np.isfinite(s_) and 0 < w["weight"] < 2 * s_
                    )
                    w["K1"], w["K2"], w["K3"] = (
                        a["weights"].get(x) for x in ("K1", "K2", "K3")
                    )
                    wrows.append(w)
                arm_names = sorted(set().union(*[a["fc"] for a in al]))
                re = g["R_expert"]
                for an in arm_names:
                    per = [
                        R.scaled_rmse(a["y"], a["fc"][an]) for a in al if an in a["fc"]
                    ]
                    arm_tab.append(
                        {
                            "trace": tr,
                            "h": h,
                            "dec": dm,
                            "arm": an,
                            "rmse": float(np.mean(per)),
                            "n_seeds": len(per),
                            "G_vs_expert": float(100 * (re - np.mean(per)) / re),
                        }
                    )
    gdf = pd.DataFrame(gain)
    save(gdf, "gain_chas.csv")
    if not gdf.empty:
        nz = gdf[gdf["weight_nonzero_seeds"] > 0]
        save(nz, "gain_chas_nonzero.csv")
        SC.write_json(
            td / "gain_summary.json",
            {
                "cells": len(gdf),
                "cells_weight_nonzero": len(nz),
                "mean_G_all": gdf["G"].mean(),
                "mean_G_nonzero": nz["G"].mean() if len(nz) else None,
                "bootstrap": {
                    "blocks": "24 main, h and 2h sensitivities (D1)",
                    "n": N_BOOT,
                    "level": LEVEL,
                },
            },
        )
    save(pd.DataFrame(wrows), "weights.csv")
    save(pd.DataFrame(arm_tab), "arms_vs_expert.csv")
    pk = [
        "trace",
        "h",
        "model",
        "dec",
        "peak_rmse",
        "peak_n",
        "peak_share_under",
        "daily_peak_rmse",
    ]
    save(bench[[x for x in pk if x in bench.columns]], "peak.csv")
    qc = [
        x
        for x in cells.columns
        if x
        in (
            "pinball_q90",
            "pinball_mean",
            "coverage_q90",
            "under_hours",
            "over_hours",
            "n_points",
            "under_share",
            "mean_shortfall",
            "mean_excess",
        )
    ]
    if qc:
        save(
            bench.dropna(subset=["pinball_q90"])[["trace", "h", "model", "dec"] + qc],
            "quantiles.csv",
        )
    save(cost_table(stage), "cost.csv")
    SC.write_json(
        td / "missing.json",
        {"n_missing": len(missing), "missing": missing, "job_errors": errors},
    )
    print(
        f"analyze_dev {stage}: wrote {written}; {len(missing)} missing items (see tables/missing.json)"
    )
    return {"written": written, "missing": len(missing)}


def window_share(stage) -> pd.DataFrame:
    """3.3, D6, D7: per series, part and horizon the windows whose targets lie in the part (any past), those kept by the
    rule of 512 gap-free past points, those kept by the rule applied (168 on GEANT), and the shares removed. Counted from
    the missingness pattern of the series only."""
    c = CONF[stage]
    rows = []
    for tr in c["traces"]:
        series, parts, _, _ = SC.load_series(tr, c["mask"])
        for part in [
            p for p in ("vala", "valb", "test") if p in SC.allowed_parts(c["mask"])
        ]:
            for h in c["hs"]:
                n = {
                    k: len(R.window_ends(parts, part, h, v, series=series))
                    for k, v in (
                        ("all", 1),
                        ("rule512", SC.NEED),
                        ("applied", SC.need_for(tr)),
                    )
                }
                rows.append(
                    {
                        "trace": tr,
                        "part": part,
                        "h": h,
                        "need_applied": SC.need_for(tr),
                        "n_all": n["all"],
                        "n_rule512": n["rule512"],
                        "n_applied": n["applied"],
                        "share_removed_rule512": 1 - n["rule512"] / n["all"],
                        "share_removed_applied": 1 - n["applied"] / n["all"],
                    }
                )
    return pd.DataFrame(rows)


def cost_table(stage) -> pd.DataFrame:
    """Section 4: fit time, latency and memory per model from the sidecars of every forecast file of the stage."""
    rows = []
    for f in SC.stage_dir(stage).glob("*/*__*__h*__s*.json"):
        d = json.loads(f.read_text())
        if d.get("part") not in ("valb", "test", "vala") or not d.get("n_windows"):
            continue
        rows.append(
            {
                k: d.get(k)
                for k in (
                    "series",
                    "model",
                    "h",
                    "seed",
                    "part",
                    "fit_seconds",
                    "predict_seconds",
                    "latency_ms_per_window",
                    "rss_peak_mb_worker",
                    "gpu_peak_mb",
                    "n_windows",
                )
            }
        )
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    g = df.groupby("model")
    return pd.DataFrame(
        {
            "fit_seconds_mean": g["fit_seconds"].mean(),
            "latency_ms_per_window_mean": g["latency_ms_per_window"].mean(),
            "rss_peak_mb_max": g["rss_peak_mb_worker"].max(),
            "gpu_peak_mb_max": g["gpu_peak_mb"].max(),
            "n_files": g.size(),
        }
    ).reset_index()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage", choices=sorted(CONF), default="dev")
    ap.add_argument("--trace", default="cesnet", help="smoke cell (stage smoke only)")
    a = ap.parse_args(argv)
    if a.stage == "smoke":
        CONF["smoke"]["traces"] = (a.trace,)
    R.require_stage(
        CONF[a.stage]["gate"]
    )  # dev tables read development test parts: dev-test gate
    tables(a.stage)
    return 0


if __name__ == "__main__":
    sys.exit(main())
