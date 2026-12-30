"""Analysis of stage C1 after the test step (REPAIR_PREREG_REV1.md sections 4, 5.3 to 5.7; rules 3.8, 3.9 b, d, e;
DEVIATIONS_REV1.md D1, C12, C29).

Reads out/c1/test/metrics_seed.csv and weights.csv (written by stage_c1.py test) and writes out/c1/tables/*.csv and one
out/c1/summary_c1.json that holds every number a paper would quote, each under a short flat key:

  P1, P2          estimand of 5.3 (mean over series of the mean gain over h = 1, 6, 24, scaled RMSE, 3.8), the 97.5 %
                  CR2 interval of 5.4 (institutions as clusters, Student t with N^2 / sum n_g^2 df), its p-value, the
                  decision of 5.5 with delta = 1 per cent and the smallest delta with L > -delta and U < delta
  sec.*           the Holm family of 5.7 (95 % CR2 intervals, two-sided p, Holm at 0.05): CHA-S against the simple
                  average, selection, least squares, Hedge, K1 and K2 for E1 and for E2; CHA-S with E2 against the
                  ensemble of Chronos-Bolt, Chronos-2 and TiRex; rolling against fixed weight for E1 and for E2
  attr.*          the attribution rule of 5.7 for P1 and P2, with its verdict
  end.*           secondary endpoints (MASE, sMAPE, peak error), CHA-S against its expert
  sens.*          sensitivities of 5.4 (institution-cluster percentile bootstrap, 10,000 resamples, seed 20261207;
                  series bootstrap stratified by institution; institution-weighted mean; each horizon alone)
  check56test.*   the second check of 5.6 on test, made on control K4 (D10; a lower bound above 0 makes every result
                  of C1 descriptive), with the K3 quantities next to it as the gain of shrinking toward the train mean
  w.*, q.*, cost.* descriptives of section 4 that apply to C1: interval of the weight (block bootstrap over the val-B
                  windows, D1), chosen weight against the weight best on test, pinball loss and coverage at the 0.9
                  quantile with the provisioning replay (C29), fit time and latency

Refuses to run before the test step has finished (out/c1/test/test_status.json with complete = true).
  REV1_STAGE=test PYTHONPATH= ../../../../.tsfm-venv/bin/python analyze_c1.py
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
import c1_stats as CS  # noqa: E402
import rev1_lib as R  # noqa: E402
import stage_common as SC  # noqa: E402

TEST_DIR = R.OUT / "c1" / "test"
VALB_DIR = R.OUT / "c1" / "valb"
OUT_DIR = R.OUT / "c1"


def require_test_done(test_dir=TEST_DIR) -> dict:
    """Refuse unless the test step wrote its status file with complete = true and its metric rows."""
    f = Path(test_dir) / "test_status.json"
    if not f.exists():
        raise SystemExit(
            f"analyze_c1: the test step of C1 has not finished ({f} missing)"
        )
    st = json.loads(f.read_text())
    if not st.get("complete") or not (Path(test_dir) / "metrics_seed.csv").exists():
        raise SystemExit(
            "analyze_c1: the test step of C1 did not complete (see test_status.json)"
        )
    return st


def _flat(prefix, d, keys) -> dict:
    return {f"{prefix}.{k}": d[k] for k in keys if k in d}


def comparisons(rows, hs) -> tuple[dict, pd.DataFrame, pd.DataFrame, dict]:
    """5.4, 5.5 (P1, P2), 5.7 (family, attribution). Returns summary keys, the family table, the per-series gains and the
    gain frames by name."""
    S, G = {}, {}
    for name, e in (("P1", "E1"), ("P2", "E2")):
        g = CS.gains(rows, e, "chas", hs=hs)
        G[name] = g
        pr = CS.primary(g)
        S.update(
            _flat(
                name,
                pr,
                (
                    "mean",
                    "se",
                    "df",
                    "lo",
                    "hi",
                    "p",
                    "n",
                    "clusters",
                    "decision",
                    "delta",
                    "delta_min",
                ),
            )
        )
        S[f"{name}.n_dropped_nonfinite"] = int(len(g) - len(CS.finite(g)))
    fam = []
    for spec in CS.secondary_specs():
        g = CS.gains(rows, spec["expert"], spec["arm"], ref=spec["ref"], hs=hs)
        G[spec["name"]] = g
        ci = CS.interval(g, CS.LEVEL_SECONDARY)
        fam.append(
            {
                **spec,
                **{
                    k: ci[k]
                    for k in ("mean", "se", "df", "lo", "hi", "p", "n", "clusters")
                },
            }
        )
    fam = CS.holm_family(fam)
    for r in fam.to_dict("records"):
        S.update(
            {
                f"sec.{r['name']}.{k}": r[k]
                for k in ("mean", "lo", "hi", "p", "p_holm", "significant_favour")
            }
        )
    for name, e in (("P1", "E1"), ("P2", "E2")):
        k = {
            x: fam[fam["name"] == f"{e}:chas_vs_{x}"].iloc[0].to_dict()
            for x in ("K1", "K2")
        }
        a = CS.attribution(S[f"{name}.decision"], k["K1"], k["K2"])
        S[f"attr.{name}.applies"] = a["applies"]
        S[f"attr.{name}.beats_K1"], S[f"attr.{name}.beats_K2"] = (
            a["beats"]["K1"],
            a["beats"]["K2"],
        )
        S[f"attr.{name}.attributed_to_decomposition"] = a["attributed_to_decomposition"]
        S[f"attr.{name}.verdict"] = a["verdict"]
    sg = []
    for name in ("P1", "P2"):
        g = G[name].copy()
        g.insert(0, "comparison", name)
        sg.append(g)
    return S, fam, pd.concat(sg, ignore_index=True), G


def endpoints(rows, hs) -> tuple[dict, pd.DataFrame]:
    """5.7 secondary endpoints: MASE, sMAPE and peak error of CHA-S against its expert (97.5 % CR2 like the primary)."""
    S, out = {}, []
    for name, e in (("P1", "E1"), ("P2", "E2")):
        for m in ("mase", "smape", "peak_rmse", "daily_peak_rmse"):
            g = CS.gains(rows, e, "chas", metric=m, hs=hs)
            gf = CS.finite(g)
            if len(gf) < 2 or len(set(gf["institution"])) < 2:
                continue
            ci = CS.interval(gf, CS.LEVEL_PRIMARY)
            rec = {
                "comparison": name,
                "metric": m,
                **{k: ci[k] for k in ("mean", "lo", "hi", "p", "n")},
                "n_left_out": int(
                    len(g) - len(gf)
                ),  # C36: e.g. no target above the peak threshold
            }
            out.append(rec)
            S.update(
                {
                    f"end.{name}.{m}.{k}": rec[k]
                    for k in ("mean", "lo", "hi", "p", "n", "n_left_out")
                }
            )
    pk = (
        rows[rows["arm"].isin(["expert", "chas"])]
        .groupby(["expert", "arm"])["peak_share_under"]
        .mean()
    )
    for (e, a), v in pk.items():
        S[f"end.{e}.{a}.peak_share_under"] = float(v)
    return S, pd.DataFrame(out)


def sensitivity_table(G, hs) -> tuple[dict, pd.DataFrame]:
    S, out = {}, []
    for name in ("P1", "P2"):
        s = CS.sensitivities(G[name], hs)
        for k, v in s.items():
            rec = {
                "comparison": name,
                "sensitivity": k,
                **{x: v.get(x) for x in ("mean", "lo", "hi", "decision", "delta_min")},
            }
            out.append(rec)
            S.update(
                {
                    f"sens.{name}.{k}.{x}": rec[x]
                    for x in ("mean", "lo", "hi", "decision")
                    if rec[x] is not None
                }
            )
    return S, pd.DataFrame(out)


def check_test(rows, ws, hs) -> tuple[dict, pd.DataFrame]:
    """5.6 second check on test with D10, per expert set: the verdict on K4 (a lower bound above 0 makes every result of
    C1 descriptive); the same quantities of K3 next to it, read as the gain of shrinking the expert toward the train
    mean (no verdict)."""
    c = CS.checks_56(rows, ws, hs)
    S, out = {}, []
    keys = ("mean", "lo", "hi", "p", "median_weight", "verdict")
    for e in ("E1", "E2"):
        for label, d in c[e].items():
            rec = {"expert": e, "control": label, **{k: d.get(k) for k in keys}}
            if label == "K4":
                rec["descriptive_flag"] = bool(d.get("lo", 0) > 0)
            out.append(rec)
            name = "K4" if label == "K4" else "K3shrink"
            S.update(
                {
                    f"check56test.{e}.{name}.{k}": rec[k]
                    for k in keys
                    if rec.get(k) is not None
                }
            )
            if label == "K4":
                S[f"check56test.{e}.K4.descriptive_flag"] = rec["descriptive_flag"]
    S["check56test.verdict_K4"] = c["verdict"]
    S["check56test.all_results_descriptive"] = any(
        r.get("descriptive_flag") for r in out
    )
    return S, pd.DataFrame(out)


def weight_descriptives(ws) -> tuple[dict, pd.DataFrame]:
    """Section 4 on C1: the weight, its block-bootstrap interval over the val-B windows and the weight best on test."""
    S = {}
    for e, g in ws.groupby("expert"):
        S[f"w.{e}.median"] = float(g["chas"].median())
        S[f"w.{e}.share_nonzero"] = float(np.mean(g["chas"] > 0))
        S[f"w.{e}.share_gain_expected"] = float(
            np.mean(g["gain_expected"].astype(bool))
        )
        S[f"w.{e}.median_best_test"] = float(g["best_alpha_test"].median())
        if "w_hi_b24" in g:
            S[f"w.{e}.median_interval_width_b24"] = float(
                (g["w_hi_b24"] - g["w_lo_b24"]).median()
            )
    cols = [
        c
        for c in ws.columns
        if c
        in (
            "series",
            "institution",
            "expert",
            "expert_model",
            "h",
            "seed",
            "chas",
            "chas_alpha_star",
            "grid_check",
            "w_lo_b24",
            "w_hi_b24",
            "w_lo_bh",
            "w_hi_bh",
            "w_lo_b2h",
            "w_hi_b2h",
            "best_alpha_star_test",
            "best_alpha_test",
            "gain_expected",
            "K1",
            "K2",
            "K3",
            "selection",
        )
    ]
    return S, ws[cols]


def quantile_descriptives(rows) -> tuple[dict, pd.DataFrame]:
    """Section 4, C29: pinball loss and coverage at the 0.9 quantile and the provisioning replay, expert against CHA-S
    (seed means per series and horizon, then the mean over them)."""
    qc = [
        "pinball_q90",
        "coverage_q90",
        "under_share",
        "mean_shortfall",
        "mean_excess",
        "under_hours",
        "over_hours",
        "n_points",
    ]
    if (
        "pinball_q90" not in rows.columns
    ):  # no model with quantiles (tests with stand-in models)
        return {}, pd.DataFrame(columns=["series", "expert", "h", "arm", *qc])
    q = rows[rows["arm"].isin(["expert", "chas"])].dropna(subset=["pinball_q90"])
    t = q.groupby(["series", "expert", "h", "arm"], as_index=False)[qc].mean()
    S = {}
    for (e, a), g in t.groupby(["expert", "arm"]):
        for c in (
            "pinball_q90",
            "coverage_q90",
            "under_share",
            "mean_shortfall",
            "mean_excess",
        ):
            S[f"q.{e}.{a}.{c}"] = float(g[c].mean())
        S[f"q.{e}.{a}.under_hours"] = float(g["under_hours"].sum())
        S[f"q.{e}.{a}.over_hours"] = float(g["over_hours"].sum())
    return S, t


def cost(stages) -> tuple[dict, pd.DataFrame]:
    """Section 4: fit time and latency per model from the sidecars of every forecast file."""
    import analyze_dev as A

    out = []
    for st in stages:
        c = A.cost_table(st)
        if len(c):
            c.insert(0, "stage", str(st))
            out.append(c)
    df = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
    S = {}
    for r in df.to_dict("records"):
        S[f"cost.{r['stage'].split('/')[-1]}.{r['model']}.fit_s"] = r[
            "fit_seconds_mean"
        ]
        S[f"cost.{r['stage'].split('/')[-1]}.{r['model']}.latency_ms"] = r[
            "latency_ms_per_window_mean"
        ]
    return S, df


def arms_table(rows, hs) -> pd.DataFrame:
    """Every arm against its expert (mean gain, 95 % CR2), descriptive."""
    out = []
    for e in sorted(set(rows["expert"])):
        for a in sorted(set(rows[rows["expert"] == e]["arm"]) - {"expert"}):
            g = CS.finite(CS.gains(rows, e, a, hs=hs))
            if len(g) < 2 or len(set(g["institution"])) < 2:
                continue
            ci = CS.interval(g, CS.LEVEL_SECONDARY)
            out.append(
                {
                    "expert": e,
                    "arm": a,
                    **{k: ci[k] for k in ("mean", "lo", "hi", "p", "n")},
                }
            )
    return pd.DataFrame(out)


def analyze(
    test_dir=TEST_DIR, out_dir=OUT_DIR, stages=("c1/valb", "c1/test"), hs=CS.H_C1
) -> dict:
    st = require_test_done(test_dir)
    rows = pd.read_csv(Path(test_dir) / "metrics_seed.csv")
    ws = pd.read_csv(Path(test_dir) / "weights.csv")
    assert len(rows) and {
        "series",
        "institution",
        "expert",
        "h",
        "seed",
        "arm",
        "rmse",
    } <= set(rows.columns)
    td = Path(out_dir) / "tables"
    td.mkdir(parents=True, exist_ok=True)
    S = {
        "registration": "REPAIR_PREREG_REV1.md 5.3 to 5.7, section 4",
        "n_series": int(rows["series"].nunique()),
        "n_institutions": int(rows["institution"].nunique()),
        "test_fallbacks_3.9c": len(st.get("fallbacks_3.9c", [])),
        "test_arms_set_to_expert_3.9c": st.get("arms_set_to_expert_3.9c"),
        "e2_counts": rows[rows["expert"] == "E2"]
        .drop_duplicates("series")["expert_model"]
        .value_counts()
        .to_dict(),
    }
    s, fam, sg, G = comparisons(rows, hs)
    S.update(s)
    fam.to_csv(td / "secondary_holm.csv", index=False)
    sg.to_csv(td / "series_gains.csv", index=False)
    pd.DataFrame(
        [
            {
                "comparison": k,
                **{
                    x: S[f"{k}.{x}"]
                    for x in (
                        "mean",
                        "se",
                        "df",
                        "lo",
                        "hi",
                        "p",
                        "n",
                        "clusters",
                        "decision",
                        "delta_min",
                    )
                },
            }
            for k in ("P1", "P2")
        ]
    ).to_csv(td / "primary.csv", index=False)
    for fn, name in ((endpoints, "endpoints.csv"), (check_test, "check56_test.csv")):
        s, t = fn(rows, ws, hs) if fn is check_test else fn(rows, hs)
        S.update(s)
        t.to_csv(td / name, index=False)
    s, t = sensitivity_table(G, hs)
    S.update(s)
    t.to_csv(td / "sensitivities.csv", index=False)
    s, t = weight_descriptives(ws)
    S.update(s)
    t.to_csv(td / "weights_c1.csv", index=False)
    s, t = quantile_descriptives(rows)
    S.update(s)
    t.to_csv(td / "quantiles.csv", index=False)
    s, t = cost(stages)
    S.update(s)
    t.to_csv(td / "cost.csv", index=False)
    arms_table(rows, hs).to_csv(td / "arms_vs_expert.csv", index=False)
    SC.write_json(Path(out_dir) / "summary_c1.json", S)
    R.progress(
        f"analyze_c1: P1 {S['P1.decision']}, P2 {S['P2.decision']}; tables in {td}"
    )
    return S


def main(argv=None) -> int:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)
    require_test_done()  # before any gate: refuse early without test outputs
    R.require_stage("test")  # reads test results: commit gate of section 7
    analyze()
    return 0


if __name__ == "__main__":
    sys.exit(main())
