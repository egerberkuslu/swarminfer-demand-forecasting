"""Analysis of the held-out round R (DEVIATIONS_REV1.md A2, C45): the two primary comparisons, the repair criterion, the
secondary family and the descriptive tables, from the metric rows of the test step of stage_r.py and the tables that
guard_mix.py and live_mix.py write with --stage r (run both first).

    REV1_STAGE=test PYTHONPATH= ../../../../.tsfm-venv/bin/python analyze_r.py

RP1: CHA-S with the online guard G3 against Chronos-Bolt. RP2: the equal-weight ensemble of Chronos-Bolt, Chronos-2 and
TiRex against Chronos-Bolt. Interval: percentile bootstrap over series stratified by family (r_stats.py), two-sided
97.5 per cent, rule of 5.5 with the margin of 1 per cent. Outputs in out/r/tables (primary_r.csv, secondary_holm_r.csv,
tails_r.csv, series_gains_r.csv) and out/r/summary_r.json.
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
import r_stats as RS  # noqa: E402
import rev1_lib as R  # noqa: E402
import stage_common as SC  # noqa: E402

OUT_DIR = R.OUT / "r"
GUARD_COLS = ("B_chas", "B_g1", "B_g2", "B_g3", "B_g13", "G3_vs_chas")
# C45 (f): the secondary family, name -> frame
FAMILY = (
    ("chas_vs_bolt", "E1:B_chas"),
    ("g1_vs_bolt", "E1:B_g1"),
    ("g2_vs_bolt", "E1:B_g2"),
    ("g13_vs_bolt", "E1:B_g13"),
    ("g3_vs_chas", "E1:G3_vs_chas"),
    ("live_vs_equal", "A1:G_equal"),
    ("live_vs_bolt", "A1:B_m3_live"),
    ("chas_chronos2_vs_chronos2", "E2:B_chas"),
)
CHECK_TOL = 1e-8


def per_series(g, cols, hs, family) -> pd.DataFrame:
    """Per series the mean over the horizons of each gain column (NaN if a horizon is missing), with the family (5.3,
    C45 e)."""
    n = g.groupby("series")["h"].nunique()
    m = g.groupby("series")[list(cols)].mean()
    m[n.reindex(m.index) < len(hs)] = np.nan
    m = m.reset_index()
    m["family"] = m["series"].map(family)
    assert m["family"].notna().all()
    return m


def frames(rows, gm, lm, hs, family) -> dict:
    """name -> frame (series, family, G) of every per-series gain of the round: the guards for both expert sets
    (guard_mix), the arms of A1 (live_mix) and the arms and controls of 3.7 against their expert (metric rows).
    """
    F = {}

    def put(prefix, s, cols):
        for c in cols:
            F[f"{prefix}:{c}"] = s[["series", "family"]].assign(G=s[c])

    for es in ("E1", "E2"):
        put(es, per_series(gm[gm["expert"] == es], GUARD_COLS, hs, family), GUARD_COLS)
    cols = [c for c in lm.columns if c not in ("series", "h")]
    put("A1", per_series(lm, cols, hs, family), cols)
    for es in ("E1", "E2"):
        arms = sorted(set(rows.loc[rows["expert"] == es, "arm"]) - {"expert"})
        for arm in arms:
            g = CS.gains(rows, es, arm, hs=hs).rename(columns={"institution": "family"})
            # the pivot of c1_stats.gains lists every series under every stratum; keep the row of its own
            g = g[g["family"] == g["series"].map(family)]
            assert g["series"].is_unique
            F[f"{es}:arm:{arm}"] = g[["series", "family", "G"]].reset_index(drop=True)
    return F


def cross_checks(F) -> dict:
    """The guard module and the stage must agree on the per-series gain of CHA-S without a guard (both expert sets)."""
    out = {}
    for es in ("E1", "E2"):
        a = F[f"{es}:B_chas"].set_index("series")["G"]
        b = F[f"{es}:arm:chas"].set_index("series")["G"].reindex(a.index)
        out[f"chas_{es}_max_abs_diff"] = float((a - b).abs().max())
    return out


def analyze(test_dir=None, out_dir=OUT_DIR, hs=None, family=None, strict=True) -> dict:
    """strict=False only in the dry run of the tests on the tables of stage C1 (a stage seen before A2)."""
    import analyze_c1
    import stage_r as SR

    cfg = SR.default_cfg()
    test_dir = Path(test_dir or SC.stage_dir(cfg["stage_test"]))
    hs = tuple(hs or cfg["hs"])
    st = analyze_c1.require_test_done(test_dir)
    rows = pd.read_csv(test_dir / "metrics_seed.csv")
    ws = pd.read_csv(test_dir / "weights.csv")
    td = Path(out_dir) / "tables"
    gm = pd.read_csv(td / "guard_mix_gains.csv")
    lm = pd.read_csv(td / "live_mix_gains.csv")
    gs = json.loads((td / "guard_mix_summary.json").read_text())
    ls = json.loads((td / "live_mix_summary.json").read_text())
    assert not gs["missing"] and not ls["missing"], "a forecast file is missing"
    assert not strict or (gs["seen_before_A2"] is False and gs["stage"] == "r")
    if family is None:
        family = (
            rows.drop_duplicates("series").set_index("series")["institution"].to_dict()
        )
    F = frames(rows, gm, lm, hs, family)
    chk = cross_checks(F)
    fallbacks = len(st.get("fallbacks_3.9c", []))
    if max(chk.values()) > CHECK_TOL and not fallbacks:
        raise SystemExit(f"analyze_r: guard_mix and the stage disagree on CHA-S: {chk}")

    S = {
        "registration": "DEVIATIONS_REV1.md A2, C45",
        "n_series": int(rows["series"].nunique()),
        "n_families": int(rows["institution"].nunique()),
        "series_per_family": rows.drop_duplicates("series")["institution"]
        .value_counts()
        .to_dict(),
        "test_fallbacks_3.9c": fallbacks,
        "test_arms_set_to_expert_3.9c": st.get("arms_set_to_expert_3.9c"),
        **{f"check.{k}": v for k, v in chk.items()},
    }
    # primary comparisons and the rule applied to CHA-S without a guard (C45 g)
    prim = {
        "RP1": RS.primary(F["E1:B_g3"]),
        "RP2": RS.primary(F["A1:B_m3_equal"]),
        "plain": RS.primary(F["E1:B_chas"]),
    }
    for k, v in prim.items():
        S.update({f"{k}.{x}": y for x, y in v.items()})
    pd.DataFrame([{"comparison": k, **v} for k, v in prim.items()]).to_csv(
        td / "primary_r.csv", index=False
    )
    # tails of every arm
    tails = pd.DataFrame(
        [
            {"frame": k, "mean": float(RS.finite(g)["G"].mean()), **RS.tail(g["G"])}
            for k, g in F.items()
        ]
    )
    tails.to_csv(td / "tails_r.csv", index=False)
    for r in tails.to_dict("records"):
        S.update(
            {
                f"tail.{r['frame']}.{x}": r[x]
                for x in ("mean", "p05", "min", "share_below_floor", "n")
            }
        )
    # repair criterion
    e1 = gs["by_expert"]["E1"]
    ctrl = e1["control"]
    rep = RS.repair(
        prim["RP1"],
        RS.tail(F["E1:B_g3"]["G"]),
        ctrl["g3"]["p5_over_series"]["p95"],
        prim["plain"],
        RS.tail(F["E1:B_chas"]["G"]),
    )
    S.update({f"repair.{k}": v for k, v in rep.items()})
    for es, e in gs["by_expert"].items():
        S[f"guard.{es}.share_cells_weight_positive"] = e["share_cells_weight_positive"]
        S.update({f"guard.{es}.share_off.{k}": v for k, v in e["share_off"].items()})
        for c, v in e["control"].items():
            for stat, d in v.items():
                S.update(
                    {f"guard.{es}.control.{c}.{stat}.{q}": x for q, x in d.items()}
                )
        S.update({f"guard.{es}.worst_cell.{k}": v for k, v in e["worst_cell"].items()})
        S.update(
            {
                f"guard.{es}.mean_over_cells.{k}": v
                for k, v in e["mean_over_cells"].items()
            }
        )
    # secondary family (C45 e, f)
    fam = RS.holm_family(
        [
            {"name": n, "frame": f, **RS.interval(F[f], RS.LEVEL_SECONDARY)}
            for n, f in FAMILY
        ]
    )
    fam.to_csv(td / "secondary_holm_r.csv", index=False)
    for r in fam.to_dict("records"):
        S.update(
            {
                f"sec.{r['name']}.{k}": r[k]
                for k in (
                    "mean",
                    "lo",
                    "hi",
                    "p",
                    "p_holm",
                    "significant_favour",
                    "significant_against",
                )
            }
        )
    # the check of 5.6 on the test part (not a gate, reported), weights
    c56 = SR.checks_56_r(rows, ws, hs)
    for es in ("E1", "E2"):
        S.update(
            {
                f"check56_test.{es}.K4.{k}": v
                for k, v in c56[es]["K4"].items()
                if k != "interval"
            }
        )
        w = ws[ws["expert"] == es]["chas"]
        S[f"w.{es}.median"] = float(w.median())
        S[f"w.{es}.share_nonzero"] = float((w > 0).mean())
    S["check56_test.verdict"] = c56["verdict"]
    S.update({f"a1.mean_over_cells.{k}": v for k, v in ls["mean_over_cells"].items()})
    wide = pd.DataFrame({"series": sorted(family)})
    wide["family"] = wide["series"].map(family)
    for k, g in F.items():
        wide[k] = wide["series"].map(g.set_index("series")["G"])
    wide.to_csv(td / "series_gains_r.csv", index=False)
    SC.write_json(Path(out_dir) / "summary_r.json", S)
    R.progress(
        f"analyze_r: RP1 {S['RP1.decision']} ({S['RP1.mean']:.2f} [{S['RP1.lo']:.2f}, {S['RP1.hi']:.2f}]), "
        f"RP2 {S['RP2.decision']} ({S['RP2.mean']:.2f} [{S['RP2.lo']:.2f}, {S['RP2.hi']:.2f}]), "
        f"repair: {S['repair.verdict']}; tables in {td}"
    )
    return S


def main(argv=None) -> int:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)
    R.require_stage("test")
    analyze()
    return 0


if __name__ == "__main__":
    sys.exit(main())
