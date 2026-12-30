"""Addition A2 of DEVIATIONS_REV1.md: guards for the weight of CHA-S and their random controls, computed from the saved
forecasts of a stage. Descriptive: no outcome label, outside the decisions of 5.5 and the family of 5.7. No forecast job
is added; nothing but saved forecast files is read.

    REV1_STAGE=dev-test PYTHONPATH= ../../../../.tsfm-venv/bin/python guard_mix.py --stage dev
    REV1_STAGE=test     PYTHONPATH= ../../../../.tsfm-venv/bin/python guard_mix.py --stage c1   (after the test step of C1)
    REV1_STAGE=dev-test PYTHONPATH= ../../../../.tsfm-venv/bin/python guard_mix.py --stage c2   (after stage C2)
    REV1_STAGE=test     PYTHONPATH= ../../../../.tsfm-venv/bin/python guard_mix.py --stage r    (after the test step of round R)

A unit cell is one series, horizon and decomposition seed. The weight a is the closed-form weight on all val-B windows
(3.6). G1, hold-out guard: a is kept only if the mixture whose weight is fitted on the first half of the val-B windows
(split by window count, C30) has a lower squared error than the expert over the observed cells of the second half;
otherwise the weight is 0. G2, two-fold guard: G1 and the same condition with the halves exchanged. G3, online guard: at
each test origin a is used only if, over the last 60 labelled windows (val-B rows first, labelled as in
rev1_lib.rolling_weights), the mixture with weight a has a lower squared error over the observed cells than the expert;
a tie goes to the expert. G13: G1 and G3. Random control of a guard (A2, C45): a unit is switched off when a positive
weight is replaced by zero, so only cells with a positive weight take part; the control draws the guard's number of
switched-off units at random, among those cells of the stage and expert set for G1 and G2, among their pooled windows
for G3 and G13 (the control of criterion (c) of A2). `g3_within` keeps the guard's count in every cell and draws the
windows within the cell (timing only, not part of the criterion). 1,000 draws, generator seed 20261207.
Outputs in the table folder of the stage: guard_mix.csv (scaled test RMSE per series, expert set, horizon and arm,
RMSE per seed then the mean, 3.8), guard_mix_gains.csv, guard_mix_summary.json.

A stage is a function in STAGES that passes the stage gate and returns a dict: key, stage (forecast folder), tables,
series, hs, seeds, experts ({expert set: {series: model or None}}), groups (series -> institution or family, or None),
seen_before_A2.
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

DEC = "dec"
W_G3 = 60  # A2: last 60 labelled windows, as for the rolling arm of 3.7
N_DRAWS = 1000  # A2: random control
ARMS = ("expert", "chas", "g1", "g2", "g3", "g13")
GUARDS = ("g1", "g2", "g3", "g13")
CONTROLS = GUARDS + ("g3_within",)  # C45 (b)


# ------------------------------------------------------------------------------------------------- one cell, numpy


def sse_rows(y, p) -> np.ndarray:
    """Squared error of each window over its observed target cells (0 for a window without one)."""
    y, p = np.asarray(y, np.float64), np.asarray(p, np.float64)
    m = np.isfinite(y)
    assert np.isfinite(p[m]).all(), "a forecast is missing on an observed target cell"
    return np.where(m, (p - np.where(m, y, 0.0)) ** 2, 0.0).sum(axis=1)


def mix(a, d, f) -> np.ndarray:
    """a * dec + (1 - a) * expert, the form of rev1_lib.arms ('chas')."""
    return a * np.asarray(d, np.float64) + (1 - a) * np.asarray(f, np.float64)


def half_decisions(y, d, f) -> tuple[bool, bool]:
    """G1 and G2 on the val-B rows (y, dec d, expert f). The halves are split by window count (C30: the first n // 2
    windows, as stage_common._rows in mode 'valb-half'). G1: the mixture with the weight fitted on the first half has
    a lower squared error than the expert over the observed cells of the second half (equal cells, so the same order
    as the RMSE; equality keeps the expert). G2: G1 and the same with the halves exchanged.
    """
    y, d, f = (np.asarray(a, np.float64) for a in (y, d, f))
    first, second = slice(0, len(y) // 2), slice(len(y) // 2, len(y))

    def better(fit, ev) -> bool:
        a = R.closed_form_weight(y[fit], d[fit], f[fit])["alpha"]
        return bool(
            sse_rows(y[ev], mix(a, d[ev], f[ev])).sum() < sse_rows(y[ev], f[ev]).sum()
        )

    on1 = better(first, second)
    return on1, on1 and better(second, first)


def online_on(yf, df, ff, tf, ye, de, fe, te, a, W=W_G3) -> np.ndarray:
    """G3: True at each test origin where the mixture with the fixed weight a has a lower squared error than the expert
    over the observed cells of the last W labelled windows. A window with origin s is labelled from s + h on
    (s + h <= t) and the val-B rows come first, as in rev1_lib.rolling_weights; a tie, also with no labelled window,
    goes to the expert (False)."""
    h = np.asarray(ye).shape[1]
    Y, D, F = (np.vstack([p, q]) for p, q in ((yf, ye), (df, de), (ff, fe)))
    te = np.asarray(te, np.int64)
    T = np.r_[np.asarray(tf, np.int64), te]
    assert len(T) == len(Y) and np.all(np.diff(T) > 0), "origins must increase"
    s_mix, s_exp = sse_rows(Y, mix(a, D, F)), sse_rows(Y, F)
    n_lab = np.searchsorted(T + h, te, side="right")
    return np.array(
        [
            s_mix[max(0, k - W) : k].sum() < s_exp[max(0, k - W) : k].sum()
            for k in n_lab
        ],
        bool,
    )


def guard_arms(yf, df, ff, tf, ye, de, fe, te) -> dict:
    """One cell: the weight a on all val-B rows, the decisions on1, on2 (cell) and on3 (per test origin), the test
    forecasts of every arm in ARMS and the per-window squared errors of the expert and of CHA-S on test (all that the
    random controls need)."""
    a = R.closed_form_weight(yf, df, ff)["alpha"]
    on1, on2 = half_decisions(yf, df, ff)
    on3 = online_on(yf, df, ff, tf, ye, de, fe, te, a)
    f = np.asarray(fe, np.float64)
    chas = mix(a, de, f)
    fc = {
        "expert": f,
        "chas": chas,
        "g1": chas if on1 else f,
        "g2": chas if on2 else f,
        "g3": np.where(on3[:, None], chas, f),
        "g13": np.where((on1 & on3)[:, None], chas, f),
    }
    return {
        "alpha": a,
        "on1": on1,
        "on2": on2,
        "on3": on3,
        "fc": fc,
        "sse_expert": sse_rows(ye, f),
        "sse_chas": sse_rows(ye, chas),
    }


# ------------------------------------------------------------------------------------------------- saved forecasts


def _load(stage, part, trace, expert, h, seed) -> list:
    paths = [
        SC.fc_path(stage, part, trace, DEC, h, seed),
        SC.fc_path(stage, part, trace, expert, h, SC.DET_SEED),
    ]
    miss = [p.name for p in paths if not p.exists()]
    if miss:
        raise FileNotFoundError(f"{part}: {', '.join(miss)}")
    return SC.load_group(paths)


def cell(stage, trace, h, seed, expert) -> dict:
    """guard_arms on the saved forecasts of one cell (weights from val-B, scored on test: the split of
    stage_common.mixture_arms in mode 'test'), with the scaled test RMSE of every arm and the observed test cells.
    """
    (dF, fF), (dE, fE) = (
        _load(stage, p, trace, expert, h, seed) for p in ("valb", "test")
    )
    yf, ye = fF["y"], fE["y"]
    if len(yf) == 0 or len(ye) == 0:
        raise ValueError("no val-B or no test window (3.3)")
    tf, te = fF["t_last"] - h, fE["t_last"] - h
    assert tf[-1] < te[0]
    g = guard_arms(yf, dF["p"], fF["p"], tf, ye, dE["p"], fE["p"], te)
    g["rmse"] = {k: R.scaled_rmse(ye, v) for k, v in g.pop("fc").items()}
    g["n_obs"] = int(np.isfinite(ye).sum())
    return g


def collect(spec) -> tuple[pd.DataFrame, list, list]:
    """Rows (series, expert set, expert model, horizon, arm, RMSE as the mean over seeds of the per-seed RMSE) and the
    unit cells with their decisions and squared errors. A series and horizon with a missing file or no window for any
    seed is listed and left out."""
    rows, units, missing = [], [], []
    for es, models in spec["experts"].items():
        for tr in spec["series"]:
            m = models.get(tr)
            if m is None:
                continue
            for h in spec["hs"]:
                try:
                    cs = [cell(spec["stage"], tr, h, s, m) for s in spec["seeds"]]
                except (FileNotFoundError, ValueError) as e:
                    missing.append(f"{es} {tr} h{h}: {e}")
                    continue
                for arm in ARMS:
                    r = float(np.mean([c["rmse"][arm] for c in cs]))
                    rows.append(
                        dict(
                            series=tr,
                            expert=es,
                            expert_model=m,
                            h=int(h),
                            arm=arm,
                            rmse=r,
                        )
                    )
                units += [
                    dict(series=tr, expert=es, h=int(h), seed=int(s), **c)
                    for s, c in zip(spec["seeds"], cs)
                ]
    cols = ["series", "expert", "expert_model", "h", "arm", "rmse"]
    return pd.DataFrame(rows, columns=cols), units, missing


# --------------------------------------------------------------------------------------------------------- gains


def _g(ref, arm):
    return 100 * (ref - arm) / ref


def gains(rows) -> pd.DataFrame:
    """Per series, expert set and horizon, in per cent: B_<arm> every arm against the expert alone, G3_vs_chas G3
    against CHA-S without a guard."""
    p = rows.pivot(index=["series", "expert", "h"], columns="arm", values="rmse")
    out = pd.DataFrame({f"B_{a}": _g(p["expert"], p[a]) for a in ARMS[1:]})
    out["G3_vs_chas"] = _g(p["chas"], p["g3"])
    return out.reset_index()


def series_means(g, hs) -> pd.DataFrame:
    """Per series and expert set, the mean over the horizons of every gain column (NaN if a horizon is missing), 5.3."""
    cols = [c for c in g.columns if c not in ("series", "expert", "h")]
    k = ["series", "expert"]
    n = g.groupby(k)["h"].nunique()
    m = g.groupby(k)[cols].mean()
    m[n.reindex(m.index) < len(hs)] = np.nan
    return m.reset_index()


# --------------------------------------------------------------------------------------------------- random control


def draw_off(n, n_off, rng, draws=N_DRAWS) -> np.ndarray:
    """(draws, n) booleans with n_off of the n units switched off at random in each draw, without replacement."""
    out = np.zeros((draws, n), bool)
    if n_off:
        idx = np.argpartition(rng.random((draws, n)), n_off - 1, axis=1)[:, :n_off]
        np.put_along_axis(out, idx, True, axis=1)
    return out


def off_windows(u, guard) -> np.ndarray:
    """Per test window of a unit cell: True where the guard (g3 or g13) used the forecast of the expert."""
    return (
        np.ones(len(u["on3"]), bool) if guard == "g13" and not u["on1"] else ~u["on3"]
    )


def _pick(diff, counts, rng) -> np.ndarray:
    """Per draw d: the sum of `diff` over counts[d] windows drawn at random without replacement."""
    order = np.argsort(rng.random((len(counts), len(diff))), axis=1)
    c = np.cumsum(diff[order], axis=1)
    c = np.concatenate([np.zeros((len(counts), 1)), c], axis=1)
    return c[np.arange(len(counts)), counts]


def control_rmse(units, control, draws=N_DRAWS, seed=R.SEED) -> np.ndarray:
    """A2, C45 (a, b), random control of a guard: (draws, cells) scaled test RMSE of each unit cell when the guard's
    number of switched-off units is drawn at random among the units of the cells with a positive weight: cells for g1
    and g2, the pooled windows of those cells for g3 and g13, the windows within each cell for g3_within. A cell with
    weight 0 keeps its RMSE (CHA-S equals the expert there). One generator per control, seeded with `seed`.
    """
    se = [u["sse_expert"] for u in units]
    sc = [u["sse_chas"] for u in units]
    n = np.array([u["n_obs"] for u in units], np.float64)
    s_exp, s_chas = np.array([s.sum() for s in se]), np.array([s.sum() for s in sc])
    pos = np.flatnonzero([u["alpha"] > 0 for u in units])
    rng = np.random.default_rng(seed)
    S = np.tile(s_chas, (draws, 1))
    if control in ("g1", "g2"):
        key = "on2" if control == "g2" else "on1"
        n_off = sum(not units[j][key] for j in pos)
        off = draw_off(len(pos), n_off, rng, draws)
        S[:, pos] = np.where(off, s_exp[pos], s_chas[pos])
    elif len(pos):
        guard = "g3" if control == "g3_within" else control
        k = np.array([int(off_windows(units[j], guard).sum()) for j in pos])
        if control == "g3_within":
            counts = np.tile(k, (draws, 1))
        else:
            win = np.array([len(units[j]["on3"]) for j in pos])
            counts = rng.multivariate_hypergeometric(win, int(k.sum()), size=draws)
        for i, j in enumerate(pos):
            S[:, j] = s_chas[j] - _pick(sc[j] - se[j], counts[:, i], rng)
    return np.sqrt(np.maximum(S, 0.0) / n)


def draw_stats(units, Rc, hs) -> tuple[np.ndarray, np.ndarray]:
    """Per row of Rc (draws, cells): the mean over (series, horizon) cells of the gain against the expert, the RMSE of a
    series and horizon being the mean over its seeds (3.8), and the fifth percentile over series of the per-series
    gain (mean over the horizons; a series that lacks a horizon is left out)."""
    k = pd.DataFrame(
        {"series": [u["series"] for u in units], "h": [u["h"] for u in units]}
    )
    gi = k.groupby(["series", "h"], sort=False).ngroup().to_numpy()
    A = np.zeros((len(units), gi.max() + 1))
    A[np.arange(len(units)), gi] = 1.0
    A /= A.sum(axis=0)
    re = np.array([u["rmse"]["expert"] for u in units]) @ A
    G = _g(re, np.atleast_2d(Rc) @ A)
    gs = k.drop_duplicates()["series"].to_numpy()
    full = [s for s in dict.fromkeys(gs) if (gs == s).sum() == len(hs)]
    B = np.array([(gs == s) / len(hs) for s in full]).T
    return G.mean(axis=1), np.percentile(G @ B, 5, axis=1)


def _pct(x) -> dict:
    return {f"p{q}": float(np.percentile(x, q)) for q in (5, 50, 95)}


# --------------------------------------------------------------------------------------------------------- summary


def summarise(g, units, hs, groups=None) -> dict:
    """Per expert set: mean over cells and worst cell of every gain; per arm the fifth percentile, minimum and share
    below -1 per cent of the per-series gain; shares of switched-off units; percentiles over the draws of the random
    controls; with groups, the mean over series with the interval of 5.4 at the two-sided 95 per cent level.
    """
    out = {}
    cols = [c for c in g.columns if c not in ("series", "expert", "h")]
    for es in g["expert"].unique():
        ge = g[g["expert"] == es]
        u = [x for x in units if x["expert"] == es]
        s = series_means(ge, hs)
        r = {
            "n_cells": int(len(ge)),
            "n_unit_cells": len(u),
            "mean_over_cells": {c: float(ge[c].mean()) for c in cols},
            "worst_cell": {c: float(ge[c].min()) for c in cols},
            "n_series": int(s[cols[0]].notna().sum()),
            "series_missing_a_horizon": s.loc[s[cols[0]].isna(), "series"].tolist(),
            "over_series": {},
        }
        for c in cols:
            v = s[c].dropna().to_numpy()
            r["over_series"][c] = {
                "p5": float(np.percentile(v, 5)),
                "min": float(v.min()),
                "share_below_-1": float(np.mean(v < -1)),
            }
        # C45 (a): shares over the cells with a positive weight and over their windows
        up = [x for x in u if x["alpha"] > 0]
        win = sum(len(x["on3"]) for x in up)
        r["share_cells_weight_positive"] = len(up) / len(u)
        r["share_off"] = {
            "g1_cells": float(np.mean([not x["on1"] for x in up])) if up else None,
            "g2_cells": float(np.mean([not x["on2"] for x in up])) if up else None,
            "g3_windows": sum(int(off_windows(x, "g3").sum()) for x in up) / win
            if up
            else None,
            "g13_windows": sum(int(off_windows(x, "g13").sum()) for x in up) / win
            if up
            else None,
        }
        r["control"] = {}
        for gd in CONTROLS:
            mean_gain, p5_series = draw_stats(u, control_rmse(u, gd), hs)
            r["control"][gd] = {
                "mean_gain": _pct(mean_gain),
                "p5_over_series": _pct(p5_series),
            }
        if groups is not None:
            import c1_stats as CS

            s["institution"] = s["series"].map(groups)
            r["interval_0.95"] = {c: CS.interval(s, 0.95, col=c) for c in cols}
        out[es] = r
    return out


# ---------------------------------------------------------------------------------------------------------- stages


def spec_dev() -> dict:
    R.require_stage("dev-test")
    return dict(
        key="dev",
        stage="dev",
        tables=SC.stage_dir("dev") / "tables",
        series=list(R.DEV_TRACES),
        hs=SC.H_ALL,
        seeds=SC.SEEDS,
        experts={"E1": {t: SC.EXPERT_E1 for t in R.DEV_TRACES}},
        groups=None,
        seen_before_A2=True,
    )


def spec_c1() -> dict:
    R.require_stage("test")  # reads test results: commit gate of section 7
    import analyze_c1
    import stage_c1 as C1

    analyze_c1.require_test_done()
    cfg = C1.default_cfg()
    st = json.loads((SC.stage_dir(cfg["stage_valb"]) / "valb_status.json").read_text())
    pl = [s for s in C1.pool(cfg) if s["trace"] not in st["removed_before_test"]]
    series = [s["trace"] for s in pl]
    e2 = json.loads(Path(cfg["sel_e2"]).read_text())["choices"]
    return dict(
        key="c1",
        stage=cfg["stage_test"],
        tables=analyze_c1.OUT_DIR / "tables",
        series=series,
        hs=cfg["hs"],
        seeds=cfg["seeds"],
        experts={
            "E1": {t: SC.EXPERT_E1 for t in series},
            "E2": {t: e2.get(t) for t in series},
        },
        groups={s["trace"]: s["institution"] for s in pl},
        seen_before_A2=True,  # A2: "All results of stages D, C1 and C2 and of addition A1" had been seen
    )


def spec_c2() -> dict:
    R.require_stage("dev-test")
    import stage_c2 as C2

    return dict(
        key="c2",
        stage=C2.STAGE,
        tables=SC.stage_dir(C2.STAGE) / "tables",
        series=list(C2.TRACES),
        hs=C2.HS,
        seeds=C2.DEC_SEEDS,
        experts={"E1": {t: SC.EXPERT_E1 for t in C2.TRACES}},
        groups=None,
        seen_before_A2=True,
    )


def spec_r() -> dict:
    """Held-out round R of A2 (after its test step). No groups: the interval of the round is the family-stratified
    bootstrap of analyze_r.py, not the cluster-robust one."""
    import live_mix as LM

    stage, tables, series, hs, seeds = LM.round_r_spec()
    return dict(
        key="r",
        stage=stage,
        tables=tables,
        series=series,
        hs=hs,
        seeds=seeds,
        experts={
            "E1": {t: SC.EXPERT_E1 for t in series},
            "E2": {t: "chronos2_zs" for t in series},  # A2: Chronos-2 for every series
        },
        groups=None,
        seen_before_A2=False,
    )


STAGES = {"dev": spec_dev, "c1": spec_c1, "c2": spec_c2, "r": spec_r}


def run(key) -> int:
    spec = STAGES[key]()
    rows, units, missing = collect(spec)
    g = gains(rows)
    td = Path(spec["tables"])
    td.mkdir(parents=True, exist_ok=True)
    rows.to_csv(td / "guard_mix.csv", index=False)
    g.to_csv(td / "guard_mix_gains.csv", index=False)
    summary = {
        "registration": "DEVIATIONS_REV1.md A2 (descriptive, no outcome label)",
        "stage": key,
        "seen_before_A2": spec["seen_before_A2"],
        "window_g3": W_G3,
        "control": {"draws": N_DRAWS, "generator_seed": R.SEED},
        "missing": missing,
        "by_expert": summarise(g, units, spec["hs"], spec["groups"]),
    }
    SC.write_json(td / "guard_mix_summary.json", summary)
    e1 = summary["by_expert"].get("E1", {}).get("mean_over_cells", {})
    R.progress(
        f"guard_mix {key}: {len(g)} cells, {len(missing)} missing; mean gain vs expert (E1) "
        + ", ".join(f"{a} {e1.get('B_' + a, float('nan')):.2f}" for a in ARMS[1:])
    )
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage", required=True, choices=tuple(STAGES))
    return run(ap.parse_args(argv).stage)


if __name__ == "__main__":
    sys.exit(main())
