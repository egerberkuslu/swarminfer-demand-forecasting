"""Addition A1 of DEVIATIONS_REV1.md: mixture of several foundation models with simplex weights refitted on the last
labelled windows, computed from the saved forecasts of a stage. Exploratory: outside the decisions of 5.5, the family
of 5.7 and the attribution rule. No forecast job is added; nothing but saved forecast files is read.

    REV1_STAGE=dev-test PYTHONPATH= ../../../../.tsfm-venv/bin/python live_mix.py --stage dev
    REV1_STAGE=test     PYTHONPATH= ../../../../.tsfm-venv/bin/python live_mix.py --stage c1   (after the test step of C1)
    REV1_STAGE=dev-test PYTHONPATH= ../../../../.tsfm-venv/bin/python live_mix.py --stage c2   (after stage C2)

Members: M3 = Chronos-Bolt, Chronos-2, TiRex (stage_common.REF_ENSEMBLE); M4 = the decomposition expert and M3, once per
decomposition seed (error per seed, then the mean, 3.8). Weights at an evaluation origin: non-negative, sum to one,
minimising the squared error over the observed target cells of the last 60 labelled windows (200 as the sensitivity);
"labelled" as in rev1_lib.rolling_weights, the val-B rows first. Comparators: the equal-weight average of M3, the member
of M3 with the lowest squared error on val-B, fixed weights of the same form fitted on all val-B windows, each member.
Outputs: tables/live_mix.csv (scaled test RMSE per series, horizon and arm), tables/live_mix_gains.csv and
tables/live_mix_summary.json in the table folder of the stage.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import rev1_lib as R  # noqa: E402
import stage_common as SC  # noqa: E402

M3 = SC.REF_ENSEMBLE
DEC = "dec"
W_MAIN, W_SENS = 60, 200
NEG_TOL = 1e-10  # A1: a subset whose solution has a component below -1e-10 is dropped


def err_grams(y, P) -> np.ndarray:
    """Per-window Gram matrices (n, K, K) of the errors of the K forecasts in P over the observed target cells."""
    y = np.asarray(y, np.float64)
    m = np.isfinite(y)
    y0 = np.where(m, y, 0.0)
    E = np.stack([np.where(m, np.asarray(p, np.float64) - y0, 0.0) for p in P], -1)
    assert np.isfinite(E).all(), "a forecast is missing on an observed target cell"
    return np.einsum("nhk,nhl->nkl", E, E)


def simplex_weights(M) -> np.ndarray:
    """A1: w >= 0, sum w = 1, minimising w' M w, exactly. For every non-empty subset S the equality-constrained solution
    M_S^-1 1 / (1' M_S^-1 1); a singular system or a component below -1e-10 drops the subset; the lowest value wins and
    ties go to the smaller subset, then to the member order (the order of enumeration with a strict comparison).
    """
    M = np.asarray(M, np.float64)
    K = len(M)
    best, pick = np.inf, None
    for r in range(1, K + 1):
        for S in itertools.combinations(range(K), r):
            A = M[np.ix_(S, S)]
            if r == 1:
                w = np.ones(1)
            else:
                try:
                    x = np.linalg.solve(A, np.ones(r))
                except np.linalg.LinAlgError:
                    continue
                with np.errstate(divide="ignore", invalid="ignore"):
                    w = x / x.sum()
                if not np.isfinite(w).all() or (w < -NEG_TOL).any():
                    continue
                w = np.clip(w, 0.0, None)
                w /= w.sum()
            v = float(w @ A @ w)
            if v < best:
                best, pick = v, (S, w)
    out = np.zeros(K)
    out[list(pick[0])] = pick[1]
    return out


def live_weights(G_fit, G_ev, t_fit, t_ev, h, W=W_MAIN) -> np.ndarray:
    """A1: at each evaluation origin t the simplex weights over the last W labelled windows; a window with origin s is
    labelled from s + h on (s + h <= t), and the fit rows (val-B) come first, as in rev1_lib.rolling_weights.
    """
    G = np.concatenate([G_fit, G_ev])
    te = np.asarray(t_ev, np.int64)
    T = np.r_[np.asarray(t_fit, np.int64), te]
    assert len(T) == len(G) and np.all(np.diff(T) > 0), "origins must increase"
    n_lab = np.searchsorted(T + h, te, side="right")
    out, k_prev = np.empty((len(te), G.shape[1])), None
    for i, k in enumerate(n_lab):
        if k != k_prev:
            w, k_prev = simplex_weights(G[max(0, k - W) : k].sum(axis=0)), k
        out[i] = w
    return out


def mix_arms(y_fit, P_fit, y_ev, P_ev, t_fit, t_ev) -> dict:
    """Forecasts on the evaluation rows of the arms of A1 for the members in P (one array per member, member order):
    'live' (W = 60), 'live200', 'equal', 'chosen' (lowest squared error on the fit rows, ties to the member order) and
    'fixed' (simplex weights on all fit rows); the weights under 'w_live', 'w_live200', 'w_fixed'.
    """
    h = np.asarray(y_ev).shape[1]
    Gf, Ge = err_grams(y_fit, P_fit), err_grams(y_ev, P_ev)
    Pe = np.stack([np.asarray(p, np.float64) for p in P_ev], -1)
    Mf = Gf.sum(axis=0)
    w_fixed = simplex_weights(Mf)
    out = {
        "equal": Pe.mean(axis=-1),
        "chosen": Pe[..., int(np.argmin(np.diag(Mf)))],
        "fixed": Pe @ w_fixed,
        "w_fixed": w_fixed,
    }
    for name, W in (("live", W_MAIN), ("live200", W_SENS)):
        w = live_weights(Gf, Ge, t_fit, t_ev, h, W)
        out[name], out["w_" + name] = np.einsum("nhk,nk->nh", Pe, w), w
    return out


def _load(stage, part, trace, members, h, seed) -> list:
    paths = [
        SC.fc_path(stage, part, trace, m, h, seed if m == DEC else SC.DET_SEED)
        for m in members
    ]
    miss = [p.name for p in paths if not p.exists()]
    if miss:
        raise FileNotFoundError(f"{part}: {', '.join(miss)}")
    return SC.load_group(paths)


def cell(stage, trace, h, seed, members) -> dict:
    """Scaled test RMSE of every arm of mix_arms and of each member, for one series, horizon and decomposition seed;
    weights from val-B and labelled test windows only (the split of stage_common.mixture_arms in mode 'test').
    """
    F, E = (_load(stage, part, trace, members, h, seed) for part in ("valb", "test"))
    yf, ye = F[0]["y"], E[0]["y"]
    if len(yf) == 0 or len(ye) == 0:
        raise ValueError("no val-B or no test window (3.3)")
    tf, te = F[0]["t_last"] - h, E[0]["t_last"] - h
    assert tf[-1] < te[0]
    a = mix_arms(yf, [d["p"] for d in F], ye, [d["p"] for d in E], tf, te)
    out = {k: R.scaled_rmse(ye, v) for k, v in a.items() if not k.startswith("w_")}
    out.update({m: R.scaled_rmse(ye, d["p"]) for m, d in zip(members, E)})
    return out


def collect(stage, traces, hs, seeds) -> tuple[pd.DataFrame, list]:
    """One row per series, horizon and arm: the members, m3_* (three members) and m4_* (with the decomposition expert:
    RMSE per decomposition seed, then the mean). A cell with a missing file is listed and left out.
    """
    rows, missing = [], []
    for tr in traces:
        for h in hs:
            try:
                r3 = cell(stage, tr, h, SC.DET_SEED, M3)
                r4 = [cell(stage, tr, h, s, (DEC, *M3)) for s in seeds]
            except (FileNotFoundError, ValueError) as e:
                missing.append(f"{tr} h{h}: {e}")
                continue
            res = {(k if k in M3 else f"m3_{k}"): v for k, v in r3.items()}
            for k in ("live", "live200", "fixed", DEC):
                res[k if k == DEC else f"m4_{k}"] = float(np.mean([r[k] for r in r4]))
            rows += [dict(series=tr, h=int(h), arm=k, rmse=v) for k, v in res.items()]
    return pd.DataFrame(rows, columns=["series", "h", "arm", "rmse"]), missing


def _g(ref, arm):
    return 100 * (ref - arm) / ref


def gains(rows) -> pd.DataFrame:
    """A1, per series and horizon, in per cent. G_equal, G_chosen: live M3 against the equal-weight average and against
    the member chosen on val-B; G_better: against whichever of the two has the lower test RMSE at that horizon;
    G_m4: live M4 against live M3; *_w200: the 200-window sensitivity; B_<arm>: the arm against Chronos-Bolt.
    """
    p = rows.pivot(index=["series", "h"], columns="arm", values="rmse")
    out = pd.DataFrame(
        {
            "G_equal": _g(p["m3_equal"], p["m3_live"]),
            "G_chosen": _g(p["m3_chosen"], p["m3_live"]),
            "G_better": _g(np.minimum(p["m3_equal"], p["m3_chosen"]), p["m3_live"]),
            "G_m4": _g(p["m3_live"], p["m4_live"]),
            "G_equal_w200": _g(p["m3_equal"], p["m3_live200"]),
            "G_chosen_w200": _g(p["m3_chosen"], p["m3_live200"]),
            "G_m4_w200": _g(p["m3_live200"], p["m4_live200"]),
        }
    )
    for arm in ("m3_live", "m3_equal", "m3_chosen", "m3_fixed", "m4_live", "m4_fixed"):
        out[f"B_{arm}"] = _g(p[SC.EXPERT_E1], p[arm])
    return out.reset_index()


def series_means(g, hs) -> pd.DataFrame:
    """Per series, the mean over the horizons of every gain column (NaN if a horizon is missing), as in 5.3."""
    cols = [c for c in g.columns if c not in ("series", "h")]
    n = g.groupby("series")["h"].nunique()
    m = g.groupby("series")[cols].mean()
    m[n.reindex(m.index) < len(hs)] = np.nan
    return m.reset_index()


def summarise(g, hs, institutions=None) -> dict:
    """Means of the gain columns over the cells (stage D, C2) or, with institutions, over series with the interval of
    5.4 at the two-sided 95 per cent level for G_equal, G_chosen and G_m4, and the mean, tenth percentile and minimum
    of G_better over series (stage C1)."""
    cols = [c for c in g.columns if c not in ("series", "h")]
    out = {
        "n_cells": int(len(g)),
        "mean_over_cells": {c: float(g[c].mean()) for c in cols},
    }
    out["cells_live_above_equal"] = int((g["G_equal"] > 0).sum())
    out["cells_live_above_chosen"] = int((g["G_chosen"] > 0).sum())
    out["worst_cell_G_better"] = float(g["G_better"].min())
    if institutions is not None:
        import c1_stats as CS

        s = series_means(g, hs)
        s["institution"] = s["series"].map(institutions)
        out["n_series"] = int(len(s))
        out["series_dropped_nan"] = s.loc[s["G_equal"].isna(), "series"].tolist()
        for c in ("G_equal", "G_chosen", "G_m4", "G_equal_w200", "G_chosen_w200"):
            out[f"interval_{c}"] = CS.interval(s, 0.95, col=c)
        b = s["G_better"].dropna()
        out["G_better_over_series"] = {
            "mean": float(b.mean()),
            "p10": float(np.percentile(b, 10)),
            "min": float(b.min()),
        }
    return out


def round_r_spec() -> tuple:
    """Stage folder, table folder, series, horizons and seeds of the held-out round R (A2), after its test step."""
    R.require_stage("test")  # reads test results
    import analyze_c1
    import stage_r as SR

    cfg = SR.default_cfg()
    analyze_c1.require_test_done(SC.stage_dir(cfg["stage_test"]))
    st = json.loads((SC.stage_dir(cfg["stage_valb"]) / "valb_status.json").read_text())
    pl = [s for s in SR.pool_r(cfg) if s["trace"] not in st["removed_before_test"]]
    return (
        cfg["stage_test"],
        R.OUT / "r" / "tables",
        [s["trace"] for s in pl],
        cfg["hs"],
        cfg["seeds"],
    )


def run(key) -> int:
    inst = None
    if key == "dev":
        R.require_stage("dev-test")
        stage, td = "dev", SC.stage_dir("dev") / "tables"
        traces, hs, seeds = R.DEV_TRACES, SC.H_ALL, SC.SEEDS
    elif key == "c1":
        R.require_stage("test")  # reads test results: commit gate of section 7
        import analyze_c1
        import stage_c1 as C1

        analyze_c1.require_test_done()
        cfg = C1.default_cfg()
        st = json.loads(
            (SC.stage_dir(cfg["stage_valb"]) / "valb_status.json").read_text()
        )
        pl = [s for s in C1.pool(cfg) if s["trace"] not in st["removed_before_test"]]
        stage, td = cfg["stage_test"], analyze_c1.OUT_DIR / "tables"
        traces, hs, seeds = [s["trace"] for s in pl], cfg["hs"], cfg["seeds"]
        inst = {s["trace"]: s["institution"] for s in pl}
    elif (
        key == "r"
    ):  # held-out round R of A2 (the family statistics are in analyze_r.py)
        stage, td, traces, hs, seeds = round_r_spec()
    else:
        R.require_stage("dev-test")
        import stage_c2 as C2

        stage, td = C2.STAGE, SC.stage_dir(C2.STAGE) / "tables"
        traces, hs, seeds = C2.TRACES, C2.HS, C2.DEC_SEEDS
    rows, missing = collect(stage, traces, hs, seeds)
    g = gains(rows)
    td.mkdir(parents=True, exist_ok=True)
    rows.to_csv(td / "live_mix.csv", index=False)
    g.to_csv(td / "live_mix_gains.csv", index=False)
    summary = {
        "registration": "DEVIATIONS_REV1.md A1 (exploratory); C44",
        "stage": key,
        "members_m3": list(M3),
        "windows": [W_MAIN, W_SENS],
        "missing": missing,
        **summarise(g, hs, inst),
    }
    if key == "dev":
        summary["note"] = "seen before A1 was registered; not evidence for the rule"
    if key == "r":
        summary[
            "note"
        ] = "held-out round R of A2; intervals and the Holm family in analyze_r.py"
    SC.write_json(td / "live_mix_summary.json", summary)
    R.progress(
        f"live_mix {key}: {len(g)} cells, {len(missing)} missing; mean G_equal "
        f"{summary['mean_over_cells']['G_equal']:.2f}, G_chosen {summary['mean_over_cells']['G_chosen']:.2f}"
    )
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage", required=True, choices=("dev", "c1", "c2", "r"))
    return run(ap.parse_args(argv).stage)


if __name__ == "__main__":
    sys.exit(main())
