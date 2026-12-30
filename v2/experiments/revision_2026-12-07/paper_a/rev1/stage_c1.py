"""Stage C1: confirmation on the 72 fresh CESNET-TS24 IP series of pool_rev1.json (REPAIR_PREREG_REV1.md sections 3, 5 and
gates 5 and 6 of section 7; DEVIATIONS_REV1.md D2, C3, C6 to C9, C25, C30, C31).

The step is read from REV1_STAGE:

  valb  reads train, val-A and val-B of every pool series (the raw series is cut after val-B before preprocessing and
        written to out/c1/series/ip<id>__valb.npy; nothing after val-B ever reaches a job) and refuses to run if any file
        exists under out/c1/test/ (assert_sealed). It needs the choices of stage D (sel_rev1_dec.json: decomposition
        variant; sel_rev1_fm.json: Chronos-Bolt size). Horizons 1, 6, 24; decomposition seeds 42, 123, 2024; windows at
        stride 3 with 512 gap-free past points (3.3, 3.9 a). Jobs:
          the decomposition expert per series, horizon and seed (val-B); E1 = Chronos-Bolt of the chosen size (val-A,
          val-B); the four E2 candidates Chronos-2, TiRex, FlowState, TimesFM-3.0 (val-A); seasonal-naive (K1, val-B);
          Theta with lookback 168 and 512 (val-A, the choice of 3.3 and C13 per series and horizon), then the chosen
          Theta (K2, val-B); Chronos-2 and TiRex on val-B for every series (reference ensemble); the chosen E2 on val-B.
        Choices: E2 per series (3.6: lowest val-A scaled RMSE averaged over h = 1, 6, 24, ties in the order Chronos-2,
        TiRex, FlowState, TimesFM-3.0) -> sel_rev1_c1_e2.json; the Theta lookback -> sel_rev1_c1_k2.json (both match the
        glob sel_rev1_*.json that the commit gate of the test stage binds), each with the val-A table behind it.
        Then with the weight fitted on the first half of val-B and scored on the second (C30): every arm of 3.7 against
        its expert for E1 and E2 (gains_valb.csv), including control K4 of D10 (expert plus noise with the train SD,
        seed 20261207 + 1,000,000 + series id, mixed by the same closed-form rule), the first check of 5.6 on K4 for E1
        and E2 (sanity.json, PASS or STOP, with the K3 quantities next to it read as the gain of shrinking the expert
        toward the train mean, no verdict from K3), the power of
        5.8 (power.json, with the flag "SD above 1.5 or correlation above 0.4"), valb_status.json. A series with a
        failed job is removed before test (3.9 c) and listed there.
  test  behind rev1_lib.require_stage("test") (commit gate). Refuses unless valb finished, the K4 check of 5.6 (D10) passed and the
        power flag is clear (or the pool already has the fallback caps 20 and 6). Forecasts of the test part by the
        same models (the decomposition expert is refitted and predicts val-B and test in one job, so its test weight is
        fitted on forecasts of the same fit; the val-B forecasts of the deterministic models are copied from the valb
        step), the arms and controls with the weight fitted on all val-B windows (3.6), the reference ensemble, CHA-L
        and CHA-LR through learned_gate (C31, as stage_common.mixture_arms does), and per-series, per-horizon metrics
        (scaled RMSE with 3.8, MASE, sMAPE, peak error, quantile metrics) in out/c1/test/. A failure at test sets the
        arm equal to its expert alone (3.9 c) and is reported.

Both steps are resumable job lists through parallel.run_jobs (complete jobs are skipped). Launch: run_c.sh valb|test.
`--plan` prints the job counts and the window grid without reading any series value.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c1_stats as CS  # noqa: E402
import rev1_lib as R  # noqa: E402
import stage_common as SC  # noqa: E402

STAGE_VALB, STAGE_TEST = "c1/valb", "c1/test"
STRIDE = 3  # 3.9 a
NEED = 512  # 3.3
E1 = SC.EXPERT_E1  # file name "chronos_bolt"; spec = the chosen size
ALWAYS_VALB = ("chronos2_zs", "tirex_zs")  # reference ensemble members other than E1
K1_SPEC = {"model": "seasonal_naive", "length": 168}
ARMS = (
    "expert",
    "dec",
    "chas",
    "average",
    "selection",
    "lsq",
    "rolling",
    "hedge",
    "K1",
    "K2",
    "K3",
    "K4",
    "cha_l",
    "cha_lr",
    "ref_ensemble",
)


def default_cfg() -> dict:
    """Paths and settings of the registered run; tests pass their own (temporary directories, cheap stand-in models)."""
    return {
        "stage_valb": STAGE_VALB,
        "stage_test": STAGE_TEST,
        "series_dir": R.OUT / "c1" / "series",
        "test_series_dir": R.OUT / "c1" / "test" / "series",
        "sealed": R.SEALED_DIRS,
        "pool_file": R.POOL_FILE,
        "load_raw": None,  # None: build_pool.load_pool_series (D2)
        "sel_dec": HERE / "sel_rev1_dec.json",
        "sel_fm": HERE / "sel_rev1_fm.json",
        "sel_e2": HERE / "sel_rev1_c1_e2.json",
        "sel_k2": HERE / "sel_rev1_c1_k2.json",
        "hs": CS.H_C1,
        "seeds": CS.DEC_SEEDS_C1,
        "stride": STRIDE,
        "need": NEED,
        "e2_candidates": CS.E2_ORDER,
        "k2_candidates": None,  # None: stat_base.candidates("theta") named theta-L168, theta-L512
        "spec_override": {},
        "runner": None,  # None: stage_common.run_jobs
        "arm_runner": None,  # None: parallel.run_jobs with arm_job
        "gate": True,  # CHA-L and CHA-LR arms (C31)
        "check_weights": True,
        "workers": 3,
        "fm_workers": 3,
    }


# ---------------------------------------------------------------------------------------------------- pool, series


def pool(cfg) -> list[dict]:
    """5.1, C25: the series of the pool file, as {id, trace, institution, subnet}."""
    p = json.loads(Path(cfg["pool_file"]).read_text())
    out = [
        {
            "id": int(s["id"]),
            "trace": f"ip{int(s['id'])}",
            "institution": int(s["institution"]),
            "subnet": int(s["subnet"]),
        }
        for s in p["series"]
    ]
    assert len({s["id"] for s in out}) == len(out) and out
    return out


def _load_raw(cfg, sid) -> pd.Series:
    if cfg["load_raw"] is not None:
        return cfg["load_raw"](sid)
    import build_pool as BP

    return BP.load_pool_series(sid, pool_file=cfg["pool_file"])


def series_files(cfg, cut) -> dict:
    """3.2, D2: one .npy per pool series, raw values (no outlier rule, no fill), cut after `cut` ('valb': every point
    after val-B set to NaN before anything else; None: the whole series, test step only), and a json with the time
    index (start, frequency, length). An existing file must hold the same values."""
    d = Path(cfg["series_dir"] if cut == "valb" else cfg["test_series_dir"])
    d.mkdir(parents=True, exist_ok=True)
    out = {}
    for s in pool(cfg):
        f = d / f"{s['trace']}__{cut or 'full'}.npy"
        raw = _load_raw(cfg, s["id"])
        x = raw.to_numpy(np.float64).copy()
        parts = R.make_parts(len(x))
        if cut:
            x[parts[cut][1] :] = np.nan
        if f.exists():
            assert np.array_equal(
                np.load(f), x, equal_nan=True
            ), f"{f} differs from the pool series"
        else:
            np.save(f, x)
        SC.write_json(
            f.with_suffix(".json"),
            {
                "id": s["id"],
                "start": str(raw.index[0]),
                "freq": raw.index.freqstr,
                "n": len(x),
                "cut_after": cut,
                "sha256": R.sha256_file(f),
            },
        )
        out[s["trace"]] = str(f)
        del raw
    return out


def series_ctx(trace, mask, sf) -> dict:
    """Scaled series, parts, preprocess info and the real time index of a series file (for file_metrics)."""
    series, parts, info, _ = SC.load_series(trace, mask, sf)
    meta = json.loads(Path(sf).with_suffix(".json").read_text())
    index = pd.date_range(meta["start"], periods=meta["n"], freq=meta["freq"])
    assert len(index) == len(series)
    return {"series": series, "parts": parts, "info": info, "index": index}


# ---------------------------------------------------------------------------------------------------- choices, specs


def load_sel(cfg) -> dict:
    """The choices of stage D that C1 needs; stops with a clear message if they are missing."""
    out = {}
    ov = cfg["spec_override"]
    for key, name in (("dec", "dec"), ("fm", E1)):
        if name in ov:
            continue
        p = Path(cfg[f"sel_{key}"])
        if not p.exists():
            raise SystemExit(
                f"stage C1 needs the choice of stage D in {p} (written by REV1_STAGE=dev-val); it is missing"
            )
        out[key] = json.loads(p.read_text())
    return out


def specs(cfg, sel) -> dict:
    """File name -> spec of every model of C1 (overridable by cfg['spec_override'] in tests)."""
    d = {"seasonal_naive": dict(K1_SPEC)}
    if "dec" in sel:
        d["dec"] = {"variant": sel["dec"]["chosen"]}
    if "fm" in sel:
        d[E1] = {"model": sel["fm"]["chronos_bolt"]["chosen"]}
    for c in cfg["e2_candidates"]:
        d[c] = {"model": c}
    d.update(cfg["spec_override"])
    return d


def k2_candidates(cfg) -> list:
    """3.3, C13: Theta chooses its lookback (168 or 512) on val-A per series and horizon; ties to 168."""
    if cfg["k2_candidates"] is not None:
        return list(cfg["k2_candidates"])
    import stat_base as SB

    return [(f"theta-L{c['length']}", c) for c in SB.candidates("theta")]


def vala_rmse(stage, trace, model, h) -> float:
    """Scaled RMSE of a val-A file (inf if the job failed, NaN if no observed target)."""
    f = SC.fc_path(stage, "vala", trace, model, h, SC.DET_SEED)
    if not f.exists():
        return float("inf")
    d = SC.load_fc(f)
    if not np.isfinite(d["y"]).any():
        return float("nan")
    return R.scaled_rmse(d["y"], d["p"])


def choose_k2(cfg, traces) -> dict:
    """C13 for Theta: per series and horizon the candidate with the lowest val-A RMSE, ties to the earlier."""
    cands = k2_candidates(cfg)
    out = {}
    for tr in traces:
        out[tr] = {}
        for h in cfg["hs"]:
            rows = [
                {
                    "name": n,
                    "spec": s,
                    "vala_rmse": vala_rmse(cfg["stage_valb"], tr, n, h),
                }
                for n, s in cands
            ]
            ok = [r for r in rows if np.isfinite(r["vala_rmse"])]
            out[tr][str(h)] = {
                "chosen": min(ok, key=lambda r: r["vala_rmse"])["spec"] if ok else None,
                "rows": rows,
            }
    return out


def write_selections(cfg, traces) -> tuple[dict, dict]:
    """3.6 (E2) and C13 (Theta) on val-A; writes sel_rev1_c1_e2.json and sel_rev1_c1_k2.json with their tables."""
    st = cfg["stage_valb"]
    table = {
        tr: {
            c: {h: vala_rmse(st, tr, c, h) for h in cfg["hs"]}
            for c in cfg["e2_candidates"]
        }
        for tr in traces
    }
    e2 = CS.choose_e2(table, cfg["hs"], tuple(cfg["e2_candidates"]))
    note = {
        "registration": "REPAIR_PREREG_REV1.md 3.6 (E2), 3.3 and DEVIATIONS C13 (Theta lookback); stage C1 valb",
        "read": "train and val-A of the pool series (series cut after val-B); windows at stride 3, 512 past points",
    }
    SC.write_json(
        cfg["sel_e2"],
        {
            **note,
            "rule": "lowest val-A scaled RMSE averaged over h = 1, 6, 24; ties in the order "
            + ", ".join(cfg["e2_candidates"]),
            "choices": {tr: v["chosen"] for tr, v in e2.items()},
            "vala_mean_rmse": {tr: v["mean_rmse"] for tr, v in e2.items()},
            "vala_rmse": table,
        },
    )
    k2 = choose_k2(cfg, traces)
    SC.write_json(
        cfg["sel_k2"],
        {
            **note,
            "rule": "Theta lookback 168 or 512 by val-A RMSE per series and horizon, ties to 168",
            "choices": k2,
        },
    )
    return {tr: v["chosen"] for tr, v in e2.items()}, k2


# ---------------------------------------------------------------------------------------------------------- jobs


def _mk(cfg, stage, trace, name, spec, h, seed, parts, mask, sf):
    return SC.make_job(
        stage,
        trace,
        name,
        spec,
        h,
        seed,
        parts,
        mask,
        sf,
        stride=cfg["stride"],
        need=cfg["need"],
    )


def _uniq(jobs) -> list:
    seen, out = set(), []
    for j in jobs:
        if j["out"] not in seen:
            seen.add(j["out"])
            out.append(j)
    return out


def valb_jobs_phase1(cfg, sp, sf) -> dict:
    """Jobs that need no val-A choice of C1 (see the module docstring)."""
    st, out = cfg["stage_valb"], {"warm": [], "main": [], "fm": []}
    for s in pool(cfg):
        tr, f = s["trace"], sf[s["trace"]]
        if SC.kind_of(sp["dec"]) == "dec":
            L = SC.DEC_LOOKBACK[sp["dec"]["variant"]]
            out["warm"].append(SC.warm_job(st, tr, L, ["valb"], "valb", f))
        for h in cfg["hs"]:
            for seed in cfg["seeds"]:
                out["main"].append(
                    _mk(cfg, st, tr, "dec", sp["dec"], h, seed, ["valb"], "valb", f)
                )
            out["main"].append(
                _mk(
                    cfg,
                    st,
                    tr,
                    "seasonal_naive",
                    sp["seasonal_naive"],
                    h,
                    SC.DET_SEED,
                    ["valb"],
                    "valb",
                    f,
                )
            )
            for n, spec in k2_candidates(cfg):
                out["main"].append(
                    _mk(cfg, st, tr, n, spec, h, SC.DET_SEED, ["vala"], "valb", f)
                )
            for part in ("vala", "valb"):
                out["fm"].append(
                    _mk(cfg, st, tr, E1, sp[E1], h, SC.DET_SEED, [part], "valb", f)
                )
            for c in cfg["e2_candidates"]:
                out["fm"].append(
                    _mk(cfg, st, tr, c, sp[c], h, SC.DET_SEED, ["vala"], "valb", f)
                )
            for c in ALWAYS_VALB:
                out["fm"].append(
                    _mk(cfg, st, tr, c, sp[c], h, SC.DET_SEED, ["valb"], "valb", f)
                )
    return {k: _uniq(v) for k, v in out.items()}


def valb_jobs_phase2(cfg, sp, sf, e2, k2) -> dict:
    """Jobs that need the val-A choices: the chosen Theta (K2) and the chosen E2 on val-B."""
    st, out = cfg["stage_valb"], {"main": [], "fm": []}
    for s in pool(cfg):
        tr, f = s["trace"], sf[s["trace"]]
        for h in cfg["hs"]:
            spec = k2[tr][str(h)]["chosen"]
            if spec is not None:
                out["main"].append(
                    _mk(cfg, st, tr, "theta", spec, h, SC.DET_SEED, ["valb"], "valb", f)
                )
            if e2.get(tr):
                out["fm"].append(
                    _mk(
                        cfg,
                        st,
                        tr,
                        e2[tr],
                        sp[e2[tr]],
                        h,
                        SC.DET_SEED,
                        ["valb"],
                        "valb",
                        f,
                    )
                )
    return out


def _run(cfg, jobs, workers) -> int:
    if cfg["runner"] is not None:
        return cfg["runner"](jobs, workers)
    return SC.run_jobs(jobs, workers)


def _run_groups(cfg, groups) -> int:
    """warm first, then the main and foundation-model groups at the same time (two pools of workers, as dev-val)."""
    rc = _run(cfg, groups.get("warm", []), cfg["workers"])
    if cfg["runner"] is not None:  # tests: sequential
        return rc | _run(cfg, groups["main"], 1) | _run(cfg, groups["fm"], 1)
    res = {}
    th = threading.Thread(
        target=lambda: res.__setitem__("fm", _run(cfg, groups["fm"], cfg["fm_workers"]))
    )
    th.start()
    rc |= _run(cfg, groups["main"], cfg["workers"])
    th.join()
    return rc | res.get("fm", 1)


def _stop(rc, what) -> bool:
    """D15: forecast jobs that failed twice stop the step before anything is chosen, removed or scored on an incomplete
    set of forecasts; the same command then runs only the missing jobs. REV1_ACCEPT_FAILED=1 goes on as registered
    (3.9 c), for a failure that repeats and is logged as a deviation."""
    if not rc or os.environ.get("REV1_ACCEPT_FAILED") == "1":
        return False
    R.progress(
        f"c1 {what}: forecast jobs failed twice; step stopped, run it again (D15)"
    )
    return True


# ---------------------------------------------------------------------------------------------------------- arms


def arm_job(job) -> str:
    """Job function: the arms of one series, horizon, decomposition seed and expert set (stage_common.mixture_arms),
    saved with save_arms, and their metric rows (file_metrics with the real time index; quantile metrics of the expert
    and of CHA-S) and weights in job['out']. In mode 'test' a failure sets the failed arms equal to the expert (3.9 c).
    """
    if Path(job["out"]).exists():
        return "skipped"
    if not job["gate"]:
        SC._GATE_STATE["mod"] = None
    ctx = series_ctx(job["trace"], job["mask_after"], job["series_file"])
    kw = dict(
        expert=job["expert_model"],
        mode=job["mode"],
        mask_after=job["mask_after"],
        series_file=job["series_file"],
        series_id=job["series_id"],
    )
    fallback = None
    try:
        res = SC.mixture_arms(job["stage"], job["trace"], job["h"], job["seed"], **kw)
    except Exception as e:  # noqa: BLE001
        if job["mode"] != "test":
            raise
        fallback = f"{type(e).__name__}: {e}"
        res = _fallback_arms(job, ctx, fallback)
    if (
        fallback is None
    ):  # D10: control K4 (expert plus noise), mixed with the expert by the same rule
        tr = ctx["series"][slice(*ctx["parts"]["train"])]
        res["fc"]["K4"], res["weights"]["K4"] = CS.k4_arm(
            res["y_fit"],
            res["fm_fit"],
            res["t_fit"],
            res["fc"]["expert"],
            res["t"],
            job["h"],
            job["series_id"],
            float(np.nanstd(tr)),
            len(ctx["series"]),
        )
    if job["mode"] == "test" and fallback is None:
        for (
            k
        ) in ARMS:  # 3.9 c: an arm that could not be formed at test equals the expert
            if k not in res["fc"]:
                res["fc"][k] = res["fc"]["expert"].copy()
                res.setdefault("arms_set_to_expert", []).append(k)
    SC.save_arms(
        job["stage"],
        job["trace"],
        job["h"],
        job["seed"],
        res,
        expert=job["expert_model"],
    )
    base = {
        k: job[k]
        for k in ("series", "institution", "expert", "expert_model", "h", "seed")
    }
    rows = []
    for k, p in res["fc"].items():
        row = {
            **base,
            "arm": k,
            "fallback": fallback,
            "set_to_expert": k in res.get("arms_set_to_expert", []),
        }
        row.update(SC.file_metrics(res["y"], p, t=res["t"], **ctx))
        q = res["q_expert"] if k == "expert" else res["q_chas"] if k == "chas" else None
        if q is not None:
            row.update(SC.quantile_metrics(res["y"], q))
        rows.append(row)
    w = {**base, **_weights_row(res, job)}
    SC.write_json(
        job["out"],
        {"rows": rows, "weights": w, "fallback": fallback, "missing": res["missing"]},
    )
    return "done"


def _fallback_arms(job, ctx, why) -> dict:
    """3.9 c at stage test: every arm equals the expert alone (G = 0); needs the expert's test forecast."""
    f = SC.fc_path(
        job["stage"], "test", job["trace"], job["expert_model"], job["h"], SC.DET_SEED
    )
    d = SC.load_fc(f)
    fc = {k: d["p"].copy() for k in ARMS}
    return {
        "y": d["y"],
        "t": d["t_last"] - job["h"],
        "fc": fc,
        "weights": {"fallback": why},
        "q_expert": d.get("q"),
        "q_chas": d.get("q"),
        "missing": [why],
        "arms_set_to_expert": list(ARMS),
    }


def _weights_row(res, job) -> dict:
    """Weights of the arms; at test also the section-4 descriptives of the CHA-S weight: its block-bootstrap interval over
    the val-B fit windows (D1 blocks of 24 steps, h and 2h converted to windows at the stride), and the weight that would
    have been best on the scored rows (gain expected exactly when 0 < a < 2 a*)."""
    w = res["weights"]
    out = {
        k: (
            float(np.mean(v))
            if isinstance(v, (list, np.ndarray)) and k not in ("lsq",)
            else v
        )
        for k, v in w.items()
    }
    if job["mode"] != "test" or "y_fit" not in res:
        return out
    import analyze_dev as A

    wr = A.weight_rows(res["y_fit"], res["dec_fit"], res["fm_fit"])
    for bk, b in CS.weight_blocks(job["h"], job["stride"]).items():
        out[f"w_lo_{bk}"], out[f"w_hi_{bk}"] = R.block_bootstrap(
            wr, A.weight_stat, b, n=A.N_BOOT, level=A.LEVEL
        )
    best = R.closed_form_weight(res["y"], res["fc"]["dec"], res["fc"]["expert"])
    out["best_alpha_star_test"], out["best_alpha_test"] = (
        best["alpha_star"],
        best["alpha"],
    )
    s_ = best["alpha_star"]
    out["gain_expected"] = bool(np.isfinite(s_) and 0 < w["chas"] < 2 * s_)
    return out


def arm_jobs(cfg, stage, mode, mask, sf, e2, keep) -> list:
    """One arm job per series, horizon, decomposition seed and expert set (E1, and E2 where chosen)."""
    out = []
    for s in pool(cfg):
        tr = s["trace"]
        if tr not in keep:
            continue
        for e, m in (("E1", E1), ("E2", e2.get(tr))):
            if m is None:
                continue
            for h in cfg["hs"]:
                for seed in cfg["seeds"]:
                    name = f"{tr}__{e}__h{h}__s{seed}"
                    out.append(
                        {
                            "name": f"arms {name}",
                            "out": str(
                                SC.stage_dir(stage) / "armrows" / f"{name}.json"
                            ),
                            "stage": str(stage),
                            "trace": tr,
                            "series": tr,
                            "series_id": s["id"],
                            "institution": s["institution"],
                            "expert": e,
                            "expert_model": m,
                            "h": h,
                            "seed": seed,
                            "mode": mode,
                            "mask_after": mask,
                            "series_file": sf[tr],
                            "stride": cfg["stride"],
                            "gate": cfg["gate"],
                        }
                    )
    return out


def _run_arms(cfg, jobs) -> int:
    if cfg["arm_runner"] is not None:
        return cfg["arm_runner"](jobs)
    import parallel
    import stage_c1  # the importable module, not __main__ (spawned workers unpickle stage_c1.arm_job)

    return (
        parallel.run_jobs(jobs, stage_c1.arm_job, n_workers=cfg["workers"], threads=2)
        if jobs
        else 0
    )


def collect_arms(jobs) -> tuple[pd.DataFrame, pd.DataFrame, list]:
    rows, ws, missing = [], [], []
    for j in jobs:
        p = Path(j["out"])
        if not p.exists():
            missing.append(j["name"])
            continue
        d = json.loads(p.read_text())
        rows += d["rows"]
        ws.append(d["weights"])
    return pd.DataFrame(rows), pd.DataFrame(ws), missing


# ---------------------------------------------------------------------------------------------------------- valb


def required_outputs(cfg, stage, tr, sp, e2, k2, parts_of) -> list:
    """Forecast files a series needs for its arms and choices (a missing one removes the series, 3.9 c)."""
    out = []
    for h in cfg["hs"]:
        for seed in cfg["seeds"]:
            out.append(SC.fc_path(stage, parts_of["dec"], tr, "dec", h, seed))
        names = [E1, "seasonal_naive", "theta", *ALWAYS_VALB] + (
            [e2[tr]] if e2.get(tr) else []
        )
        out += [
            SC.fc_path(stage, parts_of["other"], tr, n, h, SC.DET_SEED) for n in names
        ]
        if "vala" in parts_of:
            out += [
                SC.fc_path(stage, "vala", tr, c, h, SC.DET_SEED)
                for c in cfg["e2_candidates"]
            ]
            out += [
                SC.fc_path(stage, "vala", tr, n, h, SC.DET_SEED)
                for n, _ in k2_candidates(cfg)
            ]
    return out


def gains_all(rows, hs) -> pd.DataFrame:
    """Gain of every arm against the expert, per expert set and series (5.3)."""
    out = []
    for e in sorted(set(rows["expert"])):
        for a in sorted(set(rows[rows["expert"] == e]["arm"]) - {"expert"}):
            g = CS.gains(rows, e, a, hs=hs)
            g.insert(2, "expert", e)
            g.insert(3, "arm", a)
            out.append(g)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def run_valb(cfg) -> int:
    """Step valb (module docstring)."""
    R.assert_sealed(cfg["sealed"])
    t0 = time.time()
    sel = load_sel(cfg)
    sp = specs(cfg, sel)
    st = cfg["stage_valb"]
    d = SC.stage_dir(st)
    d.mkdir(parents=True, exist_ok=True)
    sf = series_files(cfg, "valb")
    traces = [s["trace"] for s in pool(cfg)]
    g1 = valb_jobs_phase1(cfg, sp, sf)
    R.progress(
        f"c1 valb: {len(traces)} series; phase 1: {len(g1['warm'])} warm, {len(g1['main'])} main, {len(g1['fm'])} fm jobs"
    )
    if cfg["check_weights"]:
        SC.pip_freezes(st)
        SC.check_weights_all()  # 3.1, before the first foundation-model job
    rc = _run_groups(cfg, g1)
    if _stop(rc, "valb, phase 1"):
        return 3
    e2, k2 = write_selections(cfg, traces)
    R.progress(
        f"c1 valb: E2 chosen {pd.Series(list(e2.values())).value_counts(dropna=False).to_dict()}; selection files written"
    )
    g2 = valb_jobs_phase2(cfg, sp, sf, e2, k2)
    R.progress(f"c1 valb: phase 2: {len(g2['main'])} main, {len(g2['fm'])} fm jobs")
    rc |= _run_groups(cfg, g2)
    if _stop(rc, "valb, phase 2"):
        return 3
    removed = {}
    for tr in traces:
        miss = [
            str(p)
            for p in required_outputs(
                cfg, st, tr, sp, e2, k2, {"dec": "valb", "other": "valb", "vala": 1}
            )
            if not p.exists()
        ]
        if miss or e2.get(tr) is None:
            removed[tr] = miss or ["no E2 candidate has a finite val-A score"]
    keep = [t for t in traces if t not in removed]
    aj = arm_jobs(cfg, st, "valb-half", "valb", sf, e2, keep)
    R.progress(
        f"c1 valb: {len(aj)} arm jobs (weight on the first half of val-B, scored on the second, C30)"
    )
    rc |= _run_arms(cfg, aj)
    rows, ws, miss_arms = collect_arms(aj)
    for name in miss_arms:
        tr = name.split()[1].split("__")[0]
        removed.setdefault(tr, []).append(f"arms failed: {name}")
    keep = [t for t in traces if t not in removed]
    rows = rows[rows["series"].isin(keep)] if len(rows) else rows
    ws = ws[ws["series"].isin(keep)] if len(ws) else ws
    rows.to_csv(d / "metrics_seed.csv", index=False)
    ws.to_csv(d / "weights.csv", index=False)
    ga = gains_all(rows, cfg["hs"])
    ga.to_csv(d / "gains_valb.csv", index=False)
    sanity = CS.checks_56(
        rows, ws, cfg["hs"]
    )  # D10: verdict on K4, K3 reported as shrinkage
    SC.write_json(d / "sanity.json", sanity)
    pw = power(rows, cfg["hs"])
    SC.write_json(d / "power.json", pw)
    status = {
        "registration": "REPAIR_PREREG_REV1.md 5.6, 5.8, 3.9 c; DEVIATIONS C30",
        "complete": True,
        "rc": rc,
        "n_series_pool": len(traces),
        "n_series_kept": len(keep),
        "removed_before_test": removed,
        "pool_sha256": R.sha256_file(cfg["pool_file"]),
        "sel_sha256": {
            str(p): R.sha256_file(p) for p in (cfg["sel_e2"], cfg["sel_k2"])
        },
        "e2": e2,
        "sanity_K4": sanity["verdict"],
        "power_flag": pw["flag_sd_above_1.5_or_icc_above_0.4"],
        "minutes": (time.time() - t0) / 60,
        "code_sha256": {
            f: R.sha256_file(HERE / f)
            for f in ("stage_c1.py", "c1_stats.py", "stage_common.py", "rev1_lib.py")
        },
    }
    SC.write_json(d / "valb_status.json", status)
    R.progress(
        f"c1 valb: 5.6 check on K4 (D10) {sanity['verdict']}; power flag {status['power_flag']}; "
        f"{len(removed)} series removed (3.9 c, log them in DEVIATIONS_REV1.md); rc {rc}"
    )
    if sanity["verdict"] != "PASS":
        R.progress("c1 valb: STOP (5.6): the round stops before test")
    return rc


def power(rows, hs) -> dict:
    """5.8: power by simulation from the val-B gains of P1 and P2 (C30 halves)."""
    out = {
        "registration": "REPAIR_PREREG_REV1.md 5.8",
        "true_gains": list(CS.TRUE_GAINS),
    }
    flag = False
    for name, e in (("P1", "E1"), ("P2", "E2")):
        g = CS.finite(CS.gains(rows, e, "chas", hs=hs)) if len(rows) else pd.DataFrame()
        if len(g) < 3 or len(set(g["institution"])) < 2:
            out[name] = {"error": "fewer than three series or two institutions"}
            flag = True
            continue
        out[name] = {
            "mean_gain_valb": float(g["G"].mean()),
            **CS.power_sim(g["G"].to_numpy(np.float64), g["institution"].to_numpy()),
        }
        flag |= out[name]["flag_sd_above_1.5_or_icc_above_0.4"]
    out["flag_sd_above_1.5_or_icc_above_0.4"] = bool(flag)
    out[
        "action_if_flag"
    ] = "raise the caps to 20 and 6 before test is read and log it as a deviation (5.8)"
    return out


# ---------------------------------------------------------------------------------------------------------- test


def _copy_valb(cfg, tr, name, h):
    """Val-B forecast of a deterministic model: copied from the valb step (same model, same contexts) with its sidecar."""
    src = SC.fc_path(cfg["stage_valb"], "valb", tr, name, h, SC.DET_SEED)
    dst = SC.fc_path(cfg["stage_test"], "valb", tr, name, h, SC.DET_SEED)
    if dst.exists() and dst.with_suffix(".json").exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    shutil.copy2(src.with_suffix(".json"), dst.with_suffix(".json"))


def test_preconditions(cfg) -> dict:
    """Refuse the test step unless valb finished, the check of 5.6 on K4 (D10) passed and the power flag is clear or acted on (5.6, 5.8)."""
    d = SC.stage_dir(cfg["stage_valb"])
    f = d / "valb_status.json"
    if not f.exists():
        raise SystemExit(f"stage valb has not finished ({f} missing)")
    st = json.loads(f.read_text())
    if not st.get("complete"):
        raise SystemExit("stage valb did not complete")
    if json.loads((d / "sanity.json").read_text())["verdict"] != "PASS":
        raise SystemExit(
            "the check of 5.6 on control K4 (D10) did not pass at valb: the round stops before test"
        )
    caps = json.loads(Path(cfg["pool_file"]).read_text()).get("caps")
    if st["power_flag"] and list(caps) != [20, 6]:
        raise SystemExit(
            "5.8: the val-B SD exceeds 1.5 or the correlation exceeds 0.4; raise the caps to 20 and 6 "
            "(new pool, deviation logged) and rerun valb before test"
        )
    if st["pool_sha256"] != R.sha256_file(cfg["pool_file"]):
        raise SystemExit("the pool file changed after valb; rerun valb")
    for p, h in st["sel_sha256"].items():
        if R.sha256_file(p) != h:
            raise SystemExit(f"{p} changed after valb")
    return st


def run_test(cfg) -> int:
    """Step test (module docstring); the caller has passed rev1_lib.require_stage('test')."""
    t0 = time.time()
    st_valb = test_preconditions(cfg)
    sel = load_sel(cfg)
    sp = specs(cfg, sel)
    e2 = json.loads(Path(cfg["sel_e2"]).read_text())["choices"]
    k2 = json.loads(Path(cfg["sel_k2"]).read_text())["choices"]
    keep = [
        s["trace"]
        for s in pool(cfg)
        if s["trace"] not in st_valb["removed_before_test"]
    ]
    st = cfg["stage_test"]
    d = SC.stage_dir(st)
    sf = series_files(cfg, None)
    g = {"warm": [], "main": [], "fm": []}
    for tr in keep:
        f = sf[tr]
        if SC.kind_of(sp["dec"]) == "dec":
            g["warm"].append(
                SC.warm_job(
                    st,
                    tr,
                    SC.DEC_LOOKBACK[sp["dec"]["variant"]],
                    ["valb", "test"],
                    None,
                    f,
                )
            )
        for h in cfg["hs"]:
            for seed in cfg["seeds"]:
                g["main"].append(
                    _mk(
                        cfg,
                        st,
                        tr,
                        "dec",
                        sp["dec"],
                        h,
                        seed,
                        ["valb", "test"],
                        None,
                        f,
                    )
                )
            g["main"].append(
                _mk(
                    cfg,
                    st,
                    tr,
                    "seasonal_naive",
                    sp["seasonal_naive"],
                    h,
                    SC.DET_SEED,
                    ["test"],
                    None,
                    f,
                )
            )
            g["main"].append(
                _mk(
                    cfg,
                    st,
                    tr,
                    "theta",
                    k2[tr][str(h)]["chosen"],
                    h,
                    SC.DET_SEED,
                    ["test"],
                    None,
                    f,
                )
            )
            for n in dict.fromkeys([E1, *ALWAYS_VALB, e2[tr]]):
                g["fm"].append(
                    _mk(cfg, st, tr, n, sp[n], h, SC.DET_SEED, ["test"], None, f)
                )
                _copy_valb(cfg, tr, n, h)
            for n in ("seasonal_naive", "theta"):
                _copy_valb(cfg, tr, n, h)
    R.progress(
        f"c1 test: {len(keep)} series; {len(g['warm'])} warm, {len(g['main'])} main, {len(g['fm'])} fm jobs"
    )
    if cfg["check_weights"]:
        SC.pip_freezes(st)
        SC.check_weights_all()
    rc = _run_groups(cfg, g)
    if _stop(rc, "test"):
        return 3
    aj = arm_jobs(cfg, st, "test", None, sf, e2, keep)
    R.progress(
        f"c1 test: {len(aj)} arm jobs (weights on all val-B windows, scored on test)"
    )
    rc |= _run_arms(cfg, aj)
    rows, ws, miss = collect_arms(aj)
    rows.to_csv(d / "metrics_seed.csv", index=False)
    ws.to_csv(d / "weights.csv", index=False)
    metric_cols = [
        c
        for c in rows.columns
        if c
        not in (
            "series",
            "institution",
            "expert",
            "expert_model",
            "h",
            "seed",
            "arm",
            "fallback",
            "set_to_expert",
        )
    ]
    rows.groupby(
        ["series", "institution", "expert", "expert_model", "h", "arm"], as_index=False
    )[metric_cols].mean().to_csv(d / "metrics_series_h.csv", index=False)
    dec_diff = _dec_valb_diff(cfg, keep)
    status = {
        "registration": "REPAIR_PREREG_REV1.md 3.6, 3.7, 3.8, 3.9, 5.3; DEVIATIONS C31",
        "complete": not miss,
        "rc": rc,
        "n_series": len(keep),
        "arm_jobs_missing": miss,
        "fallbacks_3.9c": sorted(
            {
                r["series"] + " " + r["expert"] + f" h{r['h']} s{r['seed']}"
                for r in rows.to_dict("records")
                if r.get("fallback")
            }
        )
        if len(rows)
        else [],
        "arms_set_to_expert_3.9c": int(rows["set_to_expert"].sum()) if len(rows) else 0,
        "dec_valb_refit_max_abs_diff": dec_diff,
        "minutes": (time.time() - t0) / 60,
        "code_sha256": {
            f: R.sha256_file(HERE / f)
            for f in (
                "stage_c1.py",
                "c1_stats.py",
                "stage_common.py",
                "rev1_lib.py",
                "learned_gate.py",
            )
        },
    }
    SC.write_json(d / "test_status.json", status)
    R.progress(
        f"c1 test: metrics written ({len(rows)} rows), {len(miss)} arm jobs missing, rc {rc}"
    )
    return rc | (1 if miss else 0)


def _dec_valb_diff(cfg, keep) -> float | None:
    """Diagnostic: largest absolute difference between the val-B forecasts of the decomposition expert refitted at test
    and those of the valb step (0 if the fit is deterministic)."""
    m = 0.0
    for tr in keep:
        for h in cfg["hs"]:
            for seed in cfg["seeds"]:
                a = SC.fc_path(cfg["stage_valb"], "valb", tr, "dec", h, seed)
                b = SC.fc_path(cfg["stage_test"], "valb", tr, "dec", h, seed)
                if a.exists() and b.exists():
                    m = max(
                        m,
                        float(np.max(np.abs(SC.load_fc(a)["p"] - SC.load_fc(b)["p"]))),
                    )
    return m


# ---------------------------------------------------------------------------------------------------------- plan


def plan(cfg, n_series=None) -> dict:
    """Job counts and window grid (upper bounds: windows on the stride grid before the 512-point rule) from the part
    boundaries only; no series value is read."""
    n = n_series or len(pool(cfg))
    N = 6718  # hourly calendar of the pool (2023-10-09 00:00 to 2024-07-14 21:00)
    parts = R.make_parts(N)
    grid = {
        p: {
            h: len(range(max(parts[p][0] - 1, 0), parts[p][1] - h, cfg["stride"]))
            for h in cfg["hs"]
        }
        for p in ("vala", "valb", "test")
    }
    per = {p: sum(v.values()) for p, v in grid.items()}
    H, S = len(cfg["hs"]), len(cfg["seeds"])
    return {
        "series": n,
        "grid_windows_per_series_and_h": grid,
        "fm_windows": {
            "valb_step": {
                "chronos_bolt (E1)": n * (per["vala"] + per["valb"]),
                "chronos2_zs": n * (per["vala"] + per["valb"]),
                "tirex_zs": n * (per["vala"] + per["valb"]),
                "flowstate_zs": f"{n * per['vala']} + {per['valb']} per series where it is E2",
                "timesfm3_zs": f"{n * per['vala']} + {per['valb']} per series where it is E2",
            },
            "test_step": {
                "chronos_bolt (E1)": n * per["test"],
                "chronos2_zs": n * per["test"],
                "tirex_zs": n * per["test"],
                "flowstate_zs / timesfm3_zs": f"{per['test']} per series where it is E2",
            },
        },
        "jobs": {
            "valb": {
                "warm": n,
                "dec": n * H * S,
                "stat": n * H * (1 + 2 + 1),
                "fm_phase1": n * H * (2 + len(cfg["e2_candidates"]) + len(ALWAYS_VALB)),
                "fm_phase2": f"{n * H} at most (only for series whose E2 is FlowState or TimesFM-3.0 a new job runs)",
                "arms": n * H * S * 2,
            },
            "test": {
                "warm": n,
                "dec": n * H * S,
                "stat": n * H * 2,
                "fm": f"{n * H * 3} to {n * H * 4}",
                "arms": n * H * S * 2,
            },
        },
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--fm-workers", type=int, default=3)
    ap.add_argument(
        "--plan",
        action="store_true",
        help="print job counts and window grid, read nothing",
    )
    a = ap.parse_args(argv)
    cfg = default_cfg()
    cfg["workers"], cfg["fm_workers"] = a.workers, a.fm_workers
    if a.plan:
        print(json.dumps(plan(cfg), indent=1))
        return 0
    step = os.environ.get("REV1_STAGE")
    if step == "valb":
        R.require_stage("valb")  # also assert_sealed (7.5)
        return run_valb(cfg)
    if step == "test":
        R.require_stage("test")  # commit gate (7)
        return run_test(cfg)
    raise SystemExit(f"REV1_STAGE must be valb or test, not {step!r}")


if __name__ == "__main__":
    sys.exit(main())
