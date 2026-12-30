"""Stage C2: the AI-inference traces at five horizons (REPAIR_PREREG_REV1.md section 6, descriptive; protocol v3 of
section 3; DEVIATIONS_REV1.md D1, D3, C4, C5, C9, C13).

Series: rev1_lib.AI_TRACES (BurstGPT segments 1, 2 and 3 at one hour and at five minutes, Azure LLM 2024 conv and code
at five minutes, Alibaba PAI at one hour). Horizons 1, 3, 6, 12, 24 steps; the decomposition expert runs seeds 42, 123
and 2024, deterministic models seed 42. Windows at stride 1 on the hourly traces and 12 on the five-minute traces (one
origin per hour, D11; --stride-1h and --stride-5min override it, which must then be logged as a deviation) whose h
targets lie in one part and that have 512 gap-free past points (3.3), 1,024 on the five-minute traces
(D3). Foundation models get min(their maximum context, the gap-free history), so the context is capped by the series.
The seasonal period is one day in steps (24 or 288).

Models: the rows of tables/tab-crossdomain.tex of the paper: CHA-S with E1 (Chronos-Bolt of the size chosen in stage D,
decomposition variant of stage D), Chronos-Bolt alone, Chronos-2, TiRex, FlowState, TimesFM-3.0, Theta, ARIMA, naive and
seasonal-naive. On the five-minute traces the decomposition expert (dec_period.py), seasonal-naive and Theta
(c2_models.py) use the period 288 and the lookback 1,024 (D3). Theta and ARIMA choose their lookback (168 or 512) on
val-A per trace and horizon (3.3, C13; on the five-minute traces Theta's lookback is 1,024 by D3), written to
out/c2/sel_c2_stat.json (not a sel_rev1_* file: C2 binds nothing of C1). Every arm and control of 3.7 is formed by
stage_common.mixture_arms as in stage D (K3 series ids 6 to 14 in the order of AI_TRACES, C39), except the two
learned-weight arms CHA-L and CHA-LR, which are not run in C2 (D11).

Analysis (--analyze, also run at the end): per trace and horizon the scaled RMSE of every model (3.8) and the other
metrics, the gain of CHA-S over its expert with moving-block bootstrap intervals over the scored windows (block 24 steps,
sensitivities h, 2h and, on five-minute traces, 288; D1; converted to windows at the stride of the trace), weights, every arm against the expert. No pooled inference.
Outputs under out/c2/.

Gate: rev1_lib.STAGES has no name for C2; the stage runs under REV1_STAGE=dev-test, the name the library gives to
descriptive work that reads test parts of development data (commit gate of section 7).
  run_c.sh c2 [workers] [fm-workers]          (REV1_STAGE=dev-test stage_c2.py)
  run_c.sh analyze-c2                         (REV1_STAGE=dev-test stage_c2.py --analyze)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c2_models as CM  # noqa: E402
import rev1_lib as R  # noqa: E402
import stage_common as SC  # noqa: E402

STAGE = "c2"
TRACES = R.AI_TRACES
HS = SC.H_ALL
DEC_SEEDS = (42, 123, 2024)  # section 6: three seeds
SERIES_ID = {
    t: 6 + i for i, t in enumerate(TRACES)
}  # K3 generator ids (C9 gives 1 to 5 to the development traces)
FM_MODELS = ("chronos_bolt", "chronos2_zs", "tirex_zs", "flowstate_zs", "timesfm3_zs")
STAT_CHOICE = ("arima", "theta")
SEL_FILE = R.OUT / STAGE / "sel_c2_stat.json"
LOOKBACK_5MIN = 1024  # D3
STRIDES = {
    24: 1,
    288: 12,
}  # D11: window stride per resolution (steps per day -> stride)
TABLE_MODELS = ("chas", *FM_MODELS, "theta", "arima", "naive", "seasonal_naive")
# lengths (steps) of the traces from rev1_lib.load_raw (cha-s-ieee/checks/build_core.md; PAI counted by this builder)
N_STEPS = {
    "burstgpt_s1_1h": 1464,
    "burstgpt_s1_5min": 17568,
    "burstgpt_s2_1h": 1440,
    "burstgpt_s2_5min": 17280,
    "burstgpt_s3_1h": 2640,
    "burstgpt_s3_5min": 31680,
    "azure_conv_5min": 2016,
    "azure_code_5min": 2016,
    "alibaba_pai_1h": 1655,
}


def period_of(trace) -> int:
    """Section 6: one day in steps."""
    return 288 if trace.endswith("_5min") else 24


def need_of(trace) -> int:
    """3.3 and D3: gap-free past points of a scored window."""
    return LOOKBACK_5MIN if period_of(trace) == 288 else SC.NEED


def five_min(trace) -> bool:
    return period_of(trace) == 288


# ------------------------------------------------------------------------------------------------------------ jobs


def stride_of(trace, strides=None) -> int:
    """D11: window stride by resolution (default 1 on hourly traces, 12 on five-minute traces: one origin per hour)."""
    return int((strides or STRIDES)[period_of(trace)])


def _mk(trace, name, spec, h, seed, parts, mask, strides, module=None, stage=STAGE):
    j = SC.make_job(
        stage,
        trace,
        name,
        spec,
        h,
        seed,
        parts,
        mask,
        None,
        stride=stride_of(trace, strides),
        need=need_of(trace),
    )
    if module:
        j["module"] = module
    return j


def stat_candidates(model, trace) -> list:
    """3.3, C13: lookback 168 or 512 chosen on val-A (Theta on the five-minute traces is fixed at 1,024 by D3)."""
    import stat_base as SB

    if model == "theta" and five_min(trace):
        return []
    return SB.candidates(model)


def vala_jobs(traces=TRACES, hs=HS, strides=None) -> list:
    out = []
    for tr in traces:
        for m in STAT_CHOICE:
            for c in stat_candidates(m, tr):
                for h in hs:
                    out.append(
                        _mk(
                            tr,
                            f"{m}-L{c['length']}",
                            c,
                            h,
                            SC.DET_SEED,
                            ["vala"],
                            "vala",
                            strides,
                        )
                    )
    return out


def select_stat(traces=TRACES, hs=HS) -> dict:
    """Per trace, model and horizon the candidate with the lowest val-A scaled RMSE; ties to the earlier (168)."""
    out = {}
    for m in STAT_CHOICE:
        out[m] = {}
        for tr in traces:
            out[m][tr] = {}
            cands = stat_candidates(m, tr)
            for h in hs:
                rows = []
                for c in cands:
                    f = SC.fc_path(
                        STAGE, "vala", tr, f"{m}-L{c['length']}", h, SC.DET_SEED
                    )
                    v = float("inf")
                    if f.exists():
                        d = SC.load_fc(f)
                        v = (
                            R.scaled_rmse(d["y"], d["p"])
                            if np.isfinite(d["y"]).any()
                            else float("nan")
                        )
                    rows.append({"spec": c, "vala_rmse": v})
                ok = [r for r in rows if np.isfinite(r["vala_rmse"])]
                out[m][tr][str(h)] = {
                    "chosen": min(ok, key=lambda r: r["vala_rmse"])["spec"]
                    if ok
                    else None,
                    "rows": rows,
                }
    return out


def model_spec(model, trace, h, sel, stat_sel):
    """Spec and module of a C2 model on one trace and horizon (None if its val-A choice failed)."""
    P = period_of(trace)
    if model == "dec":
        if P == 288:
            return {
                "variant": sel["dec"]["chosen"],
                "lookback": LOOKBACK_5MIN,
                "period": P,
            }, "dec_period"
        return {"variant": SC.dec_variant_for(trace, sel["dec"]["chosen"])}, None
    if model == "chronos_bolt":
        return {"model": sel["fm"]["chronos_bolt"]["chosen"]}, None
    if model in FM_MODELS:
        return {"model": model}, None
    if model == "naive":
        return {"model": "naive", "length": 168}, None
    if model == "seasonal_naive":
        if P == 288:
            return {
                "model": "seasonal_naive",
                "length": LOOKBACK_5MIN,
                "period": P,
            }, "c2_models"
        return {"model": "seasonal_naive", "length": 168}, None
    if model == "theta" and P == 288:
        return {"model": "theta", "length": LOOKBACK_5MIN, "period": P}, "c2_models"
    if model in STAT_CHOICE:
        return stat_sel[model][trace][str(h)]["chosen"], None
    raise KeyError(model)


def main_jobs(sel, stat_sel, traces=TRACES, hs=HS, strides=None) -> dict:
    """Jobs of the valb and test forecasts (warm, main, fm) and the list of skipped ones."""
    out = {"warm": [], "main": [], "fm": [], "skipped": []}
    for tr in traces:
        spec, _ = model_spec("dec", tr, 1, sel, stat_sel)
        L = spec.get("lookback", SC.DEC_LOOKBACK[spec["variant"]])
        if five_min(tr):
            out["warm"].append(
                CM.warm_period_job(
                    STAGE,
                    tr,
                    L,
                    period_of(tr),
                    ["valb", "test"],
                    need_of(tr),
                    stride=stride_of(tr, strides),
                )
            )
        else:
            out["warm"].append(SC.warm_job(STAGE, tr, L, ["valb", "test"]))
        for h in hs:
            for model in (
                "dec",
                "naive",
                "seasonal_naive",
                "theta",
                "arima",
                *FM_MODELS,
            ):
                spec, mod = model_spec(model, tr, h, sel, stat_sel)
                if spec is None:
                    out["skipped"].append(f"{tr} {model} h{h}: no val-A choice")
                    continue
                if model == "dec":
                    for s in DEC_SEEDS:
                        out["main"].append(
                            _mk(
                                tr,
                                "dec",
                                spec,
                                h,
                                s,
                                ["valb", "test"],
                                None,
                                strides,
                                mod,
                            )
                        )
                elif model in FM_MODELS:
                    for part in ("valb", "test"):
                        out["fm"].append(
                            _mk(
                                tr,
                                model,
                                spec,
                                h,
                                SC.DET_SEED,
                                [part],
                                None,
                                strides,
                                mod,
                            )
                        )
                else:
                    out["main"].append(
                        _mk(
                            tr,
                            model,
                            spec,
                            h,
                            SC.DET_SEED,
                            ["valb", "test"],
                            None,
                            strides,
                            mod,
                        )
                    )
    return out


def arm_job(job) -> str:
    """CHA-S with E1 and every arm and control of 3.7 for one trace, horizon and seed (weights on val-B, scored on test)."""
    if Path(job["out"]).exists():
        return "skipped"
    SC._GATE_STATE["mod"] = None  # D11: CHA-L and CHA-LR are not run in stage C2
    res = SC.mixture_arms(
        STAGE,
        job["trace"],
        job["h"],
        job["seed"],
        mode="test",
        series_id=job["series_id"],
    )
    SC.save_arms(STAGE, job["trace"], job["h"], job["seed"], res)
    series, parts, info, index = SC.load_series(job["trace"])
    ctx = dict(series=series, parts=parts, info=info, index=index)
    rows = []
    for k, p in res["fc"].items():
        row = {
            "trace": job["trace"],
            "h": job["h"],
            "seed": job["seed"],
            "model": k if k in ("chas", "cha_l", "cha_lr") else f"arm:{k}",
        }
        row.update(SC.file_metrics(res["y"], p, t=res["t"], **ctx))
        if k == "chas" and res["q_chas"] is not None:
            row.update(SC.quantile_metrics(res["y"], res["q_chas"]))
        rows.append(row)
    w = {
        k: (
            float(np.mean(v)) if isinstance(v, (list, np.ndarray)) and k != "lsq" else v
        )
        for k, v in res["weights"].items()
    }
    SC.write_json(
        job["out"],
        {
            "rows": rows,
            "weights": {"trace": job["trace"], "h": job["h"], "seed": job["seed"], **w},
            "missing": res["missing"],
        },
    )
    return "done"


def arm_jobs(traces=TRACES, hs=HS) -> list:
    return [
        {
            "name": f"arms {tr} h{h} s{s}",
            "out": str(SC.stage_dir(STAGE) / "armrows" / f"{tr}__h{h}__s{s}.json"),
            "trace": tr,
            "h": h,
            "seed": s,
            "series_id": SERIES_ID[tr],
        }
        for tr in traces
        for h in hs
        for s in DEC_SEEDS
    ]


def _groups(groups, workers, fm_workers) -> int:
    rc = CM.run_jobs(groups["warm"], workers)
    res = {}
    th = threading.Thread(
        target=lambda: res.__setitem__("fm", CM.run_jobs(groups["fm"], fm_workers))
    )
    th.start()
    rc |= CM.run_jobs(groups["main"], workers)
    th.join()
    return rc | res.get("fm", 1)


def load_sel() -> dict:
    out = {}
    for k in ("dec", "fm"):
        p = HERE / f"sel_rev1_{k}.json"
        if not p.exists():
            raise SystemExit(
                f"stage C2 needs the choice of stage D in {p}; it is missing"
            )
        out[k] = json.loads(p.read_text())
    return out


def run(workers, fm_workers, strides=None, traces=TRACES) -> int:
    strides = strides or STRIDES
    t0 = time.time()
    sel = load_sel()
    SC.pip_freezes(STAGE)
    va = vala_jobs(traces, strides=strides)
    R.progress(f"c2: {len(va)} val-A selection jobs (ARIMA and Theta lookback, C13)")
    rc = CM.run_jobs(va, workers)
    stat_sel = select_stat(traces)
    SC.write_json(
        SEL_FILE,
        {
            "registration": "REPAIR_PREREG_REV1.md 3.3, section 6; DEVIATIONS C13, D3",
            "choices": stat_sel,
        },
    )
    g = main_jobs(sel, stat_sel, traces, strides=strides)
    for s in g["skipped"]:
        R.progress(f"c2 skipped: {s}")
    R.progress(
        f"c2: {len(g['warm'])} warm, {len(g['main'])} main, {len(g['fm'])} fm jobs"
    )
    SC.check_weights_all()  # 3.1
    rc |= _groups(g, workers, fm_workers)
    import parallel
    import stage_c2

    aj = arm_jobs(traces)
    rc |= parallel.run_jobs(aj, stage_c2.arm_job, n_workers=workers, threads=2)
    analyze(traces, strides=strides)
    SC.write_json(
        SC.stage_dir(STAGE) / "c2_status.json",
        {
            "rc": rc,
            "skipped": g["skipped"],
            "minutes": (time.time() - t0) / 60,
            "strides": {str(k): v for k, v in strides.items()},
        },
    )
    R.progress(f"c2: done, rc {rc}")
    return rc


# -------------------------------------------------------------------------------------------------------- analysis


def _arms_npz(tr, h):
    out = []
    for s in DEC_SEEDS:
        f = SC.stage_dir(STAGE) / "arms" / f"{tr}__{SC.EXPERT_E1}__dec__h{h}__s{s}.npz"
        if f.exists():
            with np.load(f) as z:
                out.append(
                    {
                        "y": z["y"],
                        "t": z["t"],
                        "fc": {"expert": z["fc_expert"], "chas": z["fc_chas"]},
                    }
                )
    return out


def blocks_c2(trace, h, strides=None) -> dict:
    """D1: block of 24 steps, sensitivities h and 2h, and one day (288) on the five-minute traces, converted from steps to
    scored windows at the stride of the trace (D11; as C37 does in C1): at stride 12, 24 steps are 2 windows and 288 are
    24."""
    st = stride_of(trace, strides)
    c = lambda k: max(1, -(-int(k) // st))  # noqa: E731
    b = {"b24": c(24), "bh": c(h), "b2h": c(2 * h)}
    if five_min(trace):
        b["b288"] = c(288)
    return b


def analyze(traces=TRACES, hs=HS, strides=None) -> dict:
    """Tables of C2 (module docstring); runs on partial results and lists what is missing."""
    import analyze_dev as A

    d = SC.stage_dir(STAGE)
    td = d / "tables"
    td.mkdir(parents=True, exist_ok=True)
    rows, ws, missing = [], [], []
    for tr in traces:
        series, parts, info, index = SC.load_series(tr)
        ctx = dict(series=series, parts=parts, info=info, index=index)
        for h in hs:
            for m in ("dec", "naive", "seasonal_naive", "theta", "arima", *FM_MODELS):
                for s in DEC_SEEDS if m == "dec" else (SC.DET_SEED,):
                    r = SC.eval_rows(STAGE, "test", tr, m, h, s)
                    if r is None:
                        missing.append(f"forecast {tr} {m} h{h} s{s}")
                        continue
                    row = {"trace": tr, "h": h, "seed": s, "model": m}
                    row.update(SC.file_metrics(r["y"], r["p"], t=r["t"], **ctx))
                    if r["q"] is not None:
                        row.update(SC.quantile_metrics(r["y"], r["q"]))
                    rows.append(row)
            for s in DEC_SEEDS:
                f = d / "armrows" / f"{tr}__h{h}__s{s}.json"
                if not f.exists():
                    missing.append(f"arms {tr} h{h} s{s}")
                    continue
                a = json.loads(f.read_text())
                rows += a["rows"]
                ws.append(a["weights"])
    m = pd.DataFrame(rows)
    if m.empty:
        SC.write_json(td / "missing.json", {"missing": missing})
        return {}
    m.to_csv(td / "metrics_seed.csv", index=False)
    cells = A.cell_means(m.assign(dec=""))
    cells.to_csv(td / "metrics_models.csv", index=False)
    ws = pd.DataFrame(ws)
    ws.to_csv(td / "weights.csv", index=False)
    cr = cells[cells["model"].isin(TABLE_MODELS)].pivot_table(
        index=["h", "model"], columns="trace", values="rmse"
    )
    cr.to_csv(td / "crossdomain_rmse.csv")
    gain = []
    for tr in traces:
        for h in hs:
            al = _arms_npz(tr, h)
            if not al:
                continue
            rr = A.gain_rows(al)
            n = rr[:, 0].sum()
            g = {
                "trace": tr,
                "h": h,
                "n_seeds": len(al),
                "n_windows": len(rr),
                "R_expert": float(np.sqrt(rr[:, 1].sum() / n)),
                "R_chas": float(np.mean(np.sqrt(rr[:, 2:].sum(0) / n))),
                "G": A.gain_stat(rr),
            }
            for bk, b in blocks_c2(tr, h, strides).items():
                g[f"lo_{bk}"], g[f"hi_{bk}"] = R.block_bootstrap(
                    rr, A.gain_stat, b, n=A.N_BOOT, level=A.LEVEL
                )
            wt = ws[(ws["trace"] == tr) & (ws["h"] == h)] if len(ws) else ws
            g["weight_mean"] = float(wt["chas"].mean()) if len(wt) else None
            gain.append(g)
    gdf = pd.DataFrame(gain)
    gdf.to_csv(td / "gain_chas.csv", index=False)
    arm = m[m["model"].str.startswith("arm:") | m["model"].isin(["chas"])]
    if len(arm):
        am = arm.groupby(["trace", "h", "model"], as_index=False)["rmse"].mean()
        ex = am[am["model"] == "arm:expert"].set_index(["trace", "h"])["rmse"]
        am["G_vs_expert"] = [
            100 * (ex.loc[(t, h)] - v) / ex.loc[(t, h)]
            for t, h, v in zip(am["trace"], am["h"], am["rmse"])
        ]
        am.to_csv(td / "arms_vs_expert.csv", index=False)
    S = {
        "registration": "REPAIR_PREREG_REV1.md section 6 (descriptive), D1, D3",
        "missing": len(missing),
        **{f"G.{r['trace']}.h{r['h']}": r["G"] for r in gain},
        **{f"G.{r['trace']}.h{r['h']}.b24": [r["lo_b24"], r["hi_b24"]] for r in gain},
        **{
            f"rmse_h6.{t}.{mm}": v
            for (hh, mm), row in cr.iterrows()
            if hh == 6
            for t, v in row.items()
        },
    }
    SC.write_json(d / "summary_c2.json", S)
    SC.write_json(td / "missing.json", {"n_missing": len(missing), "missing": missing})
    print(
        f"stage_c2 analyze: {len(m)} rows, {len(gain)} gain cells, {len(missing)} missing"
    )
    return S


# ------------------------------------------------------------------------------------------------------------ plan


def plan(strides=None) -> dict:
    """Job counts and the window grid (upper bound before the context rule) from the trace lengths; reads no value."""
    fm, va, rows = 0, 0, {}
    for tr in TRACES:
        parts = R.make_parts(N_STEPS[tr])
        w = {
            p: sum(
                len(
                    range(
                        max(parts[p][0] - 1, 0), parts[p][1] - h, stride_of(tr, strides)
                    )
                )
                for h in HS
            )
            for p in ("vala", "valb", "test")
        }
        rows[tr] = {
            "period": period_of(tr),
            "need": need_of(tr),
            "stride": stride_of(tr, strides),
            "windows_all_h": w,
        }
        fm += w["valb"] + w["test"]
        va += w["vala"] * sum(len(stat_candidates(m, tr)) for m in STAT_CHOICE)
    n, H = len(TRACES), len(HS)
    return {
        "traces": rows,
        "fm_windows_per_model": fm,
        "arima_theta_vala_windows": va,
        "jobs": {
            "vala": sum(
                len(stat_candidates(m, tr)) for tr in TRACES for m in STAT_CHOICE
            )
            * H,
            "warm": n,
            "dec": n * H * len(DEC_SEEDS),
            "stat": n * H * 4,
            "fm": n * H * len(FM_MODELS) * 2,
            "arms": n * H * len(DEC_SEEDS),
        },
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--fm-workers", type=int, default=3)
    ap.add_argument(
        "--stride-1h",
        type=int,
        default=STRIDES[24],
        help="window stride on hourly traces (D11: 1)",
    )
    ap.add_argument(
        "--stride-5min",
        type=int,
        default=STRIDES[288],
        help="window stride on 5-minute traces (D11: 12)",
    )
    ap.add_argument("--analyze", action="store_true", help="tables only")
    ap.add_argument(
        "--plan", action="store_true", help="job counts and window grid, reads nothing"
    )
    a = ap.parse_args(argv)
    strides = {24: a.stride_1h, 288: a.stride_5min}
    if strides != STRIDES:
        R.progress(f"c2: strides {strides} differ from D11 {STRIDES}: log a deviation")
    if a.plan:
        print(json.dumps(plan(strides), indent=1))
        return 0
    if os.environ.get("REV1_STAGE") != "dev-test":
        raise SystemExit(
            "stage C2 runs under REV1_STAGE=dev-test (rev1_lib.STAGES has no name of its own)"
        )
    R.require_stage("dev-test")
    if a.analyze:
        analyze(strides=strides)
        return 0
    return run(a.workers, a.fm_workers, strides)


if __name__ == "__main__":
    sys.exit(main())
