"""Stage D on the 25 development cells (REPAIR_PREREG_REV1.md section 4, under protocol v3 of section 3).

The step is read from the environment variable REV1_STAGE:

  dev-val   every choice of 3.4 and 3.6 on val-A only (the series is cut after val-A before preprocessing, every job
            predicts val-A only): the twelve configurations of the ten deep families per trace (h = 6, seed 42); the
            lookback of ARIMA, fractional ARIMA, Holt-Winters and Theta and the lookback and depth of XGBoost per cell
            (C13; on GEANT the lookback is 168 and windows need 168 past points, D6); the Chronos-Bolt size by mean rank over the 25 cells; the decomposition variant by mean rank over the 25
            cells with seeds 42, 123 and 2024. Writes sel_rev1_deep.json, sel_rev1_stat.json, sel_rev1_fm.json and
            sel_rev1_dec.json, each with the table of val-A scores behind the choice. The MOIRAI patch (32 or 64) is chosen
            per trace at h = 6 and seed 42 like the deep search (MOIRAI runs under .moirai-venv, D5, C26).
  dev-test  behind rev1_lib.require_stage (commit gate of section 7): the thirty benchmark models (MOIRAI under .moirai-venv by D5;
            CHA-L and CHA-LR as arms through learned_gate.py, C31) on the 25 cells with the published seeds, forecasts of val-B and test at
            stride 1, CHA-S v3 with E1 and every arm and control of 3.7 (weights on val-B, scored on test), and the
            per-cell metrics (scaled RMSE with rule 3.8, MASE, sMAPE, peak error).

Both steps build job lists for parallel.run_jobs, skip finished jobs (restartable) and write progress lines to
out/PROGRESS_REV1.md. Launch (from this folder):

  REV1_STAGE=dev-val  PYTHONPATH= ../../../../.tsfm-venv/bin/python stage_dev.py --workers N --fm-workers 3
  REV1_STAGE=dev-test PYTHONPATH= ../../../../.tsfm-venv/bin/python stage_dev.py --workers N --fm-workers 3
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rev1_lib as R  # noqa: E402
import stage_common as SC  # noqa: E402

STAGE = "dev"
SEL = {k: HERE / f"sel_rev1_{k}.json" for k in ("deep", "stat", "fm", "dec")}
STAT_CHOICE = ("arima", "farima", "holt_winters", "theta", "xgboost")  # C13
SEARCH_H, SEARCH_SEED = 6, 42  # 3.4
MOIRAI_PATCHES = (32, 64)  # 3.4, C26


# ======================================================================================================== dev-val


def stat_name(spec: dict) -> str:
    """File name of a statistical candidate, e.g. arima-L168, xgboost-L512-d3."""
    s = f"{spec['model']}-L{spec['length']}"
    return s + (f"-d{spec['max_depth']}" if "max_depth" in spec else "")


def vala_jobs(
    stage=STAGE,
    traces=R.DEV_TRACES,
    hs=SC.H_ALL,
    groups=("deep", "stat", "fm", "dec"),
    series_files=None,
    stat_models=STAT_CHOICE,
) -> dict:
    """Job lists of dev-val by group (warm, main, fm). Every job reads a series cut after val-A and predicts val-A only."""
    sf = series_files or {}
    out = {"warm": [], "main": [], "fm": []}
    mk = lambda tr, name, spec, h, seed: SC.make_job(
        stage, tr, name, spec, h, seed, ["vala"], "vala", sf.get(tr)
    )  # noqa: E731
    if "deep" in groups:
        import deep_base as DB

        for fam in SC.DEEP:
            for tr in traces:
                for k, spec in enumerate(
                    DB.sample_configs(fam, R.DEV_TRACES.index(tr)), 1
                ):
                    if not SC.lookback_allowed(tr, spec["input_chunk_length"]):
                        continue  # D6: no lookback of 512 on GEANT
                    out["main"].append(
                        mk(tr, f"{fam}-c{k:02d}", spec, SEARCH_H, SEARCH_SEED)
                    )
    if "stat" in groups:
        import stat_base as SB

        for m in stat_models:
            for tr in traces:
                for h in hs:
                    for spec in stat_candidates(m, tr):
                        out["main"].append(
                            mk(tr, stat_name(spec), spec, h, SC.DET_SEED)
                        )
    if "dec" in groups:
        for tr in dec_traces(
            traces
        ):  # D8: the variant is chosen on the traces where all three run
            for L in (168, 512):
                if SC.lookback_allowed(tr, L):
                    out["warm"].append(
                        SC.warm_job(stage, tr, L, ["vala"], "vala", sf.get(tr))
                    )
            for h in hs:
                for v in SC.DEC_VARIANTS:
                    if not SC.lookback_allowed(tr, SC.DEC_LOOKBACK[v]):
                        continue  # D6: V3 (lookback 512) does not run on GEANT; it ranks last there
                    for s in SC.DEC_SEL_SEEDS:
                        out["main"].append(mk(tr, f"dec-{v}", {"variant": v}, h, s))
    if "fm" in groups:
        for size in SC.BOLT_SIZES:  # grouped by model: a worker keeps one model loaded
            for tr in traces:
                for h in hs:
                    n = f"chronos_bolt_{size}"
                    out["fm"].append(mk(tr, n, {"model": n}, h, SC.DET_SEED))
        for (
            ps
        ) in MOIRAI_PATCHES:  # 3.4: per trace, at the h and seed of the deep search
            for tr in traces:
                spec = {"model": SC.MOIRAI, "patch_size": ps, "num_samples": 20}
                out["fm"].append(
                    mk(tr, f"moirai_zs-p{ps}", spec, SEARCH_H, SEARCH_SEED)
                )
    return out


def stat_candidates(model, trace) -> list:
    """stat_base.candidates restricted by D6 (on GEANT only the lookback 168; XGBoost still chooses its depth)."""
    import stat_base as SB

    return [c for c in SB.candidates(model) if SC.lookback_allowed(trace, c["length"])]


def vala_rmse(stage, trace, model, h, seed) -> float:
    """Scaled RMSE on the val-A windows of one forecast file (3.3 window set). inf if the job failed (no file); NaN if the
    cell has no val-A window with an observed target (the 3.3 window set is empty or all its targets are missing).
    """
    f = SC.fc_path(stage, "vala", trace, model, h, seed)
    if not f.exists():
        return float("inf")
    d = SC.load_fc(f)
    if not np.isfinite(d["y"]).any():
        return float("nan")
    return R.scaled_rmse(d["y"], d["p"])


def _assert_scorable(table) -> None:
    """D6: every cell has val-A windows with observed targets, so every cell enters the mean rank."""
    bad = [
        c
        for c, r in table.items()
        if not any(np.all(np.isfinite(v)) for v in r.values())
    ]
    assert not bad, f"cells without a scorable val-A window: {bad}"


def select_deep(stage=STAGE, traces=R.DEV_TRACES) -> dict:
    """3.4: per family and trace the configuration with the lowest val-A RMSE at h = 6, seed 42; ties to the earlier
    draw; a configuration whose fit failed is recorded and not chosen (as deep_base.search).
    """
    import deep_base as DB

    res = {}
    for fam in SC.DEEP:
        res[fam] = {}
        for tr in traces:
            cfgs = DB.sample_configs(fam, R.DEV_TRACES.index(tr))
            rows = []
            for k, spec in enumerate(cfgs, 1):
                name = f"{fam}-c{k:02d}"
                if not SC.lookback_allowed(tr, spec["input_chunk_length"]):
                    rows.append(
                        {
                            "config": k,
                            "spec": spec,
                            "vala_rmse": None,
                            "dropped": "D6: lookback 512 on GEANT",
                        }
                    )
                    continue
                rmse = vala_rmse(stage, tr, name, SEARCH_H, SEARCH_SEED)
                side = SC.fc_path(
                    stage, "vala", tr, name, SEARCH_H, SEARCH_SEED
                ).with_suffix(".json")
                meta = (
                    json.loads(side.read_text())["fit_meta"]
                    if side.exists()
                    else {"error": "fit failed (see out/dev/errors)"}
                )
                rows.append(
                    {
                        "config": k,
                        "spec": spec,
                        "vala_rmse": rmse,
                        **{
                            x: meta.get(x)
                            for x in (
                                "best_epoch",
                                "epochs_run",
                                "fit_seconds",
                                "error",
                            )
                        },
                    }
                )
            ok = [
                r
                for r in rows
                if r["vala_rmse"] is not None and np.isfinite(r["vala_rmse"])
            ]
            best = min(ok, key=lambda r: r["vala_rmse"]) if ok else None
            res[fam][tr] = {
                "chosen_config": best["config"] if ok else None,
                "chosen": best["spec"]
                if ok
                else None,  # None: no configuration has a val-A score (not run in dev-test)
                "rows": rows,
            }
    return res


def select_stat(
    stage=STAGE, traces=R.DEV_TRACES, hs=SC.H_ALL, models=STAT_CHOICE
) -> dict:
    """C13: per model and cell the candidate (lookback, and depth for XGBoost) with the lowest val-A RMSE; ties to the
    earlier candidate of stat_base.candidates (168 before 512, depth 3 before 5). Naive and seasonal-naive are fixed.
    """
    import stat_base as SB

    res = {"fixed": {m: SB.candidates(m)[0] for m in ("naive", "seasonal_naive")}}
    for m in models:
        res[m] = {}
        for tr in traces:
            res[m][tr] = {}
            for h in hs:
                rows = [
                    {
                        "spec": c,
                        "vala_rmse": vala_rmse(stage, tr, stat_name(c), h, SC.DET_SEED),
                    }
                    for c in stat_candidates(m, tr)
                ]
                ok = [r for r in rows if np.isfinite(r["vala_rmse"])]
                res[m][tr][str(h)] = {
                    "chosen": min(ok, key=lambda r: r["vala_rmse"])["spec"]
                    if ok
                    else None,
                    "rows": rows,
                }
    return res


def select_bolt(stage=STAGE, traces=R.DEV_TRACES, hs=SC.H_ALL) -> dict:
    """3.6: Chronos-Bolt size by mean rank of the val-A RMSE over the cells, ties to the smaller size."""
    order = [f"chronos_bolt_{s}" for s in SC.BOLT_SIZES]
    table = {
        f"{tr}|h{h}": {m: [vala_rmse(stage, tr, m, h, SC.DET_SEED)] for m in order}
        for tr in traces
        for h in hs
    }
    _assert_scorable(table)
    sel = SC.mean_rank_select(table, order)
    return {
        "chronos_bolt": {
            "chosen": sel["chosen"],
            "rule": "3.6: mean rank over the cells of the val-A scaled RMSE, ties to the smaller size",
            **sel,
        }
    }


def select_moirai(stage=STAGE, traces=R.DEV_TRACES) -> dict:
    """3.4, C26: MOIRAI patch per trace with the lowest val-A RMSE at h = 6 and seed 42; ties to 32."""
    res = {}
    for tr in traces:
        rows = [
            {
                "patch_size": ps,
                "vala_rmse": vala_rmse(
                    stage, tr, f"moirai_zs-p{ps}", SEARCH_H, SEARCH_SEED
                ),
            }
            for ps in MOIRAI_PATCHES
        ]
        ok = [r for r in rows if np.isfinite(r["vala_rmse"])]
        res[tr] = {
            "chosen": min(ok, key=lambda r: r["vala_rmse"])["patch_size"]
            if ok
            else None,
            "rows": rows,
        }
    return {
        "moirai_zs": {
            "rule": "3.4: per trace, val-A RMSE at h = 6, seed 42, ties to 32",
            "choices": res,
        }
    }


def dec_traces(traces=R.DEV_TRACES) -> list:
    """D8: traces on which all three variants run (every trace but GEANT)."""
    return [
        tr
        for tr in traces
        if all(SC.lookback_allowed(tr, L) for L in SC.DEC_LOOKBACK.values())
    ]


def select_dec(stage=STAGE, traces=None, hs=SC.H_ALL) -> dict:
    """3.6: decomposition variant by mean rank over the cells of the val-A RMSE averaged over seeds 42, 123, 2024; ties to
    the lower number."""
    order = list(SC.DEC_VARIANTS)
    traces = dec_traces() if traces is None else traces
    table = {
        f"{tr}|h{h}": {
            v: [vala_rmse(stage, tr, f"dec-{v}", h, s) for s in SC.DEC_SEL_SEEDS]
            for v in order
        }
        for tr in traces
        for h in hs
    }
    _assert_scorable(table)
    sel = SC.mean_rank_select(table, order)
    return {
        "chosen": sel["chosen"],
        "seeds": list(SC.DEC_SEL_SEEDS),
        "rule": "3.6 with D8: mean rank over the 20 cells of the traces where every variant runs, ties to the lower number",
        "cells_used": sorted(table),
        "geant_fallback": {
            tr: SC.dec_variant_for(tr, sel["chosen"]) for tr in R.DEV_TRACES
        },
        **sel,
        "per_seed": table,
    }


def run_dev_val(workers, fm_workers) -> int:
    R.require_stage("dev-val")
    SC.pip_freezes(STAGE)
    J = vala_jobs()
    R.progress(
        f"dev-val: {len(J['warm'])} warm, {len(J['main'])} main, {len(J['fm'])} fm jobs"
    )
    SC.check_weights_all()  # 3.1, before the first foundation-model job
    R.progress("dev-val: weight hashes checked")
    rc = SC.run_jobs(J["warm"], workers)
    # main and foundation-model groups at the same time (two pools of worker processes)
    res = {}
    th = threading.Thread(
        target=lambda: res.__setitem__("fm", SC.run_jobs(J["fm"], fm_workers))
    )
    th.start()
    rc |= SC.run_jobs(J["main"], workers)
    th.join()
    rc |= res.get("fm", 1)
    note = {
        "registration": "REPAIR_PREREG_REV1.md 3.4, 3.6; DEVIATIONS_REV1.md C13, C14, C16, C26, C27, D5, D6",
        "read": "train and val-A only (series cut after val-A)",
    }
    SC.write_json(SEL["deep"], {**note, "choices": select_deep()})
    SC.write_json(SEL["stat"], {**note, "choices": select_stat()})
    SC.write_json(
        SEL["fm"],
        {**note, **select_bolt(), **select_moirai()},
    )
    SC.write_json(SEL["dec"], {**note, **select_dec()})
    R.progress(f"dev-val: selection files written; rc {rc}")
    return rc


# ======================================================================================================= dev-test


def load_sel() -> dict:
    missing = [str(p) for p in SEL.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"selection files missing: {missing}")
    return {k: json.loads(p.read_text()) for k, p in SEL.items()}


def benchmark_spec(sel, model, trace, h) -> dict | None:
    """The spec of a benchmark row in one cell from the selection files (None if every candidate failed on val-A)."""
    if model in ("naive", "seasonal_naive"):
        return sel["stat"]["choices"]["fixed"][model]
    if model in STAT_CHOICE:
        return sel["stat"]["choices"][model][trace][str(h)]["chosen"]
    if model in SC.DEEP:
        return sel["deep"]["choices"][model][trace]["chosen"]
    if model == "chronos_bolt":
        return {"model": sel["fm"]["chronos_bolt"]["chosen"]}
    if model == "dec":
        return {
            "variant": SC.dec_variant_for(trace, sel["dec"]["chosen"])
        }  # D8: V2 on GEANT if V3 is chosen
    if model == SC.MOIRAI:
        ps = sel["fm"]["moirai_zs"]["choices"][trace]["chosen"]
        return (
            None
            if ps is None
            else {"model": SC.MOIRAI, "patch_size": ps, "num_samples": 20}
        )
    return {"model": model}


def dev_test_jobs(sel, stage=STAGE, traces=R.DEV_TRACES, hs=SC.H_ALL, stride=1) -> dict:
    """Job lists of dev-test (warm, main, fm). Every model forecasts val-B and test at stride 1 (3.9 a). The zero-shot
    foundation models get one job per part so that a slow model is split over several workers.
    """
    out = {"warm": [], "main": [], "fm": [], "skipped": []}
    for tr in traces:
        L = SC.DEC_LOOKBACK[SC.dec_variant_for(tr, sel["dec"]["chosen"])]
        out["warm"].append(SC.warm_job(stage, tr, L, ["valb", "test"]))
    fm_order = SC.FM_RUN
    for model in SC.STAT + SC.DEEP + ["dec"]:
        for tr in traces:
            for h in hs:
                spec = benchmark_spec(sel, model, tr, h)
                if spec is None:
                    out["skipped"].append(
                        f"{tr} {model} h{h}: every val-A candidate failed"
                    )
                    continue
                assert model != "dec" or SC.lookback_allowed(
                    tr, SC.DEC_LOOKBACK[spec["variant"]]
                )
                for s in SC.seeds_of(model):
                    out["main"].append(
                        SC.make_job(
                            stage,
                            tr,
                            model,
                            spec,
                            h,
                            s,
                            ["valb", "test"],
                            stride=stride,
                        )
                    )
    for model in fm_order:  # grouped by model: a worker keeps one model loaded
        for tr in traces:
            for h in hs:
                if not SC.runs_on(tr, model):
                    out["skipped"].append(
                        f"{tr} {model} h{h}: {SC.NOT_RUN[(tr, model)]}"
                    )
                    continue
                spec = benchmark_spec(sel, model, tr, h)
                if spec is None:
                    out["skipped"].append(f"{tr} {model} h{h}: no val-A choice")
                    continue
                for s in SC.seeds_of(model):
                    # chronos_ft is fitted: one job for both parts; zero-shot models: one job per part (split over workers)
                    for parts in (
                        [["valb", "test"]]
                        if model == "chronos_ft"
                        else [["valb"], ["test"]]
                    ):
                        out["fm"].append(
                            SC.make_job(
                                stage, tr, model, spec, h, s, parts, stride=stride
                            )
                        )
    return out


def arms_all(stage=STAGE, traces=R.DEV_TRACES, hs=SC.H_ALL, mode="test") -> list:
    """CHA-S v3 with E1 and every arm and control of 3.7 for each cell and decomposition seed; returns failures."""
    fails = []
    for tr in traces:
        for h in hs:
            for s in SC.SEEDS:
                try:
                    res = SC.mixture_arms(stage, tr, h, s, mode=mode)
                    SC.save_arms(stage, tr, h, s, res)
                except (
                    Exception
                ) as e:  # noqa: BLE001  (3.9 c: reported, the cell stays without that arm)
                    fails.append(f"{tr} h{h} s{s}: {e!r}")
                    R.progress(f"arms failed {tr} h{h} s{s}: {e!r}")
    return fails


def run_dev_test(workers, fm_workers) -> int:
    R.require_stage("dev-test")
    SC.pip_freezes(STAGE)
    sel = load_sel()
    J = dev_test_jobs(sel)
    for s in J["skipped"]:
        R.progress(f"dev-test skipped: {s}")
    R.progress(
        f"dev-test: {len(J['warm'])} warm, {len(J['main'])} main, {len(J['fm'])} fm jobs"
    )
    rc = SC.run_jobs(J["warm"], workers)
    rc |= SC.run_jobs(J["main"], workers)
    SC.check_weights_all()  # 3.1, before the first foundation-model job
    R.progress("dev-test: weight hashes checked")
    rc |= SC.run_jobs(J["fm"], fm_workers)
    fails = arms_all()
    import analyze_dev as A

    m_seed, _, missing = A.collect("dev")
    d = SC.stage_dir(STAGE)
    m_seed.to_csv(d / "metrics_seed.csv", index=False)
    A.cell_means(m_seed).to_csv(d / "metrics_cells.csv", index=False)
    SC.write_json(
        d / "dev_test_status.json",
        {"rc": rc, "arms_failed": fails, "skipped": J["skipped"], "missing": missing},
    )
    R.progress(
        f"dev-test: metrics written ({len(m_seed)} rows), {len(fails)} arm failures, rc {rc}"
    )
    return rc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--fm-workers", type=int, default=3)
    a = ap.parse_args(argv)
    step = os.environ.get("REV1_STAGE")
    if step == "dev-val":
        return run_dev_val(a.workers, a.fm_workers)
    if step == "dev-test":
        return run_dev_test(a.workers, a.fm_workers)
    raise SystemExit(f"REV1_STAGE must be dev-val or dev-test, not {step!r}")


if __name__ == "__main__":
    sys.exit(main())
