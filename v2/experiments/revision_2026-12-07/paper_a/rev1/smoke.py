"""Smoke test of the whole REV1 pipeline (REPAIR_PREREG_REV1.md section 7, gate 2; REV1_STAGE=smoke).

On ONE development cell (CESNET, h = 6; GEANT, the registered cell, has no val-B window under 3.3) and on train, val-A and val-B only (the series is cut after val-B before
preprocessing; no test part is read): one fit and one val-B forecast of every runnable benchmark model with its published
or first configuration (MOIRAI with patch 32 under .moirai-venv, D5; CHA-L and CHA-LR have no module), the three decomposition variants, the arms
and controls of 3.7 with the weight fitted on the first half of val-B and scored on the second, one pass of analyze_dev
on that output, and ARIMA and fractional ARIMA under the second interpreter (D4).

Then the timing probe of the parallel runner (BUILD_SPEC): the same 12 decomposition fits (V2; CESNET and GEANT; h 6 and
24; seeds 42, 123, 2024; train and val-A only) with 1, 3 and 6 workers.

  REV1_STAGE=smoke PYTHONPATH= ../../../../.tsfm-venv/bin/python smoke.py [--workers 3] [--fm-workers 3] [--skip-probe]
Writes out/smoke/smoke_report.json and out/smoke/probe.json.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rev1_lib as R  # noqa: E402
import stage_common as SC  # noqa: E402

STAGE = "smoke"
# The registered cell was GEANT, h = 6; under 3.3 GEANT has no val-B window with 512 gap-free past points (a 32-step gap
# at index 1935 in val-A restarts its history), so the smoke test runs on CESNET, h = 6 (no gap) unless --trace says so.
TRACE, H, SEED, MASK = "cesnet", 6, 42, "valb"
PROBE_TRACES, PROBE_H = ("cesnet", "geant"), (6, 24)


def first_specs() -> dict:
    """Published or first configuration of every runnable benchmark row (file name -> spec)."""
    import deep_base as DB

    ti = R.DEV_TRACES.index(TRACE)
    specs = {
        m: {"model": m, "length": 168}
        for m in ("naive", "seasonal_naive", "arima", "farima", "holt_winters", "theta")
    }
    specs["xgboost"] = {
        "model": "xgboost",
        "length": 168,
        "max_depth": 5,
    }  # grid.MODEL_CONFIGS: max_depth 5
    for fam in SC.DEEP:
        specs[fam] = DB.published(fam, ti)
    for m in SC.FM_RUN:
        specs[m] = {
            "model": "chronos_bolt_small" if m == "chronos_bolt" else m
        }  # published size: small
    specs[SC.MOIRAI] = {
        "model": SC.MOIRAI,
        "patch_size": 32,
        "num_samples": 20,
    }  # grid.MODEL_CONFIGS: patch 32
    for v in SC.DEC_VARIANTS:
        if SC.lookback_allowed(TRACE, SC.DEC_LOOKBACK[v]):  # D6: no V3 on GEANT
            specs[f"dec-{v}"] = {"variant": v}
    return specs


def smoke_jobs(specs) -> dict:
    out = {
        "warm": [
            SC.warm_job(STAGE, TRACE, L, ["valb"], MASK)
            for L in (168, 512)
            if SC.lookback_allowed(TRACE, L)
        ],
        "main": [],
        "fm": [],
    }
    for name, spec in specs.items():
        if not SC.runs_on(TRACE, name):
            continue  # D9: TTM is not run on GEANT
        j = SC.make_job(STAGE, TRACE, name, spec, H, SEED, ["valb"], MASK)
        out["fm" if j["kind"] in ("fm", "moirai") else "main"].append(j)
    return out


def report(specs, arm_fails) -> dict:
    """Per model: wall seconds of the job, val-B scaled RMSE on the second half, or the error."""
    rows = {f"{m} (not run)": why for (tr, m), why in SC.NOT_RUN.items() if tr == TRACE}
    for name in [n for n in specs if SC.runs_on(TRACE, n)]:
        r = SC.eval_rows(STAGE, "valb-half", TRACE, name, H, SEED)
        if r is None:
            err = SC.stage_dir(STAGE) / "errors" / f"{TRACE}__{name}__h{H}__s{SEED}.txt"
            rows[name] = {
                "error": err.read_text().strip().splitlines()[-1]
                if err.exists()
                else "no output"
            }
            continue
        s = r["side"]
        rows[name] = {
            "seconds": s["wall_seconds_job"],
            "fit_seconds": s["fit_seconds"],
            "valb2_rmse": R.scaled_rmse(r["y"], r["p"]),
            "n_windows_valb": s["n_windows"],
            "python": Path(s["python"]).parts[-3],
        }
    for v in [v for v in SC.DEC_VARIANTS if f"dec-{v}" in specs]:
        try:
            a = SC.mixture_arms(
                STAGE, TRACE, H, SEED, dec=f"dec-{v}", mode="valb-half", mask_after=MASK
            )
            rows[f"chas[dec-{v}]"] = {
                "valb2_rmse": R.scaled_rmse(a["y"], a["fc"]["chas"]),
                "weight": a["weights"]["chas"],
                "arms": {k: R.scaled_rmse(a["y"], p) for k, p in a["fc"].items()},
                "weights": {
                    k: a["weights"][k]
                    for k in ("chas", "selection", "K1", "K2", "K3")
                    if k in a["weights"]
                },
            }
        except Exception as e:  # noqa: BLE001
            rows[f"chas[dec-{v}]"] = {"error": repr(e)}
    if SC._learned_gate() is None:
        rows["cha_l"] = rows["cha_lr"] = {
            "error": "learned_gate.py not importable: arms CHA-L and CHA-LR omitted (C31)"
        }
    rows["_arm_failures"] = arm_fails
    return rows


def probe(n_list=(1, 3, 6)) -> dict:
    """BUILD_SPEC timing probe: 12 V2 fits (2 series x 2 horizons x 3 seeds), train and val-A only, warm cache."""
    warm = [
        SC.warm_job(f"{STAGE}/probe_warm", tr, 168, ["vala"], "vala")
        for tr in PROBE_TRACES
    ]
    SC.run_jobs(warm, 2)
    res = {}
    for n in n_list:
        d = SC.stage_dir(f"{STAGE}/probe_w{n}")
        shutil.rmtree(d, ignore_errors=True)
        jobs = [
            SC.make_job(
                f"{STAGE}/probe_w{n}",
                tr,
                "dec-V2",
                {"variant": "V2"},
                h,
                s,
                ["vala"],
                "vala",
            )
            for tr in PROBE_TRACES
            for h in PROBE_H
            for s in SC.DEC_SEL_SEEDS
        ]
        t0 = time.perf_counter()
        rc = SC.run_jobs(jobs, n)
        wall = time.perf_counter() - t0
        per = [SC.load_fc(j["outs"][0]) for j in jobs if Path(j["out"]).exists()]
        res[f"w{n}"] = {
            "workers": n,
            "wall_seconds": wall,
            "rc": rc,
            "jobs_done": len(per),
            "rss_peak_mb_worker_max": max(
                (
                    json.loads(Path(j["out"]).read_text())["rss_peak_mb_worker"]
                    for j in jobs
                    if Path(j["out"]).exists()
                ),
                default=None,
            ),
        }
        R.progress(f"probe: {n} workers, 12 V2 fits in {wall:.1f} s (rc {rc})")
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--fm-workers", type=int, default=3)
    ap.add_argument("--skip-probe", action="store_true")
    ap.add_argument("--probe-only", action="store_true")
    ap.add_argument("--trace", default=TRACE, choices=R.DEV_TRACES)
    a = ap.parse_args(argv)
    globals()["TRACE"] = a.trace
    R.require_stage("smoke")
    out = SC.stage_dir(STAGE)
    if not a.probe_only:
        SC.pip_freezes(STAGE)
        audit = {t: SC.check_sub_env(t, TRACE) for t in SC.SUB_PY}
        SC.write_json(out / "sub_env.json", audit)
        R.progress(f"smoke: second and third interpreters {audit}")
        specs = first_specs()
        J = smoke_jobs(specs)
        t0 = time.perf_counter()
        rc = SC.run_jobs(J["warm"], 2)
        rc |= SC.run_jobs(J["main"], a.workers)
        SC.check_weights_all()  # 3.1
        R.progress("smoke: weight hashes checked")
        rc |= SC.run_jobs(J["fm"], a.fm_workers)
        fails = []
        decs = [k for k in specs if k.startswith("dec-")]
        for v in [d[4:] for d in decs]:
            try:
                SC.save_arms(
                    STAGE,
                    TRACE,
                    H,
                    SEED,
                    SC.mixture_arms(
                        STAGE,
                        TRACE,
                        H,
                        SEED,
                        dec=f"dec-{v}",
                        mode="valb-half",
                        mask_after=MASK,
                    ),
                    dec=f"dec-{v}",
                )
            except Exception as e:  # noqa: BLE001
                fails.append(f"dec-{v}: {e!r}")
        import analyze_dev

        analyze_dev.CONF["smoke"]["traces"] = (TRACE,)
        analyze_dev.CONF["smoke"]["dec_models"] = tuple(decs)
        analyze_dev.tables(STAGE)
        rep = {
            "rc": rc,
            "wall_seconds": time.perf_counter() - t0,
            "audit_env": audit,
            "models": report(specs, fails),
        }
        SC.write_json(out / "smoke_report.json", rep)
        for k, v in rep["models"].items():
            print(k, v)
    if not a.skip_probe:
        pr = probe()
        SC.write_json(out / "probe.json", pr)
        print(pr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
