"""Models and job function of stage C2 that stage_common cannot route (REPAIR_PREREG_REV1.md section 6, DEVIATIONS_REV1.md D3).

stat_base.py fixes the season at 24 steps (SEASON). On the 5-minute traces the period is one day in steps (288) and, by
D3, seasonal-naive and Theta read a lookback of 1,024 steps. This module is that pair of models with spec["period"]:
  fit(spec, series, parts, h, seed) -> None
  predict(handle, spec, series, t_ends, h) -> {"p": (n, h)}     spec = {"model": "seasonal_naive" | "theta", "length": L,
                                                                         "period": P}
The per-window forecasts are stat_base._seasonal_naive and _theta with SEASON replaced by P (equal for P = 24, tested).

run_job(job) is the job function of stage C2 for parallel.run_jobs: a job with job["module"] set ("dec_period" for the
decomposition expert at period 288, "c2_models" for the two models above) runs stage_common.run_forecast_job with that
module in place of the one stage_common would choose for job["kind"] (stage_common._module and _code_hashes are swapped
for the duration of the job inside the worker process and restored; stage_common.py itself is not changed). The sidecar
then also records the sha256 of the module used. job["kind"] == "warm_period" fills the cache of dec_period. Every
other job goes to stage_common.run_forecast_job unchanged.
"""

from __future__ import annotations

import importlib
import json
import time
from pathlib import Path

import numpy as np

import rev1_lib as R
import stage_common as SC
import stat_base as SB

HERE = Path(__file__).resolve().parent


def _seasonal_naive(x, h, period):
    """stat_base._seasonal_naive with SEASON = period."""
    if x.size < period:
        raise ValueError("context shorter than one period")
    return np.array([x[-period + (k % period)] for k in range(h)])


def _theta(x, h, period):
    """stat_base._theta with season_length = period."""
    from statsforecast.models import Theta

    m = Theta(season_length=period)
    m.fit(x)
    return np.asarray(m.predict(h=h)["mean"])


def fit(spec, series, parts, h, seed):
    assert spec["model"] in ("seasonal_naive", "theta")
    return None


def predict(handle, spec, series, t_ends, h):
    """Forecasts of the windows ending at t_ends, each from context(series, t, spec['length'])."""
    L, P = int(spec["length"]), int(spec["period"])
    f = {"seasonal_naive": _seasonal_naive, "theta": _theta}[spec["model"]]
    X = SB.contexts(series, t_ends, L)
    p = (np.stack([f(x, h, P) for x in X]) if len(X) else np.zeros((0, h))).reshape(
        len(t_ends), h
    )
    if not np.all(np.isfinite(p)):
        raise RuntimeError(f"{spec['model']} P{P}: non-finite forecast")
    return {"p": np.asarray(p, np.float64)}


# ------------------------------------------------------------------------------------------------------------ jobs


def _warm_period(job) -> None:
    import dec_period as DP

    t0 = time.perf_counter()
    series, parts, _, _ = SC.load_series(
        job["trace"], job["mask_after"], job.get("series_file")
    )
    n = DP.warm(
        series,
        parts,
        job["L"],
        job["period"],
        job["parts"],
        job["need"],
        stride=job.get("stride", 1),
    )
    SC.write_json(
        job["out"],
        {
            "trace": job["trace"],
            "L": job["L"],
            "period": job["period"],
            "n_origins": n,
            "seconds": time.perf_counter() - t0,
        },
    )


def warm_period_job(
    stage, trace, L, period, pred_parts, need, mask_after=None, stride=1
) -> dict:
    """Cache-filling job of dec_period (as stage_common.warm_job for dec_expert)."""
    out = (
        SC.stage_dir(stage)
        / "cache_warm"
        / f"{trace}__L{L}__P{period}__{'-'.join(pred_parts) or 'fit'}.json"
    )
    return {
        "name": f"warm {trace} L{L} P{period} {pred_parts}",
        "out": str(out),
        "outs": [],
        "stage": str(stage),
        "trace": trace,
        "kind": "warm_period",
        "L": int(L),
        "period": int(period),
        "parts": list(pred_parts),
        "need": int(need),
        "stride": int(stride),
        "mask_after": mask_after,
        "series_file": None,
        "python": "tsfm",
    }


def run_job(job) -> str:
    """Job function of stage C2 (see the module docstring)."""
    if job.get("kind") == "warm_period":
        if Path(job["out"]).exists():
            return "skipped"
        _warm_period(job)
        return "done"
    name = job.get("module")
    if not name:
        return SC.run_forecast_job(job)
    mod = importlib.import_module(name)
    orig_m, orig_h = SC._module, SC._code_hashes
    SC._module = lambda kind: mod
    SC._code_hashes = lambda kind: {
        **orig_h(kind),
        f"{name}.py": R.sha256_file(HERE / f"{name}.py"),
        "c2_models.py": R.sha256_file(HERE / "c2_models.py"),
    }
    try:
        return SC.run_forecast_job(job)
    finally:
        SC._module, SC._code_hashes = orig_m, orig_h


def run_jobs(jobs, n_workers, threads=2) -> int:
    import parallel

    if not jobs:
        return 0
    return parallel.run_jobs(jobs, run_job, n_workers=n_workers, threads=threads)


if __name__ == "__main__":
    raise SystemExit(json.dumps({"doc": __doc__}))
