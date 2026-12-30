"""Shared machinery of the REV1 stages (REPAIR_PREREG_REV1.md sections 3.2 to 3.9, 4, 7; BUILD_SPEC.md "File formats").

Used by stage_dev.py, smoke.py, analyze_dev.py and meant to be reused by the confirmation stage (stage_c1.py):

  load_series          one trace (or a synthetic series file) preprocessed by 3.2, optionally with every point after a part set
                       to NaN before preprocessing, so that a stage cannot read what its gate forbids
  make_job, run_forecast_job
                       one job of parallel.run_jobs: fit model M with spec S on series X at horizon h and seed s (train and
                       val-A only), predict the windows of parts P (3.2, 3.3: >= 512 gap-free past points), write one forecast
                       file per part (y, p, t_last, q where the model gives quantiles) and a sidecar json (wall time, code
                       hashes, memory). Fit and predict happen inside the job; no model handle crosses a process boundary.
                       A job skips itself when its outputs exist. A job marked python="audit" re-runs itself under
                       .audit-a-venv (DEVIATIONS_REV1 D4, ARIMA and fractional ARIMA), one marked python="moirai"
                       under .moirai-venv (D5, MOIRAI through fm_moirai.py).
  warm_job             fills the on-disk cache of dec_expert.per_origin once per series and lookback, before the seeds of the
                       decomposition expert run in parallel (otherwise every worker computes the same STL rows).
  load_group           loads the forecast files of one series, horizon and seed and asserts equal t_last (BUILD_SPEC).
  mixture_arms         the arms of 3.7 from the saved forecasts of the two experts, through rev1_lib.arms: weights fitted on
                       val-B and evaluated on test, or (mode "valb-half", stage smoke and valb) fitted on the first half of
                       val-B and evaluated on the second; controls K1, K2, K3; reference ensemble of three foundation models.
  mean_rank_select     the selection rule of 3.6 (per-cell rank of the val-A scaled RMSE averaged over seeds, lowest mean
                       rank over the cells, ties to the earlier candidate).
  eval_rows, file_metrics
                       the rows of a forecast file that a stage scores, and their metrics (3.8, 3.9 b, 3.9 d).

Run as a script only by the second and third interpreters: `python stage_common.py one '<job json>'`.
"""

from __future__ import annotations

import functools
import json
import os
import resource
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rev1_lib as R  # noqa: E402

Z = R.Z
OUT = R.OUT
AUDIT_PY = Z / ".audit-a-venv" / "bin" / "python"
MOIRAI_PY = Z / ".moirai-venv" / "bin" / "python"
SUB_PY = {"audit": AUDIT_PY, "moirai": MOIRAI_PY}  # D4, D5
TSFM_PY = Z / ".tsfm-venv" / "bin" / "python"

H_ALL = (1, 3, 6, 12, 24)  # section 4: five horizons
SEEDS = (42, 123, 2024, 7, 31337)  # C19: the published list of five seeds
DET_SEED = 42  # deterministic models run the first seed only (grid.seeds_for)
DEC_SEL_SEEDS = (42, 123, 2024)  # 3.6: seeds of the variant selection
NEED = 512  # 3.3: gap-free past points of every scored window
NEED_CONTEXT = {
    "geant": 168
}  # D6: GEANT alone needs 168 gap-free past points (a 32-step gap late in val-A)


def need_for(trace) -> int:
    """3.3 with D6: gap-free past points a window of this trace needs (512, GEANT 168); the one place it is decided."""
    return NEED_CONTEXT.get(trace, NEED)


NOT_RUN = {
    (
        "geant",
        "ttm_zs",
    ): "D9: TTM takes exactly 512 points; GEANT windows have 168 to 511"
}


def runs_on(trace, model) -> bool:
    """D9: whether a benchmark row is run on a trace (TTM is not run on GEANT; those cells rank 29 models)."""
    return (trace, model) not in NOT_RUN


def dec_variant_for(trace, chosen) -> str:
    """D8: the decomposition variant used on a trace; V3 (lookback 512) falls back to V2 on GEANT."""
    return chosen if lookback_allowed(trace, DEC_LOOKBACK[chosen]) else "V2"


def lookback_allowed(trace, L) -> bool:
    """D6: a model family may not use a lookback longer than the required history of the trace (no 512 on GEANT)."""
    return int(L) <= need_for(trace) or need_for(trace) == NEED


SERIES_ID = {t: i + 1 for i, t in enumerate(R.DEV_TRACES)}  # C9: K3 generator ids 1..5
Q90 = list(np.round(R.QUANTILES, 1)).index(0.9)
Q50 = list(np.round(R.QUANTILES, 1)).index(0.5)

# The thirty rows of tables/tab-ranking.tex (grid.MODEL_CONFIGS names)
STAT = [
    "naive",
    "seasonal_naive",
    "arima",
    "farima",
    "holt_winters",
    "theta",
    "xgboost",
]
DEEP = [
    "lstm",
    "gru",
    "tcn",
    "nbeats",
    "nhits",
    "tft",
    "tide",
    "tsmixer",
    "dlinear",
    "patchtst",
]
FM = [
    "chronos_zs",
    "chronos_ft",
    "timesfm_zs",
    "chronos_bolt",
    "moirai_zs",
    "ttm_zs",
    "chronos2_zs",
    "tirex_zs",
    "flowstate_zs",
    "timesfm3_zs",
]
PROPOSED = ["chas", "cha_l", "cha_lr"]
BENCHMARK = (
    STAT + DEEP + FM + PROPOSED
)  # the thirty published rows (MOIRAI runs under .moirai-venv, D5)
assert len(BENCHMARK) == 30
STOCHASTIC = {
    "xgboost",
    *DEEP,
    "chronos_ft",
    "moirai_zs",
    "dec",
    "chas",
}  # grid.MODEL_CONFIGS stochastic flag
AUDIT_MODELS = {"arima", "farima"}  # D4
MOIRAI = "moirai_zs"  # D5, C26: own interpreter, patch chosen on val-A per trace, five seeds for its sampling
FM_RUN = list(FM)  # C24: Chronos-2-small is not a benchmark model and is not run
BOLT_SIZES = ("tiny", "mini", "small", "base")  # 3.6: ties to the smaller size
DEC_VARIANTS = ("V1", "V2", "V3")
DEC_LOOKBACK = {"V1": 168, "V2": 168, "V3": 512}  # 3.6 (dec_expert.LOOKBACK)
EXPERT_E1 = "chronos_bolt"
REF_ENSEMBLE = ("chronos_bolt", "chronos2_zs", "tirex_zs")  # 3.7 reference


def seeds_of(model: str) -> tuple:
    """Published seeds of a benchmark row (grid.seeds_for): five for a stochastic model, the first for a deterministic one."""
    base = model.split("-")[0]
    return SEEDS if base in STOCHASTIC else (DET_SEED,)


# ----------------------------------------------------------------------------------------------------------------- paths


def stage_dir(stage) -> Path:
    """out/<stage>, or the directory itself when an absolute path is given (tests)."""
    p = Path(stage)
    return p if p.is_absolute() else OUT / str(stage)


def fc_path(stage, part, trace, model, h, seed) -> Path:
    """BUILD_SPEC: out/<stage>/<part>/<series>__<model>__h<h>__s<seed>.npz."""
    assert "__" not in model and "__" not in trace
    return stage_dir(stage) / part / f"{trace}__{model}__h{int(h)}__s{int(seed)}.npz"


def _atomic_npz(path: Path, arrays: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + f".tmp{os.getpid()}.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def _atomic_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(_jsonable(obj), indent=1, sort_keys=True))
    os.replace(tmp, path)


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return f if np.isfinite(f) else None
    if isinstance(o, (str, int, bool)) or o is None:
        return o
    return repr(o)


def write_json(path, obj) -> None:
    _atomic_json(Path(path), obj)


# ---------------------------------------------------------------------------------------------------------------- series


@functools.lru_cache(maxsize=16)
def _series_cached(trace, mask_after, series_file):
    if series_file:
        raw = np.asarray(np.load(series_file), np.float64)
        index = pd.date_range("2000-01-01", periods=len(raw), freq="h")
    else:
        s = R.load_raw(trace)
        raw, index = s.to_numpy(np.float64), s.index
    parts = R.make_parts(len(raw))
    raw = raw.copy()
    if mask_after:
        raw[
            parts[mask_after][1] :
        ] = np.nan  # nothing after this part reaches any computation
    scaled, info = R.preprocess(raw, parts)
    return scaled, parts, info, index


def load_series(trace, mask_after=None, series_file=None):
    """3.2: (scaled series, parts, preprocess info, time index) of a development trace, or of a 1-D .npy file (tests).
    With mask_after = a part name, every raw point after the end of that part is set to NaN before preprocessing.
    """
    assert mask_after in (None, *R.PARTS)
    scaled, parts, info, index = _series_cached(trace, mask_after, series_file)
    return scaled.copy(), dict(parts), info, index


def allowed_parts(mask_after) -> tuple:
    """Parts a job may predict when the series is masked after `mask_after`."""
    if mask_after is None:
        return R.PARTS
    return R.PARTS[: R.PARTS.index(mask_after) + 1]


# ------------------------------------------------------------------------------------------------------------------ jobs


def kind_of(spec: dict) -> str:
    """Module of a spec: stat (stat_base), deep (deep_base), fm (fm_infer), dec (dec_expert)."""
    if "variant" in spec:
        return "dec"
    m = spec["model"]
    if m == MOIRAI:
        return "moirai"
    if m in STAT:
        return "stat"
    if m in DEEP:
        return "deep"
    return "fm"


def make_job(
    stage,
    trace,
    model,
    spec,
    h,
    seed,
    parts,
    mask_after=None,
    series_file=None,
    stride=1,
    need=None,
) -> dict:
    """Description of one forecast job (picklable, JSON-serialisable). `model` is the name used in the file names (a
    benchmark row or a candidate such as lstm-c03); `spec` is what the module's fit/predict receive.
    """
    assert set(parts) <= set(allowed_parts(mask_after)), (parts, mask_after)
    need = need_for(trace) if need is None else need
    outs = [str(fc_path(stage, p, trace, model, h, seed)) for p in parts]
    kind = kind_of(spec)
    if (
        spec.get("model") == "chronos_ft"
    ):  # D9: its training and val-A pairs follow the rule of the trace
        spec = {**spec, "need_context": need}
    return {
        "name": f"{trace}__{model}__h{h}__s{seed}",
        "out": str(
            Path(outs[-1]).with_suffix(".json")
        ),  # written last: its presence means the job is complete
        "outs": outs,
        "stage": str(stage),
        "trace": trace,
        "model": model,
        "kind": kind,
        "spec": dict(spec),
        "h": int(h),
        "seed": int(seed),
        "parts": list(parts),
        "mask_after": mask_after,
        "series_file": series_file,
        "stride": int(stride),
        "need": int(need),
        "python": "audit"
        if spec.get("model") in AUDIT_MODELS
        else "moirai"
        if spec.get("model") == MOIRAI
        else "tsfm",
    }


def warm_job(stage, trace, L, pred_parts, mask_after=None, series_file=None) -> dict:
    """Job that fills the dec_expert cache of one series and lookback (see module docstring)."""
    assert set(pred_parts) <= set(allowed_parts(mask_after))
    out = (
        stage_dir(stage)
        / "cache_warm"
        / f"{trace}__L{L}__{'-'.join(pred_parts) or 'fit'}.json"
    )
    return {
        "name": f"warm {trace} L{L} {pred_parts}",
        "out": str(out),
        "outs": [],
        "stage": str(stage),
        "trace": trace,
        "kind": "warm",
        "L": int(L),
        "parts": list(pred_parts),
        "mask_after": mask_after,
        "series_file": series_file,
        "python": "tsfm",
    }


def _module(kind):
    if kind == "stat":
        import stat_base as m
    elif kind == "deep":
        import deep_base as m
    elif kind == "fm":
        import fm_infer as m
    elif kind == "moirai":
        import fm_moirai as m
    elif kind == "dec":
        import dec_expert as m
    else:
        raise ValueError(kind)
    return m


def _done(job) -> bool:
    return Path(job["out"]).exists() and all(
        Path(o).exists() and Path(o).with_suffix(".json").exists() for o in job["outs"]
    )


def _err_path(job) -> Path:
    return (
        stage_dir(job["stage"])
        / "errors"
        / (job["name"].replace(" ", "_").replace("/", "_") + ".txt")
    )


def run_forecast_job(job) -> str:
    """Job function for parallel.run_jobs (see module docstring). Returns 'skipped' or 'done'; raises on failure after
    writing the traceback to out/<stage>/errors/<job>.txt."""
    if _done(job):
        return "skipped"
    if job.get("python") in SUB_PY and not os.environ.get("REV1_IN_SUBENV"):
        return _run_in_sub(job)
    try:
        if job["kind"] == "warm":
            _warm(job)
        else:
            _forecast(job)
    except BaseException:
        e = _err_path(job)
        e.parent.mkdir(parents=True, exist_ok=True)
        e.write_text(
            f"{sys.executable}\n{json.dumps(job, default=str)}\n\n{traceback.format_exc()}"
        )
        raise
    _err_path(job).unlink(missing_ok=True)
    return "done"


def _run_in_sub(job) -> str:
    """D4, D5: the same job function under the job's own interpreter (.audit-a-venv for ARIMA and fractional ARIMA,
    .moirai-venv for MOIRAI), PYTHONPATH emptied."""
    env = dict(
        os.environ,
        PYTHONPATH="",
        REV1_IN_SUBENV="1",
        OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS", "2"),
    )
    r = subprocess.run(
        [
            str(SUB_PY[job["python"]]),
            str(HERE / "stage_common.py"),
            "one",
            json.dumps(job),
        ],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(HERE),
    )
    if r.returncode or not _done(job):
        raise RuntimeError(
            f"{job['python']} interpreter job {job['name']} failed (rc {r.returncode}): {r.stderr.strip()[-2000:]}"
        )
    return "done"


def _code_hashes(kind) -> dict:
    files = ["stage_common.py", "rev1_lib.py"] + (
        {
            "stat": ["stat_base.py"],
            "deep": ["deep_base.py", "stat_base.py"],
            "fm": ["fm_infer.py"],
            "moirai": ["fm_moirai.py", "fm_infer.py"],
            "dec": ["dec_expert.py"],
        }.get(kind, [])
    )
    return {f: R.sha256_file(HERE / f) for f in files}


def _gpu_reset():
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.reset_peak_memory_stats()


def _gpu_peak_mb():
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available() and torch.cuda.is_initialized():
        return torch.cuda.max_memory_allocated() / 2**20
    return 0.0


def _fit_meta(kind, handle) -> dict:
    if handle is None:
        return {}
    if kind == "dec":
        return {"L": handle["L"], **{k: v for k, v in handle["info"].items()}}
    if kind == "deep":
        return {k: v for k, v in handle.items() if k != "model"}
    if kind == "stat":
        return {k: v for k, v in handle.items() if k != "model"}
    if kind in ("fm", "moirai"):
        return {k: v for k, v in handle.items() if k != "pipeline"}
    return {}


def _lookback(kind, spec, handle):
    if kind == "dec":
        return handle["L"]
    if kind == "deep":
        return int(spec["input_chunk_length"])
    if kind == "stat":
        return int(spec.get("length", 168))
    return None  # fm: per-window context lengths are stored in ctx_len


def _forecast(job) -> None:
    t_job = time.perf_counter()
    kind, spec, h, seed = job["kind"], dict(job["spec"]), job["h"], job["seed"]
    series, parts, _, _ = load_series(
        job["trace"], job["mask_after"], job.get("series_file")
    )
    assert set(job["parts"]) <= set(allowed_parts(job["mask_after"]))
    mod = _module(kind)
    if kind in ("fm", "moirai"):
        spec.setdefault("seed", seed)
    _gpu_reset()
    t0 = time.perf_counter()
    handle = mod.fit(spec, series, parts, h, seed)
    fit_s = time.perf_counter() - t0
    meta = _fit_meta(kind, handle)
    for part, out in zip(job["parts"], job["outs"]):
        t_ends = R.window_ends(
            parts, part, h, job["need"], job["stride"], series=series
        )
        if (
            len(t_ends) == 0
        ):  # 3.3: no window of this part has the needed past (e.g. GEANT val-B); empty file, logged
            _atomic_npz(
                Path(out),
                {
                    "y": np.zeros((0, h)),
                    "p": np.zeros((0, h)),
                    "t_last": np.zeros(0, np.int64),
                },
            )
            _atomic_json(
                Path(out).with_suffix(".json"),
                {
                    "series": job["trace"],
                    "model": job["model"],
                    "spec": job["spec"],
                    "kind": kind,
                    "h": h,
                    "seed": seed,
                    "part": part,
                    "n_windows": 0,
                    "note": f"no window with {job['need']} gap-free past points (3.3)",
                    "fit_seconds": fit_s,
                    "fit_meta": meta,
                },
            )
            R.progress(
                f"{job['name']}: part {part} has no window with {job['need']} gap-free past points (3.3)"
            )
            continue
        y = R.targets(series, t_ends, h)
        t1 = time.perf_counter()
        res = mod.predict(handle, spec, series, t_ends, h)
        pred_s = time.perf_counter() - t1
        p = np.asarray(res["p"], np.float64)
        assert (
            p.shape == (len(t_ends), h) and np.isfinite(p).all()
        ), f"{job['name']}: bad p {p.shape}"
        arrays = {"y": y, "p": p, "t_last": (t_ends + h).astype(np.int64)}
        if "q" in res:
            q = np.asarray(res["q"], np.float64)
            assert (
                q.shape == (len(t_ends), len(R.QUANTILES), h) and np.isfinite(q).all()
            )
            arrays["q"] = q
        for k in ("p_mean", "ctx_len"):
            if k in res:
                arrays[k] = np.asarray(res[k])
        _atomic_npz(Path(out), arrays)
        side = {
            "series": job["trace"],
            "model": job["model"],
            "spec": job["spec"],
            "kind": kind,
            "h": h,
            "seed": seed,
            "part": part,
            "n_windows": int(len(t_ends)),
            "stride": job["stride"],
            "need_context": job["need"],
            "lookback": _lookback(kind, spec, handle),
            "ctx_len_min": int(np.min(res["ctx_len"])) if "ctx_len" in res else None,
            "ctx_len_max": int(np.max(res["ctx_len"])) if "ctx_len" in res else None,
            "fit_seconds": fit_s,
            "predict_seconds": pred_s,
            "latency_ms_per_window": 1000 * pred_s / len(t_ends),
            "wall_seconds_job": time.perf_counter() - t_job,
            "rss_peak_mb_worker": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            / 1024,
            "gpu_peak_mb": _gpu_peak_mb(),
            "python": sys.executable,
            "mask_after": job["mask_after"],
            "fit_meta": meta,
            "code_sha256": _code_hashes(kind),
        }
        _atomic_json(Path(out).with_suffix(".json"), side)


def _warm(job) -> None:
    import dec_expert as D

    t0 = time.perf_counter()
    series, parts, _, _ = load_series(
        job["trace"], job["mask_after"], job.get("series_file")
    )
    L = job["L"]
    key = D.series_key(series, parts)
    o = [
        D.origins_in(series, parts["train"], 1, L),
        D.origins_in(series, parts["vala"], 1, L),
    ]
    o += [
        R.window_ends(parts, p, 1, need_for(job["trace"]), 1, series=series)
        for p in job["parts"]
    ]
    o = np.unique(np.concatenate(o))
    o = o[
        R.history_length(series)[o] >= L
    ]  # D6: on GEANT a window may have fewer than L = 512 past points
    D.per_origin(series, o, L, key)
    _atomic_json(
        Path(job["out"]),
        {
            "trace": job["trace"],
            "L": L,
            "n_origins": int(len(o)),
            "seconds": time.perf_counter() - t0,
        },
    )


def run_jobs(jobs, n_workers, threads=2) -> int:
    """parallel.run_jobs with run_forecast_job; jobs that are complete are skipped there."""
    import parallel

    if not jobs:
        return 0
    return parallel.run_jobs(
        jobs, run_forecast_job, n_workers=n_workers, threads=threads
    )


SUB_IMPORTS = {
    "audit": (
        "numpy",
        "pandas",
        "scipy",
        "statsmodels",
        "pmdarima",
        "statsforecast",
        "pyarrow",
    ),
    "moirai": ("numpy", "pandas", "scipy", "torch", "uni2ts", "pyarrow"),
}


def check_sub_env(tag, trace="cesnet") -> dict:
    """D4, D5: what the second (audit) or third (moirai) interpreter can import, its package versions, and whether it
    preprocesses a trace to the same numbers as the registered environment (sha256 of the scaled train and val-A part).
    """
    mods = SUB_IMPORTS[tag]
    code = (
        "import sys, json, hashlib; sys.path.insert(0, %r)\n"
        "out = {'python': sys.executable}\n"
        "for m in %r:\n"
        "    try:\n"
        "        mod = __import__(m); out[m] = getattr(mod, '__version__', '?')\n"
        "    except Exception as e:\n"
        "        out[m] = 'IMPORT ERROR ' + repr(e)\n"
        "import stage_common as SC\n"
        "import %s\n"
        "s, parts, info, _ = SC.load_series(%r, 'vala')\n"
        "out['series_sha256'] = hashlib.sha256(s[: parts['vala'][1]].tobytes()).hexdigest()\n"
        "print(json.dumps(out))\n"
    ) % (str(HERE), mods, "stat_base" if tag == "audit" else "fm_moirai", trace)
    r = subprocess.run(
        [str(SUB_PY[tag]), "-c", code],
        capture_output=True,
        text=True,
        env=dict(os.environ, PYTHONPATH=""),
        cwd=str(HERE),
    )
    if r.returncode:
        return {"error": r.stderr.strip()[-2000:]}
    rec = json.loads(r.stdout.strip().splitlines()[-1])
    import hashlib

    s, parts, _, _ = load_series(trace, "vala")
    rec["series_sha256_tsfm"] = hashlib.sha256(
        s[: parts["vala"][1]].tobytes()
    ).hexdigest()
    rec["series_identical"] = rec["series_sha256"] == rec["series_sha256_tsfm"]
    return rec


def check_weights_all() -> None:
    """3.1: called by every stage once before its first foundation-model job. fm_infer.check_weights() in this
    interpreter, fm_moirai.check_weights() (all hashes plus the MOIRAI file) under .moirai-venv. Raises on a difference.
    """
    import fm_infer

    fm_infer.check_weights()
    code = (
        "import sys; sys.path.insert(0, %r); import fm_moirai; fm_moirai.check_weights()"
        % str(HERE)
    )
    r = subprocess.run(
        [str(MOIRAI_PY), "-c", code],
        capture_output=True,
        text=True,
        env=dict(os.environ, PYTHONPATH=""),
        cwd=str(HERE),
    )
    if r.returncode:
        raise RuntimeError(
            f"MOIRAI weight check failed (3.1): {r.stderr.strip()[-2000:]}"
        )
    R.progress("weight hashes checked (fm_infer and fm_moirai)")


def pip_freezes(stage) -> None:
    """3.1 and D4: pip freeze of both interpreters, stored once with the results of a stage."""
    d = stage_dir(stage)
    d.mkdir(parents=True, exist_ok=True)
    for tag, py in (("tsfm", TSFM_PY), ("audit", AUDIT_PY), ("moirai", MOIRAI_PY)):
        f = d / f"pip_freeze_{tag}.txt"
        if not f.exists():
            r = subprocess.run(
                [str(py), "-m", "pip", "freeze"],
                capture_output=True,
                text=True,
                env=dict(os.environ, PYTHONPATH=""),
            )
            f.write_text(r.stdout)


# ------------------------------------------------------------------------------------------------------ forecasts, arms


def load_fc(path) -> dict:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def load_group(paths) -> list:
    """BUILD_SPEC: forecast files of one series, horizon and seed are scored on identical rows. Raises ValueError if
    t_last (or the targets) differ between the files."""
    out = [load_fc(p) for p in paths]
    t0, y0 = out[0]["t_last"], out[0]["y"]
    for p, d in zip(paths, out):
        if d["t_last"].shape != t0.shape or not np.array_equal(d["t_last"], t0):
            raise ValueError(f"unequal t_last across the group: {paths[0]} vs {p}")
        if d["y"].shape != y0.shape or not np.array_equal(d["y"], y0, equal_nan=True):
            raise ValueError(f"unequal targets across the group: {paths[0]} vs {p}")
    return out


def _split(mode):
    """(fit part, eval part) of a mode: 'test' fits on val-B and scores test; 'valb-half' fits on the first half of
    val-B and scores the second (5.6, smoke)."""
    return {"test": ("valb", "test"), "valb-half": ("valb", "valb")}[mode]


def _rows(d, mode, which):
    """Rows of a loaded forecast file used for fitting ('fit') or scoring ('eval') under `mode`."""
    n = len(d["t_last"])
    if mode != "valb-half":
        return slice(0, n)
    k = n // 2
    return slice(0, k) if which == "fit" else slice(k, n)


def eval_rows(stage, mode, trace, model, h, seed):
    """Scored rows of one forecast file: dict y, p, q (or None), t (origins), or None if the file does not exist or holds
    no window."""
    f = fc_path(stage, _split(mode)[1], trace, model, h, seed)
    if not f.exists():
        return None
    d = load_fc(f)
    if len(d["t_last"]) == 0:  # part without a window under 3.3
        return None
    sl = _rows(d, mode, "eval")
    return {
        "y": d["y"][sl],
        "p": d["p"][sl],
        "q": d["q"][sl] if "q" in d else None,
        "t": d["t_last"][sl] - h,
        "side": json.loads(f.with_suffix(".json").read_text()),
    }


GATE_CTX = 168  # C31: lookback of the learned gate (published)
_GATE_STATE = {}


def _learned_gate():
    """learned_gate.py (C31) if importable, else None with one logged line per process."""
    if "mod" not in _GATE_STATE:
        try:
            import learned_gate

            _GATE_STATE["mod"] = learned_gate
        except ImportError as e:
            _GATE_STATE["mod"] = None
            R.progress(
                f"learned_gate.py not importable ({e}); CHA-L and CHA-LR arms omitted"
            )
    return _GATE_STATE["mod"]


def mixture_arms(
    stage,
    trace,
    h,
    seed,
    *,
    expert=EXPERT_E1,
    dec="dec",
    mode="test",
    mask_after=None,
    series_file=None,
    series_id=None,
) -> dict:
    """3.6, 3.7 on the saved forecasts of one series, horizon and decomposition seed. Weights are fitted on the fit rows
    only (val-B, or its first half), every arm is evaluated on the evaluation rows. Returns y and origins of the
    evaluation rows, the forecasts of every arm (expert, dec, chas, average, selection, lsq, rolling, hedge, K1, K2, K3,
    ref_ensemble where its inputs exist, cha_l and cha_lr when learned_gate.py is importable, C31; the gate gets the
    168-point contexts of the rows, rebuilt from the series), the weights, the shifted quantiles of CHA-S (section 4) and the missing inputs.
    """
    fit_part, ev_part = _split(mode)
    roles = {
        "expert": (expert, DET_SEED),
        "dec": (dec, seed),
        "K1": ("seasonal_naive", DET_SEED),
        "K2": ("theta", DET_SEED),
        **{f"ref:{m}": (m, DET_SEED) for m in REF_ENSEMBLE},
    }
    data, missing = {}, []
    for part in dict.fromkeys((fit_part, ev_part)):
        have = {r: fc_path(stage, part, trace, m, h, s) for r, (m, s) in roles.items()}
        missing += [f"{part}:{r}" for r, p in have.items() if not p.exists()]
        have = {r: p for r, p in have.items() if p.exists()}
        if "expert" not in have or "dec" not in have:
            raise FileNotFoundError(
                f"{trace} h{h} s{seed}: expert or decomposition forecast missing in {part}"
            )
        grp = load_group(list(have.values()))
        data[part] = dict(zip(have, grp))
    F = {r: d for r, d in data[fit_part].items()}
    E = {r: d for r, d in data[ev_part].items()}
    sf, se = _rows(F["expert"], mode, "fit"), _rows(E["expert"], mode, "eval")
    yf, ye = F["expert"]["y"][sf], E["expert"]["y"][se]
    tf, te = F["expert"]["t_last"][sf] - h, E["expert"]["t_last"][se] - h
    ff, fe = F["expert"]["p"][sf], E["expert"]["p"][se]
    df, de = F["dec"]["p"][sf], E["dec"]["p"][se]
    if len(yf) == 0 or len(ye) == 0:
        raise ValueError(
            f"{trace} h{h} s{seed}: no {fit_part if len(yf) == 0 else ev_part} window (3.3); no weight can be fitted"
        )
    assert tf[-1] < te[0]
    a = R.arms(yf, df, ff, ye, de, fe, t_fit=tf, t_eval=te)
    cf = R.closed_form_weight(yf, df, ff)
    gw = R.grid_weight(yf, df, ff)
    fc = {k: v for k, v in a.items() if not k.startswith("w_")}
    w = {
        "chas": cf["alpha"],
        "chas_alpha_star": cf["alpha_star"],
        "chas_d": cf["d"],
        "grid_check": gw["alpha"],
        "selection": float(a["w_selection"]),
        "lsq": a["w_lsq"].tolist(),
        "rolling": a["w_rolling"],
        "hedge": a["w_hedge"],
    }
    for k in ("K1", "K2"):
        if k in F and k in E:
            ak = R.closed_form_weight(yf, F[k]["p"][sf], ff)["alpha"]
            fc[k] = ak * E[k]["p"][se] + (1 - ak) * fe
            w[k] = ak
    series, parts, _, _ = load_series(trace, mask_after, series_file)
    tr = series[slice(*parts["train"])]
    mu, sd = float(np.nanmean(tr)), float(np.nanstd(tr))
    sid = SERIES_ID.get(trace, 0) if series_id is None else series_id
    nf = R.noise_forecast(sid, tf, h, mu, sd, len(series))
    ne = R.noise_forecast(sid, te, h, mu, sd, len(series))
    a3 = R.closed_form_weight(yf, nf, ff)["alpha"]
    fc["K3"] = a3 * ne + (1 - a3) * fe
    w["K3"] = a3
    gate = _learned_gate()
    if (
        gate is not None
    ):  # C31: CHA-L and CHA-LR as two further arms, gate trained on the fit (val-B) rows
        cx_f = np.stack([R.context(series, int(t), GATE_CTX) for t in tf])
        cx_e = np.stack([R.context(series, int(t), GATE_CTX) for t in te])
        assert cx_f.shape == (len(tf), GATE_CTX) and cx_e.shape == (len(te), GATE_CTX)
        g = gate.gate_arms(yf, df, ff, cx_f, ye, de, fe, cx_e, h, seed)
        for k in ("cha_l", "cha_lr"):
            fc[k] = np.asarray(g[k], np.float64)
            w[k] = g[f"w_{k}"]
    if all(f"ref:{m}" in E for m in REF_ENSEMBLE):
        fc["ref_ensemble"] = np.mean(
            [E[f"ref:{m}"]["p"][se] for m in REF_ENSEMBLE], axis=0
        )
    q_exp = E["expert"]["q"][se] if "q" in E["expert"] else None
    q_chas = None
    if (
        q_exp is not None
    ):  # section 4: expert quantiles shifted by the weight times (dec - median)
        q_chas = q_exp + (cf["alpha"] * (de - q_exp[:, Q50, :]))[:, None, :]
    for k, v in fc.items():
        assert v.shape == ye.shape, (k, v.shape)
    return {
        "y": ye,
        "t": te,
        "fc": fc,
        "weights": w,
        "q_expert": q_exp,
        "q_chas": q_chas,
        "missing": missing,
        "y_fit": yf,
        "dec_fit": df,
        "fm_fit": ff,
        "t_fit": tf,
    }


def save_arms(stage, trace, h, seed, res, *, expert=EXPERT_E1, dec="dec") -> Path:
    """Write the arms of one series, horizon and seed to out/<stage>/arms/ (npz of forecasts, json of weights)."""
    f = stage_dir(stage) / "arms" / f"{trace}__{expert}__{dec}__h{h}__s{seed}.npz"
    arrays = {
        "y": res["y"],
        "t": res["t"],
        **{f"fc_{k}": v for k, v in res["fc"].items()},
    }
    if res["q_chas"] is not None:
        arrays["q_chas"] = res["q_chas"]
    _atomic_npz(f, arrays)
    _atomic_json(
        f.with_suffix(".json"), {"weights": res["weights"], "missing": res["missing"]}
    )
    return f


# --------------------------------------------------------------------------------------------------------- metrics


def file_metrics(y, p, *, series, parts, info, index, t) -> dict:
    """3.8, 3.9 (b), 3.9 (d): scaled RMSE, MASE (one-day seasonal-naive scale of train), sMAPE in native units, peak
    error over targets above the 90th percentile of train, share under-forecast there, daily-peak-hour RMSE.
    """
    period = R.steps_per_day(index)
    pk = R.peak_error(y, p, R.peak_threshold(series, parts))
    dp = R.daily_peak_error(y, p, t, series, index)
    return {
        "rmse": R.scaled_rmse(y, p),
        "mase": R.mase(y, p, series[slice(*parts["train"])], period),
        "smape": R.smape(R.unscale(y, info), R.unscale(p, info)),
        "peak_rmse": pk["rmse"],
        "peak_n": pk["n"],
        "peak_share_under": pk["share_under"],
        "daily_peak_rmse": dp["rmse"],
        "n_windows": int(len(y)),
    }


def quantile_metrics(y, q) -> dict:
    """Section 4: pinball loss and coverage at the 0.9 quantile, and the provisioning replay with the 0.9 quantile as
    headroom: target points (hours) observed above it (under-provisioned) and below it (over-provisioned), and the mean
    shortfall and mean excess in scaled units, pooled over all lead times."""
    pin = R.pinball(y, q)
    cov = R.coverage(y, q)
    m = np.isfinite(y)
    head = q[:, Q90, :][m]
    yy = y[m]
    under, over = yy > head, yy < head
    return {
        "pinball_q90": float(pin[Q90]),
        "pinball_mean": float(pin.mean()),
        "coverage_q90": float(cov[Q90]),
        "under_hours": int(under.sum()),
        "over_hours": int(over.sum()),
        "n_points": int(m.sum()),
        "under_share": float(under.mean()),
        "mean_shortfall": float(np.mean(np.where(under, yy - head, 0.0))),
        "mean_excess": float(np.mean(np.where(over, head - yy, 0.0))),
    }


# ------------------------------------------------------------------------------------------------------- selection


def mean_rank_select(table: dict, order) -> dict:
    """3.6: `table[cell][candidate]` is a list of per-seed val-A scaled RMSE (one value for a deterministic model). The
    RMSE is averaged over the seeds, ranked per cell (rank 1 lowest; equal values share the average rank), and the
    candidate with the lowest mean rank over the cells wins; ties go to the earlier candidate of `order` (smaller size,
    lower variant number). Every cell must hold every candidate with finite values.
    """
    order = list(order)
    from scipy.stats import rankdata

    cells = sorted(table)
    assert cells, "no cell"
    mean = {}
    ranks = {}
    for c in cells:
        row = table[c]
        missing = [
            k
            for k in order
            if k not in row
            or not np.all(np.isfinite(row[k]))
            or len(np.atleast_1d(row[k])) == 0
        ]
        if missing:
            raise ValueError(f"cell {c}: missing or non-finite candidates {missing}")
        m = np.array([float(np.mean(row[k])) for k in order])
        mean[c] = dict(zip(order, m.tolist()))
        ranks[c] = dict(zip(order, rankdata(m, method="average").tolist()))
    mr = {k: float(np.mean([ranks[c][k] for c in cells])) for k in order}
    best = min(order, key=lambda k: (round(mr[k], 9), order.index(k)))
    return {
        "chosen": best,
        "mean_rank": mr,
        "cell_mean_rmse": mean,
        "cell_rank": ranks,
        "n_cells": len(cells),
    }


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "one":
        # second or third interpreter: run one job in this process
        os.environ["REV1_IN_SUBENV"] = "1"
        import stage_common as SC

        print(SC.run_forecast_job(json.loads(sys.argv[2])))
    else:
        raise SystemExit(__doc__)
