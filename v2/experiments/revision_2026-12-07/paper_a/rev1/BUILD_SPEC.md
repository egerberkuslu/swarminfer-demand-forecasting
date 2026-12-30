# REV1 build specification (for the builders of the revision code)

The registration is `submission/paper_a/contract/REPAIR_PREREG_REV1.md` in the workspace repository `/home/ege/Desktop/zaman-serisi-yayin` (called Z below). This file says how the code that executes it is laid out, so that several builders can work without stepping on each other. Where this file and the registration differ, the registration wins and the builder reports the difference.

## Ground rules
- New code lives in `Z/experiments/revision_2026-12-07/paper_a/rev1/`. Nothing under `Z/src/`, `Z/pipeline/` or an earlier experiment folder changes its behaviour: import from them, copy a function when a change is needed and say so in a comment at the top of the copy.
- One environment: `Z/.tsfm-venv/bin/python`. If a library is missing there, stop and report; do not install anything.
- No program reads a test part unless its stage gate allows it (see Gates). A builder may read train, val-A and val-B of the five development traces while building. Nobody reads anything of the confirmation pool beyond what `build_pool` needs for admissibility.
- Every number that will be reported is written by a script to a JSON or CSV file under `rev1/out/`; nothing is typed by hand.
- Follow the coding discipline of the house: the simplest code that does the registered thing, no speculative options, small functions, assertions on shapes and on the absence of NaN, a docstring that says which section of the registration the function implements.
- Models to copy patterns from: `Z/experiments/audit_2026-11-01/paper_a/eqfm2/` (pool order, context cap, gates in `eqfm2_lib.py`, power, freeze, determinism) and `Z/experiments/audit_2026-10-18/paper_a/a_fm10/`.

## Layout
```
rev1/
  rev1_lib.py        parts, preprocessing, windows, context, scoring, closed-form weight, arms, bootstrap, gates, progress log
  parallel.py        resumable pool of worker processes that share the one GPU
  fm_infer.py        foundation models: point forecast (median) and quantiles at up to 512 real past points
  dec_expert.py      decomposition expert, variants V1, V2, V3, best-epoch restore
  deep_base.py       deep baselines: random search on val-A, best-epoch restore, training
  stat_base.py       statistical models and XGBoost with their selection moved to val-A
  stage_dev.py       stage D on the 25 development cells
  build_pool.py      pool of stage C1 (with --counts-only)
  stage_c1.py        stage C1: valb, power, test
  stage_c2.py        stage C2 on the AI-inference traces
  analyze_dev.py     tables and figure data of stage D, including the descriptive analyses of section 4
  analyze_c1.py      decisions of section 5, controls, secondary comparisons, sensitivity
  tests/             unit tests (pytest)
  out/               results (forecasts as .npz, summaries as .json/.csv), PROGRESS_REV1.md, env_rev1.json
```

## File formats
- A forecast file `out/<stage>/<part>/<series>__<model>__h<h>__s<seed>.npz` holds `y` (n, h) targets, `p` (n, h) point forecasts, both in scaled units, `t_last` (n,) int64 time stamps of the last target, and where the model gives them `q` (n, 9, h) for the quantiles 0.1 to 0.9. A sidecar `.json` holds series id, model, horizon, seed, lookback or context used, wall time, and the sha256 of the code file that produced it.
- All arms of one series, horizon and seed are scored on identical rows: `t_last` must be equal across the files of that group, and the scorer asserts it.

## Core functions of rev1_lib.py (signatures are binding, bodies are the builder's)
- `make_parts(n, fracs=(0.60, 0.10, 0.15, 0.15)) -> dict[str, tuple[int, int]]` index ranges of train, vala, valb, test.
- `preprocess(raw, parts) -> (scaled, info)` outlier threshold and scaler from train only, interpolation that never crosses into a later part; `info` records the threshold, the scaler and the counts of changed points per part.
- `window_ends(parts, part, h, need_context, stride) -> np.ndarray` the indices t of the last observed point of every window whose h targets all lie inside `part` and which has `need_context` real (non-missing, non-interpolated-across-part) past points.
- `context(scaled, t, length) -> np.ndarray` the last `length` points up to t.
- `scaled_rmse(y, p) -> float`, `mase`, `smape`, `peak_error(y, p, threshold)`.
- `closed_form_weight(y, p_dec, p_fm) -> dict` with `alpha_star`, `alpha` (clipped), `d`, and the three evaluations; `grid_weight(y, p_dec, p_fm, step=0.05)`.
- `arms(y_fit, dec_fit, fm_fit, y_eval, dec_eval, fm_eval) -> dict[str, np.ndarray]` forecasts of every arm of section 3.7 on the evaluation rows, weights fitted on the fit rows only.
- `cluster_bootstrap(values, clusters, n=10000, seed=20261207, level=...) -> (lo, hi)` and `block_bootstrap`.
- `require_stage(name)`, `require_commit()`, `assert_sealed()`, `progress(msg)` as in `eqfm2_lib.py`, with the environment variable `REV1_STAGE`.

## Parallel runner
`parallel.py` takes a list of jobs (a job is a picklable description with an output path), skips a job whose output exists, runs N worker processes (default 6, each with `torch.set_num_threads(2)`), restarts a worker that dies, writes one line per finished job to `out/PROGRESS_REV1.md`, and returns non-zero if any job failed twice. The first task of the builder is a timing probe: the same 12 decomposition-expert fits with 1, 3 and 6 workers, to fix N.

## Gates
`smoke` may read train, val-A and val-B of one development cell. `dev` may read everything of the five development traces. `pool` may read only what admissibility needs. `valb` may read train, val-A and val-B of the confirmation pool and refuses to run if any file exists under `out/c1/test/`. `test` runs only if the registration, the selection files and the pool file are tracked, unchanged against HEAD and contained in `origin/main`.

## Tests that must pass before any stage runs
- parts: no index in two parts; a window of part X has no target outside X; a window with fewer than the needed real past points is not returned.
- preprocess: changing any value of val-A, val-B or test leaves the threshold, the scaler and every train value unchanged.
- closed_form_weight: equals the argmin of a fine grid to 1e-6 on random data; returns 0 for identical forecasts.
- arms: every arm's weights are unchanged when the evaluation rows are replaced by random numbers.
- dec_expert V2: the training target of a window uses no observation after the window's own targets; the forecast of V1 through the new code equals the published V1 forecast on one cell to 1e-4.
- fm_infer: the same input twice gives identical output; a context of 512 real points is what the model receives (assert on the tensor length).

## Addendum of 7 December (after registration): model interface and who builds what
The registration as committed (`submission/paper_a/contract/REPAIR_PREREG_REV1.md`, commit 9d9f864be) is the reference; sections 3.2 to 3.9 there replace anything in this file that differs (per-model context maxima, causal fill, masked targets, val-A with a train prefix, the search spaces, the definitions of V1, V2 and V3, the fixed rules).

Every model module exposes the same two functions, so that the stage scripts treat all models alike:
```
fit(spec, series, parts, h, seed) -> handle
    spec    dict with the model name and its hyper-parameters
    series  1-D float array of one trace in scaled units, NaN where the raw data are missing (no filling done)
    parts   the dict of make_parts
    reads train and val-A only (val-A with the train prefix of 3.4); returns None for a zero-shot model
predict(handle, spec, series, t_ends, h) -> {"p": (n, h) array, "q": (n, 9, h) array or absent}
    t_ends  indices of the last observed point of each window; the function may use series[: t + 1] only
```
Inputs are built with `rev1_lib.context(series, t, length)`, which returns the gap-free history ending at t (it starts after the latest gap longer than 24 steps and carries the last observation forward over shorter gaps), at most `length` points.

Builders and files (nobody edits a file of another builder):
- core: `rev1_lib.py`, `parallel.py`, `tests/test_core.py`, plus `load_raw(trace)` for the five development traces, the AI-inference traces and the CESNET IP cache (hourly raw series with NaN for missing, before any outlier rule or filling).
- foundation models: `fm_infer.py`, `tests/test_fm.py`, `env_rev1.json` (revisions, sha256 of weights, context maxima).
- decomposition expert: `dec_expert.py`, `tests/test_dec.py`.
- baselines: `deep_base.py`, `stat_base.py`, `tests/test_base.py`.
- stages and analysis (after the four above): `stage_dev.py`, `build_pool.py`, `stage_c1.py`, `stage_c2.py`, `analyze_dev.py`, `analyze_c1.py`.
Nobody commits or pushes; the coordinator does.
