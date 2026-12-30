"""Held-out round R on AI serving series (DEVIATIONS_REV1.md addition A2, paragraphs "Held-out round R" and "Protocol of
the round"; REPAIR_PREREG_REV1.md sections 3 and 5 as the round reuses them).

The round runs on the pool of build_pool_r.py (pool_r_rev1.json) the two steps of the confirmation stage, by calling
stage_c1.run_valb and stage_c1.run_test with the configuration of default_cfg():
  stage folders out/r/valb and out/r/test (out/r/test is the sealed folder of the val-B step), the series of the pool
  file read by build_pool_r.load_pool_series (10-minute steps), horizons 1, 6, 24, decomposition seeds 42, 123, 2024,
  stride 1, windows with 512 gap-free past points, season length 144 steps (one day) for the decomposition expert
  (dec_period.py), the seasonal-naive control K1 and the Theta control K2 (c2_models.py; K2 chooses its lookback 168 or
  512 on val-A as in C1), the decomposition variant and the Chronos-Bolt size chosen in dev-val (sel_rev1_dec.json,
  sel_rev1_fm.json), Chronos-2 as the only candidate in the slot of the newer model (E2) for every series, Chronos-Bolt,
  Chronos-2 and TiRex forecast on val-B and test (reference ensemble and the members of A1), the arms and controls of
  3.7 and K4 of D10, selection files sel_rev1_r_e2.json and sel_rev1_r_k2.json. The stop of D15 (exit code 3 when
  forecast jobs failed twice) is stage_c1's.

What differs from stage C1, and how (round_r() rebinds four names of stage_c1 for the duration of a step and restores
them; stage_c1.py itself is not changed, so the code hashes recorded by stage C1 stay valid):
  pool         stage_c1.pool -> pool_r: the series of pool_r_rev1.json; the family takes the place of the institution
               (rows, clusters and strata carry the family name); refuses when the pool file says the round is not run.
  _run         jobs are routed to c2_models.run_job: a job whose spec carries a period runs dec_period or c2_models
               (as in stage C2), the cache-filling job of the decomposition expert becomes the one of dec_period.
  CS           c1_stats as stage_c1 sees it, with checks_56 replaced by checks_56_r: the check of 5.6 on K4 (D10) with
               the interval of A2 (percentile bootstrap over series stratified by family, 10,000 resamples, generator
               seed 20261207, two-sided 97.5 %) in place of the cluster-robust interval, which three families do not
               support (A2).
  power        5.8 does not apply to the round (A2 has no power rule); power.json says so and its flag is never set,
               so stage_c1.test_preconditions refuses the test step only on an incomplete val-B step or a failed check.

Gates (the launcher run_r.sh sets REV1_STAGE):
  valb  REV1_STAGE=valb; refuses if any file exists under out/r/test; refuses unless the pool file, DEVIATIONS_REV1.md
        and the code of the round are committed, unchanged and in origin/main (A2: "The pool file is committed and
        pushed before val-B of the pool is read"; "the modules ... for the round ... are committed before ... val-B of
        the pool is read"). rev1_lib.require_stage("valb") is not used: its seal is out/c1/test.
  test  rev1_lib.require_stage("test") (registration, every sel_rev1_*.json including the two of the round, the C1
        pool file) and the same commit check of the round's files.

  --plan    job counts and the window grid per part and horizon from the time stamps only; reads no value.
  --smoke   REV1_STAGE=smoke: two pool series cut after val-A (only train and val-A values are parsed), the val-A
            forecasts of every model of the round in out/r_smoke/, one decomposition seed; timing in smoke_report.json.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_pool_r as BPR  # noqa: E402
import c1_stats as CS  # noqa: E402
import c2_models as CM  # noqa: E402
import rev1_lib as R  # noqa: E402
import stage_c1 as C1  # noqa: E402
import stage_common as SC  # noqa: E402

STAGE_VALB, STAGE_TEST = "r/valb", "r/test"
PERIOD = 144  # A2: season length 144 steps (one day at 10 minutes)
HS = (1, 6, 24)  # A2
SEEDS = (42, 123, 2024)  # A2
STRIDE, NEED = 1, 512  # A2, 3.3
E2_ONLY = (
    "chronos2_zs",
)  # A2: Chronos-2 in the slot of the newer model, no per-series selection
DEVIATIONS = R.Z / "submission" / "paper_a" / "contract" / "DEVIATIONS_REV1.md"
ROUND_CODE = ("stage_r.py", "build_pool_r.py", "tests/test_stage_r.py")
CODE_HASHED = (
    "stage_r.py",
    "build_pool_r.py",
    "stage_c1.py",
    "c1_stats.py",
    "c2_models.py",
    "dec_period.py",
    "stage_common.py",
    "rev1_lib.py",
)


def default_cfg() -> dict:
    """stage_c1.default_cfg with the settings of the round (module docstring); tests pass their own."""
    import stat_base as SB

    cfg = C1.default_cfg()
    dec = json.loads(Path(cfg["sel_dec"]).read_text())["chosen"]
    cfg.update(
        stage_valb=STAGE_VALB,
        stage_test=STAGE_TEST,
        series_dir=R.OUT / "r" / "series",
        test_series_dir=R.OUT / "r" / "test" / "series",
        sealed=(R.OUT / "r" / "test",),
        pool_file=BPR.POOL_R_FILE,
        load_raw=functools.partial(BPR.load_pool_series, pool_file=BPR.POOL_R_FILE),
        sel_e2=HERE / "sel_rev1_r_e2.json",
        sel_k2=HERE / "sel_rev1_r_k2.json",
        hs=HS,
        seeds=SEEDS,
        stride=STRIDE,
        need=NEED,
        period=PERIOD,
        e2_candidates=E2_ONLY,
        k2_candidates=[
            (f"theta-L{c['length']}", {**c, "period": PERIOD})
            for c in SB.candidates("theta")
        ],
        spec_override={
            "dec": {
                "variant": dec,
                "period": PERIOD,
            },  # lookback of the variant (V3: 512)
            "seasonal_naive": {**C1.K1_SPEC, "period": PERIOD},
            "tirex_zs": {
                "model": "tirex_zs"
            },  # reference ensemble member (stage_c1 takes it from the E2 list)
        },
        commit_files=[BPR.POOL_R_FILE, DEVIATIONS, *(HERE / f for f in ROUND_CODE)],
        smoke_stage=R.OUT / "r_smoke",
    )
    return cfg


# ------------------------------------------------------------------------------------------- replacements in stage_c1


def pool_r(cfg) -> list[dict]:
    """The series of the pool of round R as {id, trace, institution (= family), family}."""
    p = json.loads(Path(cfg["pool_file"]).read_text())
    if not p.get("round_runs"):
        raise SystemExit(
            f"{Path(cfg['pool_file']).name}: {p.get('n_selected')} series passed, fewer than {p.get('min_pool')}; "
            "the round is not run and the evaluation stays descriptive (A2)"
        )
    out = [
        {
            "id": int(s["id"]),
            "trace": s["trace"],
            "institution": s["family"],
            "family": s["family"],
        }
        for s in p["series"]
    ]
    assert out and len({s["id"] for s in out}) == len(out) == len(
        {s["trace"] for s in out}
    )
    return out


def route(job, period, need) -> dict:
    """A job of stage_c1 as stage C2 runs it: a spec with a period goes to dec_period or c2_models; the cache-filling job of
    dec_expert becomes that of dec_period (same series file, parts and mask)."""
    kind = job.get("kind")
    if kind == "warm":
        w = CM.warm_period_job(
            job["stage"],
            job["trace"],
            job["L"],
            period,
            job["parts"],
            need,
            job["mask_after"],
        )
        w["series_file"] = job["series_file"]
        return w
    spec = job.get("spec", {})
    if "period" in spec and kind in ("dec", "stat"):
        assert int(spec["period"]) == period, (job["name"], spec)
        return {**job, "module": "dec_period" if kind == "dec" else "c2_models"}
    return job


def _run_r(cfg, jobs, workers) -> int:
    jobs = [route(j, cfg["period"], cfg["need"]) for j in jobs]
    if cfg["runner"] is not None:
        return cfg["runner"](jobs, workers)
    return CM.run_jobs(jobs, workers)


def control_check_r(g, weights, level=CS.LEVEL_PRIMARY, w_max=CS.K3_WEIGHT_MAX) -> dict:
    """5.6 with D10 and the interval of A2: PASS when the lower bound of the two-sided 97.5 % percentile bootstrap interval
    (series resampled within family) of the control's gain is not above 0 and the median weight is at most 0.05.
    """
    gf = CS.finite(g)
    lo, hi = CS.stratified_series_bootstrap(
        gf, level=level
    )  # strata: the 'institution' column, i.e. the family
    w = np.asarray(weights, np.float64)
    assert w.ndim == 1 and len(w) and np.isfinite(w).all()
    med = float(np.median(w))
    ok_lo, ok_w = bool(lo <= 0), bool(med <= w_max)
    return {
        "mean": float(gf["G"].mean()),
        "lo": lo,
        "hi": hi,
        "level": level,
        "n": int(len(gf)),
        "interval": "percentile bootstrap over series stratified by family, 10,000 resamples, seed 20261207 (A2)",
        "median_weight": med,
        "lo_not_above_0": ok_lo,
        "median_weight_at_most_0.05": ok_w,
        "verdict": "PASS" if ok_lo and ok_w else "STOP",
    }


def checks_56_r(rows, ws, hs=HS) -> dict:
    """c1_stats.checks_56 with control_check_r: verdict on K4 for E1 and E2, K3 reported as shrinkage (no verdict)."""
    out = {
        "registration": "REPAIR_PREREG_REV1.md 5.6 with D10 (verdict on K4); interval of DEVIATIONS_REV1.md A2"
    }
    for e in ("E1", "E2"):
        out[e] = {}
        for k, label in (("K4", "K4"), ("K3", "K3_shrinkage_toward_train_mean")):
            if not len(rows) or e not in set(rows["expert"]):
                out[e][label] = {"verdict": "STOP", "reason": "no rows"}
                continue
            g = CS.finite(CS.gains(rows, e, k, hs=hs))
            w = (
                ws[ws["expert"] == e]
                .drop_duplicates(["series", "h"])[k]
                .to_numpy(np.float64)
            )
            c = (
                control_check_r(g, w)
                if len(g) >= 2
                else {"verdict": "STOP", "reason": "fewer than two series"}
            )
            if k == "K3":
                c = {x: v for x, v in c.items() if x != "verdict"}
            out[e][label] = c
    out["verdict"] = (
        "PASS"
        if all(out[e]["K4"]["verdict"] == "PASS" for e in ("E1", "E2"))
        else "STOP"
    )
    return out


def power_r(rows, hs) -> dict:
    return {
        "registration": "DEVIATIONS_REV1.md A2",
        "applies": False,
        "note": "5.8 is not part of round R; its interval is the family-stratified bootstrap of A2",
        "flag_sd_above_1.5_or_icc_above_0.4": False,
    }


class _StatsR:
    """c1_stats as stage_c1 sees it during round R: checks_56 is checks_56_r, everything else is c1_stats."""

    checks_56 = staticmethod(checks_56_r)

    def __getattr__(self, name):
        return getattr(CS, name)


@contextlib.contextmanager
def round_r():
    """Rebinds stage_c1.pool, _run, power and CS for the round (module docstring) and restores them on exit."""
    new = {"pool": pool_r, "_run": _run_r, "power": power_r, "CS": _StatsR()}
    old = {k: getattr(C1, k) for k in new}
    for k, v in new.items():
        setattr(C1, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(C1, k, v)


# ------------------------------------------------------------------------------------------------------ gates, steps


def gate(step, cfg) -> None:
    """Module docstring, "Gates"."""
    if os.environ.get("REV1_STAGE") != step:
        raise R.SealError(
            f"REV1_STAGE={os.environ.get('REV1_STAGE')!r}, this program needs {step!r}"
        )
    if step == "valb":
        R.assert_sealed(cfg["sealed"])
        res = R.commit_check(R.Z, cfg["commit_files"])
    elif step == "test":
        R.require_stage("test")
        res = R.commit_check(R.Z, cfg["commit_files"], fetch=False)
    else:
        raise ValueError(step)
    R.progress(
        f"round R {step}: commit check passed: "
        + ", ".join(f"{Path(f).name}@{c[:9]}" for f, c in res.items())
    )


def _stamp(path, cfg) -> None:
    """Adds the round's identity and code hashes to a status file written by stage_c1."""
    p = Path(path)
    if p.exists():
        st = json.loads(p.read_text())
        st.update(
            round="R (DEVIATIONS_REV1.md A2)",
            pool_file=str(cfg["pool_file"]),
            code_sha256_round={f: R.sha256_file(HERE / f) for f in CODE_HASHED},
        )
        SC.write_json(p, st)


def run_step(step, cfg) -> int:
    """valb or test of the round (gate checked by the caller)."""
    R.progress(
        f"round R {step}: start (stage_c1 steps with the configuration of stage_r; log lines say 'c1')"
    )
    with round_r():
        rc = C1.run_valb(cfg) if step == "valb" else C1.run_test(cfg)
    d = SC.stage_dir(cfg["stage_valb"] if step == "valb" else cfg["stage_test"])
    _stamp(d / ("valb_status.json" if step == "valb" else "test_status.json"), cfg)
    R.progress(f"round R {step}: end, exit {rc}")
    return rc


# ------------------------------------------------------------------------------------------------------- plan, smoke


def plan_r(cfg) -> dict:
    """Windows per part and horizon on the regular grid of the pool (time stamps only: every step present) and job counts."""
    p = json.loads(Path(cfg["pool_file"]).read_text())
    n, ns = int(p["n_steps"]), int(p["n_selected"])
    parts = R.make_parts(n)
    zeros = np.zeros(n)
    grid = {
        q: {
            h: int(
                len(
                    R.window_ends(parts, q, h, cfg["need"], cfg["stride"], series=zeros)
                )
            )
            for h in cfg["hs"]
        }
        for q in ("vala", "valb", "test")
    }
    H, S, K = len(cfg["hs"]), len(cfg["seeds"]), len(cfg["k2_candidates"])
    return {
        "n_steps": n,
        "parts": {k: list(v) for k, v in parts.items()},
        "series": ns,
        "round_runs": p["round_runs"],
        "windows_per_series": grid,
        "jobs": {
            "valb": {
                "warm": ns,
                "dec": ns * H * S,
                "stat": ns * H * (1 + K + 1),
                "fm": ns * H * 5,
                "arms": ns * H * S * 2,
            },
            "test": {
                "warm": ns,
                "dec": ns * H * S,
                "stat": ns * H * 2,
                "fm": ns * H * 3,
                "arms": ns * H * S * 2,
            },
        },
        "fm_windows_per_model": {
            "chronos_bolt": ns * sum(grid["vala"].values())
            + ns * sum(grid["valb"].values())
            + ns * sum(grid["test"].values()),
            "chronos2_zs": ns * sum(grid["vala"].values())
            + ns * sum(grid["valb"].values())
            + ns * sum(grid["test"].values()),
            "tirex_zs": ns * sum(grid["valb"].values())
            + ns * sum(grid["test"].values()),
        },
    }


def smoke(cfg, n_series=2) -> int:
    """--smoke (module docstring). Reads train and val-A values of the first n_series of the pool only."""
    R.require_stage("smoke")
    st = Path(cfg["smoke_stage"])
    sd = st / "series"
    sd.mkdir(parents=True, exist_ok=True)
    pl = pool_r(cfg)[:n_series]
    pool = json.loads(Path(cfg["pool_file"]).read_text())
    parts = R.make_parts(int(pool["n_steps"]))
    end = parts["vala"][1]
    sf = {}
    for s in pl:
        raw = BPR.load_pool_series(s["id"], cfg["pool_file"], until=end)
        x = raw.to_numpy(np.float64)
        assert np.isnan(x[end:]).all()
        f = sd / f"{s['trace']}__vala.npy"
        np.save(f, x)
        SC.write_json(
            f.with_suffix(".json"),
            {
                "id": s["id"],
                "start": str(raw.index[0]),
                "freq": raw.index.freqstr,
                "n": len(x),
                "cut_after": "vala",
                "sha256": R.sha256_file(f),
            },
        )
        sf[s["trace"]] = str(f)
    sp = C1.specs(cfg, C1.load_sel(cfg))
    g = {"warm": [], "main": [], "fm": []}
    seed = cfg["seeds"][0]
    for s in pl:
        tr, f = s["trace"], sf[s["trace"]]
        g["warm"].append(
            SC.warm_job(
                st, tr, SC.DEC_LOOKBACK[sp["dec"]["variant"]], ["vala"], "vala", f
            )
        )
        for h in cfg["hs"]:
            mk = lambda name, spec, sd_=SC.DET_SEED: SC.make_job(  # noqa: E731
                st,
                tr,
                name,
                spec,
                h,
                sd_,
                ["vala"],
                "vala",
                f,
                stride=cfg["stride"],
                need=cfg["need"],
            )
            g["main"] += [
                mk("dec", sp["dec"], seed),
                mk("seasonal_naive", sp["seasonal_naive"]),
            ]
            g["main"] += [mk(n, spec) for n, spec in cfg["k2_candidates"]]
            g["fm"] += [mk(m, sp[m]) for m in (C1.E1, *E2_ONLY, "tirex_zs")]
    R.progress(
        f"round R smoke: {len(pl)} series cut after val-A; {sum(map(len, g.values()))} jobs in {st}"
    )
    t0 = time.time()
    with round_r():
        if cfg["check_weights"]:
            SC.check_weights_all()
        rc = C1._run_groups(cfg, g)
    rows = []
    for j in g["main"] + g["fm"]:
        for o in j["outs"]:
            side = Path(o).with_suffix(".json")
            if side.exists():
                d = json.loads(side.read_text())
                rows.append(
                    {
                        k: d.get(k)
                        for k in (
                            "series",
                            "model",
                            "h",
                            "seed",
                            "n_windows",
                            "fit_seconds",
                            "predict_seconds",
                            "wall_seconds_job",
                            "gpu_peak_mb",
                            "ctx_len_min",
                            "ctx_len_max",
                            "lookback",
                        )
                    }
                    | {
                        "period": (d.get("fit_meta") or {}).get(
                            "period", d["spec"].get("period")
                        )
                    }
                )
    rep = {
        "registration": "DEVIATIONS_REV1.md A2; smoke of round R on train and val-A only",
        "rc": rc,
        "minutes": (time.time() - t0) / 60,
        "series": [s["trace"] for s in pl],
        "windows_from_time_stamps": plan_r(cfg)["windows_per_series"],
        "jobs": rows,
        "missing": [
            j["name"] for j in g["main"] + g["fm"] if not Path(j["out"]).exists()
        ],
    }
    SC.write_json(st / "smoke_report.json", rep)
    R.progress(
        f"round R smoke: exit {rc}, {len(rows)} forecast files, {len(rep['missing'])} jobs missing"
    )
    return rc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--fm-workers", type=int, default=3)
    ap.add_argument(
        "--plan", action="store_true", help="job counts and window grid, reads no value"
    )
    ap.add_argument(
        "--smoke",
        action="store_true",
        help="val-A forecasts of two pool series in out/r_smoke",
    )
    a = ap.parse_args(argv)
    cfg = default_cfg()
    cfg["workers"], cfg["fm_workers"] = a.workers, a.fm_workers
    if a.plan:
        print(json.dumps(plan_r(cfg), indent=1))
        return 0
    if a.smoke:
        return smoke(cfg)
    step = os.environ.get("REV1_STAGE")
    if step not in ("valb", "test"):
        raise SystemExit(f"REV1_STAGE must be valb or test, not {step!r}")
    gate(step, cfg)
    return run_step(step, cfg)


if __name__ == "__main__":
    sys.exit(main())
