"""Tests of the stage scripts (stage_common.py, stage_dev.py; REPAIR_PREREG_REV1 3.6, 3.7, section 4, BUILD_SPEC).

1. mean-rank selection of 3.6 with ties (within a cell: average rank; over cells: the earlier candidate)
2. the job function is idempotent: a second call skips and leaves the files untouched
3. dev-val code paths cannot read val-B or test: a series whose val-B and test are NaN gives the same choices and scores
4. the arms loader refuses files with unequal t_last; the mixture weight ignores the evaluation rows
Run: env -u PYTHONPATH PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 ../../../../.tsfm-venv/bin/python -m pytest tests/test_stage.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import rev1_lib as R  # noqa: E402
import stage_common as SC  # noqa: E402
import stage_dev as SD  # noqa: E402


def _synthetic(path: Path, n=2600, seed=0, cut_after=None) -> str:
    """Positive hourly series with a daily cycle, a trend and noise; optionally NaN after the end of a part."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    x = 20 + 4 * np.sin(2 * np.pi * t / 24) + 0.002 * t + rng.normal(0, 0.5, n)
    if cut_after:
        x[R.make_parts(n)[cut_after][1] :] = np.nan
    np.save(path, x)
    return str(path)


# ----------------------------------------------------------------------------------------------------- 1. mean rank


def test_mean_rank_ties():
    order = ["a", "b", "c"]
    # cell 1: a < b < c; cell 2: b < a < c -> a and b both mean rank 1.5: the earlier (a) wins
    t = {
        "c1": {"a": [1.0], "b": [2.0], "c": [3.0]},
        "c2": {"a": [2.0], "b": [1.0], "c": [3.0]},
    }
    s = SC.mean_rank_select(t, order)
    assert s["mean_rank"] == {"a": 1.5, "b": 1.5, "c": 3.0} and s["chosen"] == "a"
    assert SC.mean_rank_select(t, ["b", "a", "c"])["chosen"] == "b"
    # within a cell equal RMSE share the average rank; seeds are averaged before ranking
    t2 = {"c1": {"a": [1.0, 3.0], "b": [2.0, 2.0], "c": [0.5, 0.5]}}
    s2 = SC.mean_rank_select(t2, order)
    assert (
        s2["cell_rank"]["c1"] == {"a": 2.5, "b": 2.5, "c": 1.0} and s2["chosen"] == "c"
    )
    # a clear winner
    t3 = {
        "c1": {"a": [3.0], "b": [2.0], "c": [1.0]},
        "c2": {"a": [3.0], "b": [1.0], "c": [2.0]},
    }
    assert (
        SC.mean_rank_select(t3, order)["chosen"] == "b"
    )  # b 1.5 vs c 1.5 -> b is earlier
    with pytest.raises(ValueError):
        SC.mean_rank_select({"c1": {"a": [1.0], "b": [np.inf], "c": [1.0]}}, order)
    with pytest.raises(ValueError):
        SC.mean_rank_select({"c1": {"a": [1.0], "c": [1.0]}}, order)


# --------------------------------------------------------------------------------------------------- 2. idempotent


def test_job_is_idempotent(tmp_path):
    sf = _synthetic(tmp_path / "x.npy")
    job = SC.make_job(
        tmp_path / "st",
        "synthetic",
        "naive",
        {"model": "naive", "length": 168},
        3,
        42,
        ["vala", "valb"],
        "valb",
        sf,
    )
    assert SC.run_forecast_job(job) == "done"
    files = [Path(o) for o in job["outs"]] + [
        Path(o).with_suffix(".json") for o in job["outs"]
    ]
    mt = [f.stat().st_mtime_ns for f in files]
    assert SC.run_forecast_job(job) == "skipped"
    assert [f.stat().st_mtime_ns for f in files] == mt
    d = SC.load_fc(job["outs"][1])
    n = len(d["t_last"])
    assert d["y"].shape == d["p"].shape == (n, 3) and d["t_last"].dtype == np.int64
    s, parts, _, _ = SC.load_series("synthetic", "valb", sf)
    assert np.array_equal(
        d["t_last"] - 3, R.window_ends(parts, "valb", 3, SC.NEED, 1, series=s)
    )
    side = json.loads(Path(job["outs"][1]).with_suffix(".json").read_text())
    assert (
        side["n_windows"] == n
        and side["wall_seconds_job"] > 0
        and "stage_common.py" in side["code_sha256"]
    )
    with pytest.raises(AssertionError):  # a job may not predict a part after its mask
        SC.make_job(
            tmp_path / "st",
            "synthetic",
            "naive",
            {"model": "naive", "length": 168},
            3,
            42,
            ["test"],
            "valb",
            sf,
        )


# ------------------------------------------------------------------------------------------ 3. dev-val never reads


def test_dev_val_jobs_cut_after_vala():
    J = SD.vala_jobs()
    jobs = J["warm"] + J["main"] + J["fm"]
    assert (
        len(J["fm"]) == 4 * 25 + 2 * 5
    )  # Bolt sizes per cell, MOIRAI patches per trace
    assert all(j["mask_after"] == "vala" and j["parts"] == ["vala"] for j in jobs)
    mo = {j["python"] for j in jobs if j.get("spec", {}).get("model") == "moirai_zs"}
    ar = {
        j["python"]
        for j in jobs
        if j.get("spec", {}).get("model") in ("arima", "farima")
    }
    assert mo == {"moirai"} and ar == {"audit"}
    # D6: GEANT windows need 168 past points and no GEANT job uses a lookback of 512; the others need 512
    for j in J["main"] + J["fm"]:
        assert j["need"] == (168 if j["trace"] == "geant" else 512)
        if j["trace"] == "geant":
            sp = j["spec"]
            L = sp.get(
                "input_chunk_length",
                sp.get("length", SC.DEC_LOOKBACK.get(sp.get("variant"), 0)),
            )
            assert L != 512, j["name"]
    n_geant_stat = sum(j["trace"] == "geant" and j["kind"] == "stat" for j in J["main"])
    assert (
        n_geant_stat == (4 + 2) * 5
    )  # one lookback each, XGBoost two depths, five horizons


def test_need_d8_d9():
    assert (
        SC.need_for("geant") == 168
        and SC.need_for("cesnet") == 512
        and SC.need_for("synthetic") == 512
    )
    assert (
        not SC.lookback_allowed("geant", 512)
        and SC.lookback_allowed("geant", 168)
        and SC.lookback_allowed("abilene", 512)
    )
    t = {
        "c1": {"a": [2.0], "b": [1.0], "c": [np.inf]},
        "c2": {"a": [1.0], "b": [2.0], "c": [0.5]},
    }
    with pytest.raises(ValueError):  # D8: no rank for a candidate that did not run
        SC.mean_rank_select(t, ["a", "b", "c"])
    # D8: the variant is chosen on the four traces where all three run; V3 falls back to V2 on GEANT
    assert SD.dec_traces() == [tr for tr in R.DEV_TRACES if tr != "geant"]
    assert (
        SC.dec_variant_for("geant", "V3") == "V2"
        and SC.dec_variant_for("cesnet", "V3") == "V3"
    )
    assert SC.dec_variant_for("geant", "V1") == "V1"
    J = SD.vala_jobs(groups=("dec",))
    assert {j["trace"] for j in J["main"]} == set(SD.dec_traces()) and len(
        J["main"]
    ) == 3 * 3 * 20
    # D9: TTM not run on GEANT; the fine-tuned Chronos-T5 gets the rule of the trace through its spec
    assert (
        not SC.runs_on("geant", "ttm_zs")
        and SC.runs_on("cesnet", "ttm_zs")
        and SC.runs_on("geant", "chronos_ft")
    )
    for tr, need in (("geant", 168), ("cesnet", 512)):
        j = SC.make_job(
            "st", tr, "chronos_ft", {"model": "chronos_ft"}, 6, 42, ["valb", "test"]
        )
        assert j["spec"]["need_context"] == need == j["need"]


def test_dev_test_jobs_d8_d9():
    import deep_base as DB
    import stat_base as SB

    sel = {
        "stat": {
            "choices": {
                "fixed": {m: SB.candidates(m)[0] for m in ("naive", "seasonal_naive")},
                **{
                    m: {
                        tr: {str(h): {"chosen": SB.candidates(m)[0]} for h in SC.H_ALL}
                        for tr in R.DEV_TRACES
                    }
                    for m in SD.STAT_CHOICE
                },
            }
        },
        "deep": {
            "choices": {
                f: {
                    tr: {"chosen": DB.published(f, i)}
                    for i, tr in enumerate(R.DEV_TRACES)
                }
                for f in SC.DEEP
            }
        },
        "fm": {
            "chronos_bolt": {"chosen": "chronos_bolt_small"},
            "moirai_zs": {"choices": {tr: {"chosen": 32} for tr in R.DEV_TRACES}},
        },
        "dec": {"chosen": "V3"},
    }
    J = SD.dev_test_jobs(sel)
    jobs = J["main"] + J["fm"]
    assert not [j for j in jobs if j["trace"] == "geant" and j["model"] == "ttm_zs"]
    assert len([j for j in jobs if j["model"] == "ttm_zs"]) == 4 * 5 * 2
    dec = {(j["trace"], j["spec"]["variant"]) for j in jobs if j["model"] == "dec"}
    assert dec == {(tr, "V2" if tr == "geant" else "V3") for tr in R.DEV_TRACES}
    assert all(j["need"] == SC.need_for(j["trace"]) for j in jobs)
    assert len([s for s in J["skipped"] if "ttm_zs" in s]) == 5


def test_t5_pairs_need_context():
    """D9: with min_need 168 a series with a late gap yields val-A pairs (left NaN padding to 512 columns, masked by the
    Chronos tokenizer); the default (a full 512-point context) is unchanged."""
    import fm_infer as F

    rng = np.random.default_rng(3)
    x = 20 + np.sin(np.arange(2600) * 2 * np.pi / 24) + rng.normal(0, 0.3, 2600)
    parts = R.make_parts(len(x))
    va0, va1 = parts["vala"]
    g = x.copy()
    g[
        va0 - 400 : va0 - 368
    ] = (
        np.nan
    )  # a 32-step gap: val-A origins have 368 to 660 gap-free points, some below 512
    ts = range(va0 - 1, va1 - 6)
    X0, Y0 = F._t5_pairs(g, ts, 6, 512)
    X1, Y1 = F._t5_pairs(g, ts, 6, 512, 168)
    assert len(X1) == len(ts) > len(X0) and X1.shape[1] == 512
    short = np.isnan(X1[:, 0])
    assert short.any() and np.isfinite(X1[~short]).all()
    assert all(
        np.isfinite(r[np.isfinite(r).argmax() :]).all() for r in X1
    )  # NaN only on the left
    # default unchanged: a full 512-point context for every pair, identical arrays with or without the argument
    Xd, Yd = F._t5_pairs(x, ts, 6, 512)
    Xe, Ye = F._t5_pairs(x, ts, 6, 512, 512)
    assert (
        np.isfinite(Xd).all()
        and np.array_equal(Xd, Xe)
        and np.array_equal(Yd, Ye, equal_nan=True)
    )
    assert np.array_equal(X0, X1[~short])


def test_dev_val_choices_ignore_valb_and_test(tmp_path):
    full = _synthetic(tmp_path / "full.npy")
    cut = _synthetic(tmp_path / "cut.npy", cut_after="vala")
    kw = dict(
        traces=("synthetic",),
        hs=(1, 3),
        groups=("stat",),
        stat_models=("theta", "xgboost"),
    )
    res = {}
    for tag, sf in (("full", full), ("cut", cut)):
        st = tmp_path / tag
        J = SD.vala_jobs(stage=st, series_files={"synthetic": sf}, **kw)
        for j in J["main"]:
            assert SC.run_forecast_job(j) == "done"
        res[tag] = SD.select_stat(
            stage=st, traces=("synthetic",), hs=(1, 3), models=("theta", "xgboost")
        )
    for m in ("theta", "xgboost"):
        for h in ("1", "3"):
            a, b = res["full"][m]["synthetic"][h], res["cut"][m]["synthetic"][h]
            assert a["chosen"] == b["chosen"] and a["chosen"] is not None
            assert [r["vala_rmse"] for r in a["rows"]] == [
                r["vala_rmse"] for r in b["rows"]
            ]


# --------------------------------------------------------------------------------------------------------- 4. arms


def _write_fc(stage, part, model, seed, t_last, y, p, h):
    f = SC.fc_path(stage, part, "synthetic", model, h, seed)
    SC._atomic_npz(f, {"y": y, "p": p, "t_last": np.asarray(t_last, np.int64)})
    f.with_suffix(".json").write_text("{}")
    return f


def test_load_group_refuses_unequal_t_last(tmp_path):
    y = np.zeros((5, 2))
    a = _write_fc(tmp_path, "test", "m1", 42, np.arange(5) + 10, y, y, 2)
    b = _write_fc(tmp_path, "test", "m2", 42, np.arange(5) + 11, y, y, 2)
    c = _write_fc(tmp_path, "test", "m3", 42, np.arange(5) + 10, y, y + 1, 2)
    with pytest.raises(ValueError, match="t_last"):
        SC.load_group([a, b])
    assert len(SC.load_group([a, c])) == 2


def test_mixture_weight_ignores_eval_rows(tmp_path):
    sf = _synthetic(tmp_path / "x.npy", cut_after="valb")
    s, parts, _, _ = SC.load_series("synthetic", "valb", sf)
    h = 3
    t = R.window_ends(parts, "valb", h, SC.NEED, 1, series=s)
    y = R.targets(s, t, h)
    rng = np.random.default_rng(1)
    fm = y + rng.normal(0, 0.3, y.shape)
    dec = y + rng.normal(0, 0.5, y.shape)
    st = tmp_path / "st"
    for m, p in (
        ("chronos_bolt", fm),
        ("dec", dec),
        ("seasonal_naive", y + 1),
        ("theta", y - 1),
    ):
        _write_fc(st, "valb", m, 42, t + h, y, p, h)
    r1 = SC.mixture_arms(
        st,
        "synthetic",
        h,
        42,
        mode="valb-half",
        mask_after="valb",
        series_file=sf,
        series_id=99,
    )
    k = len(t) // 2
    dec2 = dec.copy()
    dec2[k:] = rng.normal(
        0, 5, dec2[k:].shape
    )  # change only the evaluation rows of the decomposition forecast
    _write_fc(st, "valb", "dec", 42, t + h, y, dec2, h)
    r2 = SC.mixture_arms(
        st,
        "synthetic",
        h,
        42,
        mode="valb-half",
        mask_after="valb",
        series_file=sf,
        series_id=99,
    )
    for key in ("chas", "selection", "K1", "K2", "K3"):
        assert r1["weights"][key] == r2["weights"][key]
    assert 0 < r1["weights"]["chas"] < 1 and len(r1["y"]) == len(t) - k
    assert set(r1["fc"]) >= {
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
    }
    assert "test:expert" not in r1["missing"] and "valb:ref:tirex_zs" in r1["missing"]


def test_part_without_window_is_empty_not_fatal(tmp_path):
    """3.3: a part with no window of 512 gap-free past points (GEANT val-B) gives an empty file; arms refuse it."""
    x = np.load(_synthetic(tmp_path / "x.npy"))
    parts = R.make_parts(len(x))
    a = parts["valb"][0]
    x[
        a - 40 : a - 10
    ] = (
        np.nan
    )  # a 30-step gap late in val-A (as GEANT): no val-B window has 512 gap-free past points
    np.save(tmp_path / "g.npy", x)
    sf = str(tmp_path / "g.npy")
    st = tmp_path / "st"
    for m in (
        "chronos_bolt",
        "dec",
    ):  # stand-ins: naive forecasts under the expert and decomposition names
        job = SC.make_job(
            st,
            "synthetic",
            m,
            {"model": "naive", "length": 168},
            2,
            42,
            ["vala", "valb"],
            "valb",
            sf,
        )
        assert SC.run_forecast_job(job) == "done"
    d = SC.load_fc(SC.fc_path(st, "valb", "synthetic", "dec", 2, 42))
    assert (
        d["p"].shape == (0, 2)
        and SC.eval_rows(st, "valb-half", "synthetic", "dec", 2, 42) is None
    )
    with pytest.raises(ValueError, match="no weight"):
        SC.mixture_arms(
            st,
            "synthetic",
            2,
            42,
            mode="valb-half",
            mask_after="valb",
            series_file=sf,
            series_id=99,
        )


def test_learned_gate_hook(tmp_path, monkeypatch):
    """C31: when learned_gate is importable its two arms join the others; the gate gets 168-point contexts of the rows."""
    sf = _synthetic(tmp_path / "x.npy", cut_after="valb")
    s, parts, _, _ = SC.load_series("synthetic", "valb", sf)
    h = 2
    t = R.window_ends(parts, "valb", h, SC.NEED, 1, series=s)
    y = R.targets(s, t, h)
    st = tmp_path / "st"
    for m, off in (("chronos_bolt", 0.1), ("dec", -0.2)):
        _write_fc(st, "valb", m, 42, t + h, y, y + off, h)
    seen = {}

    class Fake:
        @staticmethod
        def gate_arms(yf, df, ff, cf, ye, de, fe, ce, h_, seed):
            seen.update(cf=cf.shape, ce=ce.shape, h=h_, seed=seed)
            return {
                "cha_l": 0.5 * (de + fe),
                "cha_lr": fe,
                "w_cha_l": 0.5,
                "w_cha_lr": 0.0,
            }

    monkeypatch.setitem(SC._GATE_STATE, "mod", Fake)
    r = SC.mixture_arms(
        st,
        "synthetic",
        h,
        42,
        mode="valb-half",
        mask_after="valb",
        series_file=sf,
        series_id=99,
    )
    k = len(t) // 2
    assert seen == {"cf": (k, 168), "ce": (len(t) - k, 168), "h": h, "seed": 42}
    assert (
        np.allclose(r["fc"]["cha_lr"], r["fc"]["expert"])
        and r["weights"]["cha_l"] == 0.5
    )
