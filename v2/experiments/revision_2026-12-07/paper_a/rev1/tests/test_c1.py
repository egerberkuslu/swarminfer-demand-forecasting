"""Tests of stage C1 and C2 code on synthetic data (REPAIR_PREREG_REV1.md 3.6, 5.4 to 5.8, section 6; DEVIATIONS D3).

1. the E2 choice of 3.6 with ties (order Chronos-2, TiRex, FlowState, TimesFM-3.0)
2. the K3 check of 5.6: STOP for a control made informative on purpose, PASS for pure noise
3. the decision of 5.5 and the smallest delta on hand-made gains (CR2 interval recomputed independently)
4. step valb cannot read test (series whose test part is NaN give the same outputs) and refuses when a test output exists
5. Holm over the family and the attribution verdict of 5.7 on hand-made p-values
6. analyze_c1 refuses to run without test outputs
7. dec_period equals dec_expert for period 24 and lookback 168 (V2 and V1); c2_models equals stat_base for period 24,
   also through the job function of stage C2; the power simulation and its flag
Run: env -u PYTHONPATH PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 ../../../../.tsfm-venv/bin/python -m pytest tests/test_c1.py -p no:cacheprovider
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import analyze_c1 as A1  # noqa: E402
import c1_stats as CS  # noqa: E402
import rev1_lib as R  # noqa: E402
import stage_c1 as C1  # noqa: E402
import stage_common as SC  # noqa: E402


@pytest.fixture(autouse=True)
def _log(tmp_path, monkeypatch):
    """Progress lines of the tests go to a temporary file, never to out/PROGRESS_REV1.md of the running stage."""
    monkeypatch.setattr(R, "LOG", tmp_path / "PROGRESS_TEST.md")


# ------------------------------------------------------------------------------------------------------ 1. E2 choice


def test_e2_choice_with_ties():
    hs = (1, 6, 24)
    t = {
        # TiRex lowest
        "a": {
            "chronos2_zs": dict.fromkeys(hs, 0.5),
            "tirex_zs": dict.fromkeys(hs, 0.4),
            "flowstate_zs": dict.fromkeys(hs, 0.45),
            "timesfm3_zs": dict.fromkeys(hs, 0.6),
        },
        # exact tie of the mean between FlowState and TimesFM-3.0 -> FlowState (earlier)
        "b": {
            "chronos2_zs": dict.fromkeys(hs, 0.5),
            "tirex_zs": dict.fromkeys(hs, 0.5),
            "flowstate_zs": {1: 0.2, 6: 0.3, 24: 0.4},
            "timesfm3_zs": {1: 0.4, 6: 0.3, 24: 0.2},
        },
        # all four tied -> Chronos-2
        "c": {c: dict.fromkeys(hs, 0.25) for c in CS.E2_ORDER},
        # the best on h = 1 is not the best on the mean; a failed candidate (inf) is never chosen
        "d": {
            "chronos2_zs": {1: 0.1, 6: 0.9, 24: 0.9},
            "tirex_zs": {1: 0.3, 6: 0.3, 24: 0.3},
            "flowstate_zs": {1: 0.0, 6: np.inf, 24: 0.0},
            "timesfm3_zs": dict.fromkeys(hs, 0.35),
        },
        # nothing finite
        "e": {c: dict.fromkeys(hs, np.nan) for c in CS.E2_ORDER},
    }
    ch = CS.choose_e2(t, hs)
    assert {k: v["chosen"] for k, v in ch.items()} == {
        "a": "tirex_zs",
        "b": "flowstate_zs",
        "c": "chronos2_zs",
        "d": "tirex_zs",
        "e": None,
    }
    assert ch["b"]["mean_rmse"]["flowstate_zs"] == ch["b"]["mean_rmse"]["timesfm3_zs"]
    # a different tie order changes only the tied case
    rev = CS.choose_e2(t, hs, order=tuple(reversed(CS.E2_ORDER)))
    assert (
        rev["b"]["chosen"] == "timesfm3_zs"
        and rev["c"]["chosen"] == "timesfm3_zs"
        and rev["a"]["chosen"] == "tirex_zs"
    )


# ----------------------------------------------------------------------------------------------------------- 2. K3


def _k3_frame(informative, n_series=24, seed=1):
    """Per series: an expert forecast fm, targets y = fm + e with e independent of fm (the expert is a conditional mean,
    so its error is uncorrelated with its forecast), and the K3 forecast: Gaussian noise with the mean and SD of the
    series (pure noise) or the target plus small noise (informative on purpose). The weight is fitted on the first half
    of the windows and the gain scored on the second (C30), as stage_common.mixture_arms does for K3. (With y = fm + e
    and fm independent of e, independent noise gets weight 0 in expectation; a 'forecast' fm = y + e with e independent
    of y would not be a conditional mean, and noise would then earn a positive shrinkage weight.)
    """
    rng = np.random.default_rng(seed)
    rows, w = [], []
    for s in range(n_series):
        fm = rng.normal(0, 0.95, (120, 6))
        y = fm + rng.normal(0, 0.3, fm.shape)
        noise = (
            y + rng.normal(0, 0.1, y.shape)
            if informative
            else rng.normal(0, 1, y.shape)
        )
        a = R.closed_form_weight(y[:60], noise[:60], fm[:60])["alpha"]
        mix = a * noise[60:] + (1 - a) * fm[60:]
        re, rm = R.scaled_rmse(y[60:], fm[60:]), R.scaled_rmse(y[60:], mix)
        rows.append(
            {"series": f"s{s}", "institution": s % 4, "G": 100 * (re - rm) / re}
        )
        w.append(a)
    return pd.DataFrame(rows), np.array(w)


def test_k3_check_stop_and_pass():
    g, w = _k3_frame(informative=True)
    c = CS.k3_check(g, w)
    assert c["verdict"] == "STOP" and c["lo"] > 0 and c["median_weight"] > 0.05
    g, w = _k3_frame(informative=False)
    c = CS.k3_check(g, w)
    assert c["verdict"] == "PASS" and c["lo"] <= 0 and c["median_weight"] <= 0.05
    # each condition alone is enough to stop
    g0 = pd.DataFrame(
        {
            "series": list("abcdef"),
            "institution": [0, 0, 1, 1, 2, 2],
            "G": [-1.0, 0.5, -0.5, 0.2, 0.1, -0.3],
        }
    )
    assert CS.k3_check(g0, [0.0] * 6)["verdict"] == "PASS"
    assert CS.k3_check(g0, [0.2] * 6)["verdict"] == "STOP"
    assert CS.k3_check(g0.assign(G=g0["G"] + 5), [0.0] * 6)["verdict"] == "STOP"


# ------------------------------------------------------------------------------------------------- 3. decision 5.5


def _cr2_by_hand(g, cl, level):
    g, cl = np.asarray(g, float), np.asarray(cl)
    N, m = len(g), g.mean()
    V, ss = 0.0, 0.0
    for k in np.unique(cl):
        idx = cl == k
        V += (g[idx] - m).sum() ** 2 / (1 - idx.sum() / N)
        ss += idx.sum() ** 2
    se, df = np.sqrt(V / N**2), N**2 / ss
    q = sps.t.ppf(1 - (1 - level) / 2, df)
    return m - q * se, m + q * se


@pytest.mark.parametrize(
    "shift,spread,want",
    [
        (3.0, 0.3, "RELEVANT BENEFIT"),
        (0.5, 0.05, "SMALL BENEFIT"),
        (0.0, 0.05, "EQUIVALENT"),
        (-3.0, 0.3, "WORSE"),
        (0.2, 30.0, "UNDETERMINED"),
    ],
)
def test_decision_and_smallest_delta(shift, spread, want):
    base = np.array([-1.0, 0.4, 1.2, -0.3, 0.8, -0.6, 0.1, -0.9, 0.5, 0.2, -0.4, 0.3])
    cl = [0, 0, 0, 0, 1, 1, 1, 2, 2, 3, 3, 3]
    gv = shift + spread * base
    g = pd.DataFrame(
        {"series": [f"s{i}" for i in range(12)], "institution": cl, "G": gv}
    )
    pr = CS.primary(g)
    lo, hi = _cr2_by_hand(gv, cl, 0.975)
    assert (
        pr["lo"] == pytest.approx(lo)
        and pr["hi"] == pytest.approx(hi)
        and pr["level"] == 0.975
    )
    assert pr["decision"] == want
    assert pr["delta_min"] == pytest.approx(max(-lo, hi))
    # the smallest delta makes the interval lie inside (-delta, delta) for any larger margin
    d = pr["delta_min"] + 1e-9
    assert lo > -d and hi < d


def test_decide_order_and_vector():
    assert (
        R.decide(-0.8, -0.1, 1.0) == "WORSE"
    )  # inside the margin but below 0: WORSE first (C12)
    assert R.decide(0.1, 1.0, 1.0) == "RELEVANT BENEFIT"
    assert R.decide(-0.5, 0.99, 1.0) == "EQUIVALENT"
    rng = np.random.default_rng(3)
    L = rng.normal(0, 1, 500)
    U = L + rng.uniform(0, 2, 500)
    assert list(CS.decide_vec(L, U, 1.0)) == [R.decide(a, b, 1.0) for a, b in zip(L, U)]


# -------------------------------------------------------------------------------------- 4. valb never reads test


def _series(n, seed, test_nan):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    x = 1e6 * (5 + 2 * np.sin(2 * np.pi * t / 24) + 0.001 * t + rng.normal(0, 0.3, n))
    x[rng.choice(n, 10, replace=False)] = np.nan
    parts = R.make_parts(n)
    if test_nan:
        x[parts["test"][0] :] = np.nan
    else:
        x[parts["test"][0] :] = rng.normal(
            0, 1e7, n - parts["test"][0]
        )  # garbage that would change every output
    return pd.Series(x, index=pd.date_range("2023-10-09", periods=n, freq="h"))


STUB = {
    "dec": {"model": "seasonal_naive", "length": 168},
    "chronos_bolt": {"model": "naive", "length": 168},
    "chronos2_zs": {"model": "naive", "length": 168},
    "tirex_zs": {"model": "seasonal_naive", "length": 168},
    "flowstate_zs": {"model": "naive", "length": 168},
    "timesfm3_zs": {"model": "seasonal_naive", "length": 168},
}


def _cfg(root: Path, test_nan: bool) -> dict:
    root.mkdir(parents=True, exist_ok=True)
    ids = [101, 102, 103, 104, 105, 106]
    inst = [1, 1, 1, 2, 2, 3]
    (root / "pool.json").write_text(
        json.dumps(
            {
                "caps": [15, 5],
                "series": [
                    {"id": i, "institution": g, "subnet": g * 10}
                    for i, g in zip(ids, inst)
                ],
            }
        )
    )
    data = {i: _series(2000, i, test_nan) for i in ids}
    cfg = C1.default_cfg()

    def seq(jobs, n=1):
        for j in jobs:
            SC.run_forecast_job(j)
        return 0

    def seq_arms(jobs):
        for j in jobs:
            C1.arm_job(j)
        return 0

    cfg.update(
        stage_valb=root / "c1" / "valb",
        stage_test=root / "c1" / "test",
        series_dir=root / "c1" / "series",
        test_series_dir=root / "c1" / "test" / "series",
        sealed=(root / "c1" / "test",),
        pool_file=root / "pool.json",
        load_raw=lambda sid: data[sid].copy(),
        sel_dec=root / "sel_rev1_dec.json",
        sel_fm=root / "sel_rev1_fm.json",
        sel_e2=root / "sel_rev1_c1_e2.json",
        sel_k2=root / "sel_rev1_c1_k2.json",
        hs=(1, 6),
        seeds=(42, 123),
        k2_candidates=[
            ("theta-L168", {"model": "naive", "length": 168}),
            ("theta-L512", {"model": "seasonal_naive", "length": 512}),
        ],
        spec_override=dict(STUB),
        runner=seq,
        arm_runner=seq_arms,
        gate=False,
        check_weights=False,
    )
    return cfg


def test_valb_never_reads_test_and_refuses_after_test(tmp_path):
    out = {}
    for tag, nan in (("garbage", False), ("nan", True)):
        cfg = _cfg(tmp_path / tag, nan)
        assert C1.run_valb(cfg) == 0
        d = SC.stage_dir(cfg["stage_valb"])
        st = json.loads((d / "valb_status.json").read_text())
        assert (
            st["complete"]
            and st["n_series_kept"] == 6
            and not st["removed_before_test"]
        )
        out[tag] = {
            "gains": pd.read_csv(d / "gains_valb.csv"),
            "metrics": pd.read_csv(d / "metrics_seed.csv"),
            "sanity": json.loads((d / "sanity.json").read_text()),
            "power": json.loads((d / "power.json").read_text()),
            "e2": json.loads(cfg["sel_e2"].read_text())["choices"],
            "k2": json.loads(cfg["sel_k2"].read_text())["choices"],
            "files": {
                p.relative_to(d): SC.load_fc(p) for p in sorted(d.glob("val*/*.npz"))
            },
        }
        assert not (
            tmp_path / tag / "c1" / "test"
        ).exists()  # valb writes nothing under the sealed directory
    a, b = out["garbage"], out["nan"]
    pd.testing.assert_frame_equal(a["gains"], b["gains"])
    pd.testing.assert_frame_equal(a["metrics"], b["metrics"])
    assert (
        a["sanity"] == b["sanity"]
        and a["power"] == b["power"]
        and a["e2"] == b["e2"]
        and a["k2"] == b["k2"]
    )
    assert a["files"].keys() == b["files"].keys() and len(a["files"]) > 0
    for k in a["files"]:
        for arr in a["files"][k]:
            assert np.array_equal(
                a["files"][k][arr], b["files"][k][arr], equal_nan=True
            ), (k, arr)
    assert set(a["gains"]["arm"]) >= {
        "chas",
        "K1",
        "K2",
        "K3",
        "average",
        "selection",
        "lsq",
        "rolling",
        "hedge",
        "ref_ensemble",
        "K4",
    }
    assert set(a["sanity"]["E1"]) == {"K4", "K3_shrinkage_toward_train_mean"}
    assert (
        "verdict" in a["sanity"]["E1"]["K4"]
        and "verdict" not in a["sanity"]["E1"]["K3_shrinkage_toward_train_mean"]
    )
    assert (
        a["sanity"]["verdict"] in ("PASS", "STOP")
        and "flag_sd_above_1.5_or_icc_above_0.4" in a["power"]
    )
    # the series files of valb hold no value after val-B
    cfg = _cfg(tmp_path / "garbage", False)
    for f in Path(cfg["series_dir"]).glob("*.npy"):
        x = np.load(f)
        assert np.isnan(x[R.make_parts(len(x))["test"][0] :]).all()
    # a file under the sealed test directory stops the step before anything runs
    (tmp_path / "garbage" / "c1" / "test").mkdir(parents=True)
    (tmp_path / "garbage" / "c1" / "test" / "x.npz").write_bytes(b"x")
    with pytest.raises(R.SealError):
        C1.run_valb(cfg)
    # and the registered gate refuses another stage name
    with pytest.raises(R.SealError):
        R.require_stage("valb")


def test_valb_stops_without_stage_d_choices(tmp_path):
    cfg = _cfg(tmp_path / "x", True)
    cfg["spec_override"] = {k: v for k, v in STUB.items() if k != "dec"}
    with pytest.raises(SystemExit, match="sel_rev1_dec.json"):
        C1.run_valb(cfg)


def test_test_step_preconditions_and_analysis(tmp_path):
    """Plumbing of step test and analyze_c1 with stand-in models: the step refuses after a STOP or an open power flag,
    runs when both are clear, and the analysis writes every registered key."""
    cfg = _cfg(tmp_path / "r", False)
    assert C1.run_valb(cfg) == 0
    d = SC.stage_dir(cfg["stage_valb"])
    san = json.loads((d / "sanity.json").read_text())
    st = json.loads((d / "valb_status.json").read_text())
    for verdict, flag, msg in (("STOP", False, "K4"), ("PASS", True, "5.8")):
        SC.write_json(d / "sanity.json", {**san, "verdict": verdict})
        SC.write_json(d / "valb_status.json", {**st, "power_flag": flag})
        with pytest.raises(SystemExit, match=msg):
            C1.run_test(cfg)
    assert not (Path(cfg["stage_test"]) / "test").exists()
    with pytest.raises(SystemExit, match="has not finished"):
        A1.require_test_done(SC.stage_dir(cfg["stage_test"]))
    SC.write_json(d / "valb_status.json", {**st, "power_flag": False})
    assert C1.run_test(cfg) == 0
    td = SC.stage_dir(cfg["stage_test"])
    ts = json.loads((td / "test_status.json").read_text())
    assert (
        ts["complete"]
        and ts["n_series"] == 6
        and ts["dec_valb_refit_max_abs_diff"] == 0.0
    )
    rows = pd.read_csv(td / "metrics_seed.csv")
    assert (
        set(rows["arm"]) >= set(C1.ARMS) - {"cha_l", "cha_lr"}
        and rows["rmse"].notna().all()
    )
    S = A1.analyze(
        test_dir=td,
        out_dir=tmp_path / "r" / "c1",
        stages=(cfg["stage_valb"], cfg["stage_test"]),
        hs=cfg["hs"],
    )
    for k in (
        "P1.mean",
        "P1.lo",
        "P1.hi",
        "P1.decision",
        "P1.delta_min",
        "P2.decision",
        "attr.P1.verdict",
        "check56test.E1.K4.verdict",
        "sens.P1.cluster_bootstrap.lo",
        "sens.P2.h6_alone.decision",
        "sec.E2:chas_vs_ref_ensemble.p_holm",
        "w.E1.median",
    ):
        assert k in S, k
    assert (tmp_path / "r" / "c1" / "summary_c1.json").exists()
    for f in (
        "primary.csv",
        "secondary_holm.csv",
        "series_gains.csv",
        "sensitivities.csv",
        "check56_test.csv",
        "weights_c1.csv",
        "quantiles.csv",
        "cost.csv",
    ):
        assert (tmp_path / "r" / "c1" / "tables" / f).exists(), f


# ------------------------------------------------------------------------------------------- 5. Holm, attribution


def test_holm_family_and_attribution():
    res = [
        {"name": "E1:chas_vs_K1", "mean": 0.8, "lo": 0.3, "hi": 1.3, "p": 0.001},
        {"name": "E1:chas_vs_K2", "mean": 0.5, "lo": 0.1, "hi": 0.9, "p": 0.02},
        {"name": "E1:chas_vs_average", "mean": 0.4, "lo": 0.05, "hi": 0.7, "p": 0.03},
        {"name": "E1:chas_vs_hedge", "mean": -0.4, "lo": -0.7, "hi": -0.1, "p": 0.004},
    ]
    f = CS.holm_family(res)
    # Holm by hand: sorted p 0.001, 0.004, 0.02, 0.03 -> 0.004, 0.012, 0.04, 0.04 (monotone)
    assert f["p_holm"].tolist() == pytest.approx([0.004, 0.04, 0.04, 0.012])
    assert f["significant_favour"].tolist() == [
        True,
        True,
        True,
        False,
    ]  # hedge: significant but against CHA-S
    k1, k2 = (f.iloc[i].to_dict() for i in (0, 1))
    a = CS.attribution("RELEVANT BENEFIT", k1, k2)
    assert (
        a["applies"]
        and a["attributed_to_decomposition"]
        and "decomposition" in a["verdict"]
    )
    a = CS.attribution("SMALL BENEFIT", k1, {**k2, "p_holm": 0.06})
    assert (
        a["applies"]
        and a["attributed_to_decomposition"] is False
        and "any second forecast" in a["verdict"]
    )
    a = CS.attribution("RELEVANT BENEFIT", k1, {**k2, "lo": -0.01})
    assert a["attributed_to_decomposition"] is False
    a = CS.attribution("EQUIVALENT", k1, k2)
    assert not a["applies"] and a["attributed_to_decomposition"] is None
    names = [s["name"] for s in CS.secondary_specs()]
    assert (
        len(names) == 15
        and "E2:chas_vs_ref_ensemble" in names
        and "E1:rolling_vs_chas" in names
    )


# ------------------------------------------------------------------------------------------ 6. analyze_c1 refuses


def test_analyze_c1_refuses_without_test(tmp_path):
    with pytest.raises(SystemExit, match="has not finished"):
        A1.require_test_done(tmp_path)
    (tmp_path / "test_status.json").write_text(json.dumps({"complete": False}))
    with pytest.raises(SystemExit, match="did not complete"):
        A1.analyze(test_dir=tmp_path, out_dir=tmp_path / "out")
    assert not (tmp_path / "out").exists()


# --------------------------------------------------------------------------------------------- 7. C2 modules, power


def _hourly(n=1200, seed=5):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    x = (
        3
        + np.sin(2 * np.pi * t / 24)
        + 0.3 * np.sin(2 * np.pi * t / 168)
        + rng.normal(0, 0.2, n)
    )
    parts = R.make_parts(n)
    x[parts["valb"][0] :] = np.nan
    return x, parts


@pytest.mark.parametrize("variant", ["V2", "V1"])
def test_dec_period_equals_dec_expert_at_24(tmp_path, monkeypatch, variant):
    import dec_expert as D
    import dec_period as DP

    monkeypatch.setattr(D, "CACHE_DIR", tmp_path / "a")
    monkeypatch.setattr(DP, "CACHE_DIR", tmp_path / "b")
    x, parts = _hourly()
    t = R.window_ends(parts, "vala", 3, 168, 1, series=x)
    spec = {"variant": variant, "device": "cpu"}
    pa = D.predict(D.fit(spec, x, parts, 3, 42), spec, x, t, 3)["p"]
    hb = DP.fit({**spec, "period": 24, "lookback": 168}, x, parts, 3, 42)
    pb = DP.predict(hb, spec, x, t, 3)["p"]
    assert hb["period"] == 24 and hb["L"] == 168
    np.testing.assert_array_equal(pa, pb)
    if (
        variant == "V2"
    ):  # period 288 and lookback 1,024 (D3): window STL and seasonal repeat at the daily period
        y = (
            3
            + np.sin(2 * np.pi * np.arange(3000) / 288)
            + np.random.default_rng(0).normal(0, 0.1, 3000)
        )
        key = D.series_key(y, R.make_parts(3000))
        o = np.array([1500, 1777])
        tr, se, re = DP.per_origin(y, o, 1024, key, 288)
        assert tr.shape == (2, 24) and se.shape == (2, 24) and re.shape == (2, 1024)
        _, s_ref, _ = D._stl_decompose(
            R.context(y, 1500, 1024).astype(np.float32), period=288
        )
        np.testing.assert_array_equal(se[0], D._seasonal_forecast(s_ref, 24, 288))
        assert not np.allclose(se, DP.per_origin(y, o, 1024, key, 24)[1])
        assert np.array_equal(
            DP.per_origin(y, o, 1024, key, 288)[0], tr
        )  # from the cache


def test_c2_models_equal_stat_base_at_24(tmp_path):
    import c2_models as CM
    import stat_base as SB

    x, parts = _hourly(seed=9)
    t = R.window_ends(parts, "vala", 6, 512, 1, series=x)
    for m in ("seasonal_naive", "theta"):
        a = SB.predict(None, {"model": m, "length": 512}, x, t, 6)["p"]
        b = CM.predict(None, {"model": m, "length": 512, "period": 24}, x, t, 6)["p"]
        np.testing.assert_array_equal(a, b)
    sn24 = SB.predict(None, {"model": "seasonal_naive", "length": 512}, x, t, 6)["p"]
    sn48 = CM.predict(
        None, {"model": "seasonal_naive", "length": 512, "period": 48}, x, t, 6
    )["p"]
    assert not np.allclose(sn24, sn48)
    # through the job function of stage C2: module c2_models in place of stat_base, sidecar records its hash
    sf = tmp_path / "x.npy"
    np.save(sf, x)
    ja = SC.make_job(
        tmp_path / "st",
        "syn",
        "sna",
        {"model": "seasonal_naive", "length": 168},
        6,
        42,
        ["vala"],
        "vala",
        str(sf),
    )
    jb = SC.make_job(
        tmp_path / "st",
        "syn",
        "snb",
        {"model": "seasonal_naive", "length": 168, "period": 24},
        6,
        42,
        ["vala"],
        "vala",
        str(sf),
    )
    jb["module"] = "c2_models"
    assert (
        CM.run_job(ja) == "done"
        and CM.run_job(jb) == "done"
        and CM.run_job(jb) == "skipped"
    )
    np.testing.assert_array_equal(
        SC.load_fc(ja["outs"][0])["p"], SC.load_fc(jb["outs"][0])["p"]
    )
    side = json.loads(Path(jb["outs"][0]).with_suffix(".json").read_text())
    assert (
        "c2_models.py" in side["code_sha256"]
        and SC._module("stat").__name__ == "stat_base"
    )


def test_power_simulation_and_flag():
    rng = np.random.default_rng(0)
    cl = np.repeat(np.arange(10), [15, 15, 15, 5, 5, 5, 5, 5, 1, 1])
    g = rng.normal(0.3, 0.8, len(cl))
    p = CS.power_sim(g, cl, n_sim=2000)
    s = p["sim"]
    assert s["mu_2"]["p_benefit"] >= s["mu_1"]["p_benefit"] > s["mu_0.5"]["p_benefit"]
    assert s["mu_2"]["p_benefit"] > 0.9 and s["mu_0"]["outcomes"]["EQUIVALENT"] > 0.5
    assert all(abs(sum(v["outcomes"].values()) - 1) < 1e-9 for v in s.values())
    assert not p["flag_sd_above_1.5_or_icc_above_0.4"]
    assert CS.power_sim(g * 3, cl, n_sim=200)["flag_sd_above_1.5_or_icc_above_0.4"]
    b = rng.normal(0, 2, 10)
    assert CS.power_sim(b[cl] + rng.normal(0, 0.3, len(cl)), cl, n_sim=200)["icc"] > 0.4


def test_c2_job_lists():
    """Stage C2 jobs: D3 on the five-minute traces (period 288, lookback and need 1,024, dec_period and c2_models),
    protocol v3 on the hourly ones (need 512, stage_common modules), the val-A choice of ARIMA and Theta (C13).
    """
    import stage_c2 as C2

    sel = {
        "dec": {"chosen": "V3"},
        "fm": {"chronos_bolt": {"chosen": "chronos_bolt_small"}},
    }
    stat_sel = {
        m: {
            tr: {str(h): {"chosen": {"model": m, "length": 512}} for h in C2.HS}
            for tr in C2.TRACES
        }
        for m in C2.STAT_CHOICE
    }
    g = C2.main_jobs(sel, stat_sel)
    assert not g["skipped"] and len(g["warm"]) == 9 and len(g["fm"]) == 9 * 5 * 5 * 2
    for j in g["main"] + g["fm"]:
        five = j["trace"].endswith("_5min")
        assert j["need"] == (1024 if five else 512) and j["stride"] == (
            12 if five else 1
        )  # D11
        if j["model"] == "dec":
            assert (j.get("module") == "dec_period") == five
            assert (
                j["spec"].get("lookback", 512) == (1024 if five else 512)
                and j["spec"]["variant"] == "V3"
            )
        if j["model"] in ("seasonal_naive", "theta") and five:
            assert (
                j["module"] == "c2_models"
                and j["spec"]["period"] == 288
                and j["spec"]["length"] == 1024
            )
        if j["model"] == "arima":
            assert j["python"] == "audit" and j["spec"]["length"] == 512
    assert sum(j["model"] == "dec" for j in g["main"]) == 9 * 5 * 3
    va = C2.vala_jobs()
    assert {j["model"].split("-")[0] for j in va} == {"arima", "theta"}
    assert not any(
        j["model"].startswith("theta") and j["trace"].endswith("_5min") for j in va
    )
    assert all(j["mask_after"] == "vala" and j["parts"] == ["vala"] for j in va)
    assert all(j["stride"] == (12 if j["trace"].endswith("_5min") else 1) for j in va)
    assert all(
        j.get("stride", 1) == (12 if j["trace"].endswith("_5min") else 1)
        for j in g["warm"]
        if j["kind"] == "warm_period"
    )
    # D1 blocks in windows at the stride of the trace (D11): 24 steps = 2 windows at stride 12, 288 steps = 24
    assert C2.blocks_c2("azure_conv_5min", 6) == {
        "b24": 2,
        "bh": 1,
        "b2h": 1,
        "b288": 24,
    }
    assert C2.blocks_c2("alibaba_pai_1h", 6) == {"b24": 24, "bh": 6, "b2h": 12}
    g1 = C2.main_jobs(sel, stat_sel, strides={24: 1, 288: 1})  # override
    assert all(j["stride"] == 1 for j in g1["main"] + g1["fm"])
    # D11: the learned-weight arms are switched off in the C2 arm job
    import inspect

    assert 'SC._GATE_STATE["mod"] = None' in inspect.getsource(C2.arm_job)


# ---------------------------------------------------------------------------------------------------- 8. K4 (D10)


def _controls(leak, n_series=40, seed=2):
    """Over-dispersed synthetic expert (forecast = target + independent noise, so shrinking it toward the train mean
    helps). K3 = noise around the train mean (rev1_lib.noise_forecast), K4 = expert + noise with the train SD (D10), both
    mixed with the expert by the closed-form rule; weight fitted on the first half and scored on the second, or, as a
    simulated leak, fitted on the very rows it is scored on."""
    rng = np.random.default_rng(seed)
    g3, g4, w3, w4 = [], [], [], []
    for s in range(n_series):
        sid, N, h = 500 + s, 400, 6
        t = np.arange(N)
        y = rng.normal(0, 1, (N, h))
        fm = y + rng.normal(0, 0.5, (N, h))
        fit = slice(200, 400) if leak else slice(0, 200)
        ev = slice(200, 400)
        n3 = R.noise_forecast(sid, t, h, 0.0, 1.0, N)
        k3, a3 = CS.mix_control(y[fit], n3[fit], fm[fit], n3[ev], fm[ev])
        k4, a4 = CS.k4_arm(y[fit], fm[fit], t[fit], fm[ev], t[ev], h, sid, 1.0, N)
        re = R.scaled_rmse(y[ev], fm[ev])
        base = {"series": f"s{s}", "institution": s % 8}
        g3.append({**base, "G": 100 * (re - R.scaled_rmse(y[ev], k3)) / re})
        g4.append({**base, "G": 100 * (re - R.scaled_rmse(y[ev], k4)) / re})
        w3.append(a3)
        w4.append(a4)
    return pd.DataFrame(g3), np.array(w3), pd.DataFrame(g4), np.array(w4)


def test_k4_pass_where_k3_gains_from_shrinkage():
    g3, w3, g4, w4 = _controls(leak=False)
    k3 = CS.control_check(g3, w3)
    assert (
        k3["lo"] > 0 and k3["median_weight"] > 0.05
    )  # K3 gains: shrinkage of an over-dispersed expert
    k4 = CS.control_check(g4, w4)
    assert k4["verdict"] == "PASS" and k4["lo"] <= 0 and k4["median_weight"] <= 0.05


def test_k4_stop_on_simulated_leak():
    _, _, g4, w4 = _controls(leak=True)
    k4 = CS.control_check(g4, w4)
    assert k4["verdict"] == "STOP" and k4["lo"] > 0 and (g4["G"] >= -1e-9).all()


def test_k4_noise_deterministic_per_series():
    t = np.array([3, 10, 50])
    a = CS.k4_noise(7, t, 24, 1.5, 100)
    assert np.array_equal(a, CS.k4_noise(7, t, 24, 1.5, 100))
    assert np.array_equal(
        CS.k4_noise(7, t, 6, 1.5, 100), a[:, :6]
    )  # sliced for shorter horizons
    assert np.array_equal(
        CS.k4_noise(7, t[1:], 24, 1.5, 100), a[1:]
    )  # independent of the other windows
    assert not np.allclose(CS.k4_noise(8, t, 24, 1.5, 100), a)  # differs between series
    assert not np.allclose(
        R.noise_forecast(7, t, 24, 0.0, 1.5, 100), a
    )  # and from K3's draw
    z = np.random.default_rng(R.SEED + 1_000_000 + 7).standard_normal((100, 24))
    np.testing.assert_array_equal(a, 1.5 * z[t])
