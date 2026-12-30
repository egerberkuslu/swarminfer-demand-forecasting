"""Tests of analyze_signal.py (DEVIATIONS_REV1.md D12) and export_numbers.py on synthetic forecast files.

1. degradation sweep: the weight rises with gamma when the decomposition forecast is informative and stays near zero
   when it is noise (on another scale, so that it offers no shrinkage either); draws are deterministic per cell
2. natural windows: the score of a window uses no error of that window or of later ones (change them, same score)
3. AUC near 0.5 for an uninformative score, covered by the circular-shift null; an informative score is detected
4. export_numbers runs on an empty and on a partial out/ and lists the missing keys; analyze_signal --part c1 refuses
   before the C1 test step
Run: env -u PYTHONPATH PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 ../../../../.tsfm-venv/bin/python -m pytest tests/test_signal.py -p no:cacheprovider
"""

from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import analyze_signal as AS  # noqa: E402
import export_numbers as EX  # noqa: E402
import rev1_lib as R  # noqa: E402
import stage_common as SC  # noqa: E402


@pytest.fixture(autouse=True)
def _log(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "LOG", tmp_path / "PROGRESS_TEST.md")


def _write_cell(stage, trace, h, seeds, dec_kind, n_v=160, n_t=160, seed=0):
    """Forecast files of one cell: E1 = y + error (SD 0.3, over-dispersed); dec = y + small noise (informative), noise of
    SD 10 (noise) or noise with the mean and SD of the target (centred, uninformative); seasonal-naive (K1 reference) =
    noise with the mean and SD of the target (uninformative)."""
    rng = np.random.default_rng(seed)
    t_v = 1000 + np.arange(n_v)
    t_t = t_v[-1] + h + np.arange(n_t)
    for part, t in (("valb", t_v), ("test", t_t)):
        y = rng.normal(0, 1, (len(t), h))
        y[rng.random(y.shape) < 0.02] = np.nan
        f = np.where(np.isfinite(y), y, 0) + rng.normal(0, 0.3, y.shape)
        tl = (t + h).astype(np.int64)
        SC._atomic_npz(
            SC.fc_path(stage, part, trace, AS.E1, h, SC.DET_SEED),
            {"y": y, "p": f, "t_last": tl},
        )
        SC._atomic_npz(
            SC.fc_path(stage, part, trace, "seasonal_naive", h, SC.DET_SEED),
            {"y": y, "p": rng.normal(0, 1, y.shape), "t_last": tl},
        )
        for s in seeds:
            d = {
                "informative": lambda: np.where(np.isfinite(y), y, 0)
                + rng.normal(0, 0.4, y.shape),
                "noise": lambda: rng.normal(0, 10, y.shape),
                "centred": lambda: rng.normal(0, 1, y.shape),
            }[dec_kind]()
            SC._atomic_npz(
                SC.fc_path(stage, part, trace, "dec", h, s),
                {"y": y, "p": d, "t_last": tl},
            )


# ------------------------------------------------------------------------------------------------- 1. sweep

INFO = lambda tr: {
    "sid": 3,
    "mean": 0.0,
    "sd": 1.0,
    "n": 3000,
}  # noqa: E731  K3 of the synthetic cells


def test_reference_curves_match_an_uninformative_second_forecast(tmp_path):
    """D12 references: with an over-dispersed expert, K3 and K1 earn the shrinkage gain that any uninformative second
    forecast earns (difference near 0, both gains positive at large gamma); an informative one gains more.
    """
    st = tmp_path / "dev"
    _write_cell(st, "cen", 6, (42, 123), "centred", n_v=600, n_t=600, seed=11)
    _write_cell(st, "inf", 6, (42, 123), "informative", seed=12)
    sw, miss = AS.sweep(st, ["cen", "inf"], [6], [42, 123], info=INFO)
    assert not miss
    for c in (
        "ref_k3_weight_mean",
        "ref_k3_gain_mean",
        "ref_k1_weight_mean",
        "ref_k1_gain_mean",
        "diff_k3",
        "diff_k1",
    ):
        assert c in sw.columns and sw[c].notna().all(), c
    cen = sw[sw["trace"] == "cen"]
    big = cen[cen["gamma"] >= 1]
    assert (
        (big["gain_mean"] > 1).all()
        and (big["ref_k3_gain_mean"] > 1).all()
        and (big["ref_k1_gain_mean"] > 1).all()
    )
    assert cen["diff_k3"].abs().max() < 1.5 and cen["diff_k1"].abs().max() < 1.5
    assert abs(cen["diff_k3"].mean()) < 0.75 and abs(cen["diff_k1"].mean()) < 0.75
    inf = sw[(sw["trace"] == "inf")]
    assert (inf["diff_k3"] > 5).all() and (inf["diff_k1"] > 5).all()
    np.testing.assert_allclose(
        inf["diff_k3"], inf["gain_mean"] - inf["ref_k3_gain_mean"]
    )
    # the K3 reference is the draw of rev1_lib.noise_forecast for the cell's series id
    c = AS.load_cell(st, "cen", 6, 42)
    refs = AS.reference_forecasts(st, "cen", 6, c, INFO("cen"))
    np.testing.assert_array_equal(
        refs["k3"]["test"], R.noise_forecast(3, c["test"]["t"], 6, 0.0, 1.0, 3000)
    )
    out = AS.run_dev(
        st, traces=["cen", "inf"], hs=[6], seeds=[42], n_null=20, info=INFO
    )
    tsum = (st / "tables" / "signal_degradation_trace.csv").read_text().splitlines()[0]
    assert "diff_k3" in tsum and "ref_k1_gain_mean" in tsum
    assert set(out["degradation"]["by_trace_gamma"]["inf|2.0"]) >= {
        "diff_k3",
        "diff_k1",
        "ref_k3_gain",
        "ref_k1_gain",
    }


def test_sweep_weight_rises_with_gamma_and_draws_are_deterministic(tmp_path):
    st = tmp_path / "dev"
    _write_cell(st, "inf", 6, (42, 123), "informative", seed=1)
    _write_cell(st, "noise", 6, (42, 123), "noise", seed=2)
    sw, miss = AS.sweep(st, ["inf", "noise"], [6], [42, 123], info=INFO)
    assert not miss and len(sw) == 2 * 2 * len(AS.GAMMAS)
    for s in (42, 123):
        w = (
            sw[(sw["trace"] == "inf") & (sw["seed"] == s)]
            .sort_values("gamma")["weight_mean"]
            .to_numpy()
        )
        assert np.all(np.diff(w) > 0) and w[-1] > 0.6
        g = (
            sw[(sw["trace"] == "inf") & (sw["seed"] == s)]
            .sort_values("gamma")["gain_mean"]
            .to_numpy()
        )
        assert g[-1] > g[0]
        wn = sw[(sw["trace"] == "noise") & (sw["seed"] == s)]
        assert (wn["weight_max"] < 0.05).all() and (wn["gain_mean"].abs() < 2).all()
    sw2, _ = AS.sweep(st, ["inf", "noise"], [6], [42, 123], info=INFO)
    assert sw.equals(sw2)
    a, b = AS.sweep_draws(3, 10, 12, 6), AS.sweep_draws(3, 10, 12, 6)
    assert all(np.array_equal(a[g][i], b[g][i]) for g in AS.GAMMAS for i in (0, 1))
    assert not np.allclose(
        AS.sweep_draws(4, 10, 12, 6)[1.0][0], a[1.0][0]
    )  # another cell, another draw
    assert not np.allclose(a[1.0][0], a[1.0][1][:, :10])  # val-B and test independent
    assert sw["cell_index"].tolist()[0] == 0 and set(
        sw[sw["trace"] == "noise"]["cell_index"]
    ) == {1}
    # the whole dev part on these two cells: tables and summary
    out = AS.run_dev(
        st, traces=["inf", "noise"], hs=[6], seeds=[42, 123], n_null=50, info=INFO
    )
    td = st / "tables"
    for f in (
        "signal_degradation.csv",
        "signal_degradation_trace.csv",
        "signal_natural.csv",
        "signal_summary.json",
    ):
        assert (td / f).exists(), f
    assert out["natural"]["n_cells"] == 2 and set(AS.SCORES) <= set(out["natural"])
    assert 0 <= out["natural"]["weight"]["auc"] <= 1


# ------------------------------------------------------------------------------------------ 2. causal scores


def test_natural_score_uses_only_earlier_windows():
    rng = np.random.default_rng(5)
    h, nv, nt = 3, 80, 120
    tv = np.arange(nv) + 600
    tt = tv[-1] + h + np.arange(nt)
    yv, yt = rng.normal(0, 1, (nv, h)), rng.normal(0, 1, (nt, h))
    fv, ft = yv + rng.normal(0, 0.3, yv.shape), yt + rng.normal(0, 0.3, yt.shape)
    dv, dt = yv + rng.normal(0, 0.5, yv.shape), yt + rng.normal(0, 0.5, yt.shape)
    base = AS.rolling_scores(yv, dv, fv, tv, yt, dt, ft, tt)
    for i in (0, 10, 57, nt - 1):
        y2, f2, d2 = yt.copy(), ft.copy(), dt.copy()
        y2[i:] += 5.0
        f2[i:] -= 3.0
        d2[i:] *= -2.0
        sc = AS.rolling_scores(yv, dv, fv, tv, y2, d2, f2, tt)
        for k in AS.SCORES:
            np.testing.assert_array_equal(
                sc[k][: i + 1], base[k][: i + 1], err_msg=f"{k} at {i}"
            )
    # and a change of an earlier, labelled window does change a later score
    y3 = yt.copy()
    y3[:20] += 5.0
    assert not np.allclose(
        AS.rolling_scores(yv, dv, fv, tv, y3, dt, ft, tt)["rmse_exp"][30:],
        base["rmse_exp"][30:],
    )
    np.testing.assert_array_equal(
        base["weight"], R.rolling_weights(yv, dv, fv, yt, dt, ft, tv, tt)
    )


# ---------------------------------------------------------------------------------------------- 3. AUC, null


def _cells(informative, n_cells=10, n=300, seed=7):
    rng = np.random.default_rng(seed)
    out = []
    for c in range(n_cells):
        err = rng.gamma(2.0, 1.0, n)
        bad = err > np.percentile(err, 90)
        s = {k: rng.normal(0, 1, n) for k in AS.SCORES}
        if informative:
            s["weight"] = s["weight"] + 2.0 * bad
        out.append(
            {"scores": s, "bad": bad, "ok": np.ones(n, bool), "group": f"g{c % 5}"}
        )
    return out


def test_auc_uninformative_is_half_and_null_covers_it():
    cells = _cells(False)
    for k in AS.SCORES:
        auc, cp = AS.pooled(cells, k)
        null = AS.shift_null(cells, k, n=300)
        assert abs(auc - 0.5) < 0.05
        assert np.quantile(null, 0.025) <= auc <= np.quantile(null, 0.975)
        lo, hi = AS.group_bootstrap(cp, [c["group"] for c in cells], n=2000)
        assert lo <= auc <= hi
    mde = AS.min_detectable(AS.shift_null(cells, "weight", n=300))
    assert 0.5 < mde < 0.6
    good = _cells(True)
    auc, _ = AS.pooled(good, "weight")
    assert auc > 0.85 and auc > np.quantile(AS.shift_null(good, "weight", n=200), 0.975)
    assert AS.auc_counts([1, 2, 3, 4], [False, False, True, True]) == (4.0, 4.0)
    assert AS.auc_counts([1, 1, 1, 1], [False, False, True, True]) == (
        2.0,
        4.0,
    )  # ties count one half


# ------------------------------------------------------------------------------------- 4. export, refusal


KEY = re.compile(r"[A-Za-z0-9_-]+(\.[A-Za-z0-9_-]+)*")


def test_export_numbers_empty_and_partial(tmp_path):
    r = EX.export(HERE, tmp_path / "empty")
    assert (tmp_path / "empty" / "rev1_numbers.json").exists()
    miss = json.loads((tmp_path / "empty" / "rev1_numbers_missing.json").read_text())
    assert (
        "c1.P1.mean" in miss["missing"]
        and "dev.rmse.cesnet.h1.naive" in miss["missing"]
    )
    assert (
        "c2.gain.azure_conv_5min.h6.G" in miss["missing"]
        and "signal.c1.E2.weight.auc" in miss["missing"]
    )
    assert "dev.rmse.geant.h1.ttm_zs" not in miss["missing"]  # D9: not run there
    assert (
        r["values"]["rev1.n_models"]["value"] == 30
        and r["values"]["c2.stride_5min"]["value"] == 12
    )
    assert all(KEY.fullmatch(k) for k in r["values"]) and all(
        KEY.fullmatch(k) for k in miss["missing"]
    )
    # partial: the smoke tables as stage-D tables (one cell), a C1 summary and a C2 gain table
    out = tmp_path / "partial"
    smoke = HERE / "out" / "smoke" / "tables"
    (out / "dev").mkdir(parents=True)
    if smoke.exists():
        shutil.copytree(smoke, out / "dev" / "tables")
    (out / "c1").mkdir()
    (out / "c1" / "summary_c1.json").write_text(
        json.dumps(
            {
                "P1.mean": 0.42,
                "P1.decision": "EQUIVALENT",
                "sec.E1:chas_vs_K1.p_holm": 0.03,
                "test_fallbacks_3.9c": 0,
                "e2_counts": {"tirex_zs": 40},
            }
        )
    )
    (out / "c2" / "tables").mkdir(parents=True)
    (out / "c2" / "tables" / "gain_chas.csv").write_text(
        "trace,h,G,lo_b24,hi_b24\nalibaba_pai_1h,6,0.5,-0.1,1.1\n"
    )
    r2 = EX.export(HERE, out)
    v = r2["values"]
    assert v["c1.P1.mean"] == {
        "value": 0.42,
        "source": str(out / "c1" / "summary_c1.json"),
    }
    assert (
        v["c1.P1.decision"]["value"] == "EQUIVALENT"
        and "c1.sec.E1_chas_vs_K1.p_holm" in v
    )
    assert (
        v["c1.test_fallbacks_3p9c"]["value"] == 0
        and v["c1.e2_counts.tirex_zs"]["value"] == 40
    )
    assert v["c2.gain.alibaba_pai_1h.h6.G"]["value"] == 0.5
    m2 = json.loads((out / "rev1_numbers_missing.json").read_text())["missing"]
    assert (
        "c1.P1.mean" not in m2
        and "c1.P2.mean" in m2
        and "c2.gain.alibaba_pai_1h.h6.G" not in m2
    )
    if smoke.exists():
        assert any(k.startswith("dev.rmse.") for k in v) and not r2["errors"], r2[
            "errors"
        ]
    assert all(KEY.fullmatch(k) for k in v)


def test_signal_c1_refuses_before_test(tmp_path):
    with pytest.raises(SystemExit, match="has not finished"):
        AS.run_c1(test_dir=tmp_path, out_dir=tmp_path / "o")
