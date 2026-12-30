"""Core tests of REV1 (rev1/BUILD_SPEC.md "Tests that must pass", plus CR2, decide, context and the gates).

Run: Z/.tsfm-venv/bin/python -m pytest R/tests/test_core.py -q
No test computes anything from a test part of a real series.
"""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats as sps

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R))
import rev1_lib as L  # noqa: E402
import parallel as P  # noqa: E402


def _series(n=3000, seed=0, gaps=()):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    x = 100 + 20 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 3, n)
    for a, b in gaps:
        x[a:b] = np.nan
    return x


# ---------------------------------------------------------------------------------------------------------------------------- parts


@pytest.mark.parametrize("n", [100, 1505, 2849, 6718, 31680])
def test_parts_disjoint_and_cover(n):
    p = L.make_parts(n)
    assert list(p) == list(L.PARTS)
    owner = np.zeros(n, int)
    for lo, hi in p.values():
        owner[lo:hi] += 1
    assert (owner == 1).all()
    assert p["train"][0] == 0 and p["test"][1] == n
    assert p["train"][1] == p["vala"][0] and p["vala"][1] == p["valb"][0]


@pytest.mark.parametrize("h", [1, 6, 24])
@pytest.mark.parametrize("stride", [1, 3])
def test_window_targets_inside_part(h, stride):
    x = _series(gaps=[(2000, 2010), (2500, 2540)])
    p = L.make_parts(len(x))
    for part in L.PARTS:
        lo, hi = p[part]
        t = L.window_ends(p, part, h, 168, stride, series=x)
        assert len(t)
        tg = t[:, None] + 1 + np.arange(h)
        assert tg.min() >= lo and tg.max() < hi
        assert np.all(np.diff(t) % stride == 0)


def test_window_needs_real_past_points():
    x = _series(n=3000, gaps=[(1900, 1930)])  # long gap (30 > 24) inside val-A
    p = L.make_parts(len(x))
    hl = L.history_length(x)
    for need in (168, 512):
        t = L.window_ends(p, "vala", 6, need, series=x)
        for u in t:
            assert len(L.context(x, int(u), need)) == need
        lo, hi = p["vala"]
        cand = np.arange(lo - 1, hi - 6)
        dropped = np.setdiff1d(cand, t)
        assert np.all(hl[dropped] < need)
        assert not np.isin(
            np.arange(1930, 1930 + need - 1), t
        ).any()  # too close after the gap
    # a short gap (<= 24) does not cut the history
    y = _series(n=3000, gaps=[(1900, 1924)])
    assert L.history_length(y)[1950] == 1951


# ----------------------------------------------------------------------------------------------------------------------- preprocess


def test_preprocess_uses_train_only():
    x = _series(gaps=[(100, 103)])
    x[50] = 1e9  # outlier in train
    p = L.make_parts(len(x))
    s0, i0 = L.preprocess(x, p)
    rng = np.random.default_rng(1)
    for part in ("vala", "valb", "test"):
        y = x.copy()
        lo, hi = p[part]
        y[lo:hi] = rng.normal(0, 1e6, hi - lo)
        y[lo + 5] = 1e12
        s1, i1 = L.preprocess(y, p)
        for k in ("threshold", "mean", "sd", "train_median"):
            assert i1[k] == i0[k]
        tr = slice(*p["train"])
        assert np.array_equal(s1[tr], s0[tr], equal_nan=True)
    assert np.isnan(s0[50]) and i0["n_flagged"]["train"] == 1
    assert np.isnan(s0[100:103]).all() and i0["n_missing_raw"]["train"] == 3
    tr = s0[slice(*p["train"])]
    assert abs(np.nanmean(tr)) < 1e-9 and abs(np.nanstd(tr) - 1) < 1e-9
    assert np.allclose(
        L.unscale(s0, i0), np.where(np.isnan(s0), np.nan, x), equal_nan=True
    )


def test_preprocess_does_not_fill():
    x = _series(gaps=[(10, 12), (1500, 1600)])
    s, _ = L.preprocess(x, L.make_parts(len(x)))
    assert np.isnan(s[10:12]).all() and np.isnan(s[1500:1600]).all()


# -------------------------------------------------------------------------------------------------------------------------- context


def test_context_never_after_t_never_across_long_gap():
    rng = np.random.default_rng(3)
    x = rng.normal(size=2000)
    for a, b in [
        (100, 130),
        (400, 410),
        (700, 725),
        (900, 924),
        (1500, 1501),
        (1800, 1900),
    ]:
        x[a:b] = np.nan
    lengths = L.history_length(x)
    for t in rng.integers(0, 2000, 300):
        t = int(t)
        c = L.context(x, t, 10**9)
        y = x.copy()
        y[t + 1 :] = (
            rng.normal(size=len(x) - t - 1) * 1e6
        )  # future values must not matter
        assert np.array_equal(L.context(y, t, 10**9), c)
        assert len(c) == lengths[t]
        if len(c) == 0:
            continue
        start = t + 1 - len(c)
        seg = x[start : t + 1]
        isn = np.isnan(seg)
        runs = np.diff(np.r_[0, isn.astype(int), 0])
        lens = np.flatnonzero(runs == -1) - np.flatnonzero(runs == 1)
        assert (lens <= L.MAX_FILL).all()  # no long gap inside the history
        assert np.isfinite(seg[0])
        assert np.array_equal(c[~isn], seg[~isn])  # observed values unchanged
        for k in np.flatnonzero(isn):  # carried forward from the last observation
            assert c[k] == seg[: k + 1][~isn[: k + 1]][-1]
        assert len(L.context(x, t, 37)) == min(37, len(c))
    # a gap still open at t counts with its length so far
    z = np.r_[np.arange(100.0), np.full(30, np.nan), np.arange(50.0)]
    assert len(L.context(z, 99 + 24, 512)) == 124
    assert len(L.context(z, 99 + 25, 512)) == 0
    assert np.array_equal(L.context(z, 140, 512), np.arange(11.0))


def test_targets_mask():
    x = _series(n=500, gaps=[(301, 303)])
    y = L.targets(x, np.array([299, 300]), 4)
    assert y.shape == (2, 4)
    assert np.array_equal(
        L.target_mask(y),
        np.array([[True, False, False, True], [False, False, True, True]]),
    )


# -------------------------------------------------------------------------------------------------------------------------- scoring


def test_scores_mask_missing_targets():
    y = np.array([[1.0, np.nan], [3.0, 4.0]])
    p = np.array([[2.0, 99.0], [3.0, 6.0]])
    assert L.scaled_rmse(y, p) == pytest.approx(np.sqrt((1 + 0 + 4) / 3))
    train = np.r_[np.arange(48.0)]  # seasonal-naive error with period 24 is 24
    assert L.mase(y, p, train, 24) == pytest.approx((1 + 0 + 2) / 3 / 24)
    assert L.smape(np.array([[2.0, 0.0]]), np.array([[1.0, 0.0]])) == pytest.approx(
        100 * 1 / 1.5
    )
    with pytest.raises(AssertionError):
        L.scaled_rmse(y, np.array([[np.nan, 1.0], [1.0, 1.0]]))


def test_peak_errors():
    y = np.array([[1.0, 5.0, np.nan], [6.0, 0.0, 7.0]])
    p = np.array([[1.0, 4.0, 0.0], [8.0, 0.0, 7.0]])
    r = L.peak_error(y, p, 4.5)
    assert r["n"] == 3 and r["rmse"] == pytest.approx(np.sqrt((1 + 4 + 0) / 3))
    assert r["share_under"] == pytest.approx(1 / 3)
    import pandas as pd

    idx = pd.date_range("2024-01-01", periods=48, freq="1h")
    x = np.zeros(48)
    x[10], x[30] = 5.0, 7.0
    t = np.array([8, 28])
    yy = L.targets(x, t, 3)
    pp = yy.copy()
    pp[0, 1] += 2.0  # the cell at position 10, a daily peak
    pp[1, 0] += 9.0  # position 29, not a peak
    r = L.daily_peak_error(yy, pp, t, x, idx)
    assert r["n"] == 2 and r["rmse"] == pytest.approx(np.sqrt(4 / 2))


def test_pinball_and_coverage():
    rng = np.random.default_rng(5)
    y = rng.normal(size=(4000, 2))
    q = np.broadcast_to(sps.norm.ppf(L.QUANTILES)[None, :, None], (4000, 9, 2))
    cov = L.coverage(y, q)
    assert np.allclose(cov, L.QUANTILES, atol=0.03)
    pb = L.pinball(y, q)
    tau, qq = L.QUANTILES, sps.norm.ppf(L.QUANTILES)
    exact = sps.norm.pdf(
        qq
    )  # expected pinball loss at the true quantile of N(0,1) is pdf(q)
    assert np.allclose(pb, exact, atol=0.03)
    y[0, 0] = np.nan
    assert np.isfinite(L.pinball(y, q)).all()
    assert tau[-1] == 0.9


# --------------------------------------------------------------------------------------------------------------------------- weights


def _three(rng, n=200, h=6):
    y = rng.normal(size=(n, h))
    dec = y + rng.normal(0, 1.0, (n, h)) + 0.3
    fm = y + rng.normal(0, 0.8, (n, h))
    return y, dec, fm


@pytest.mark.parametrize("seed", range(5))
def test_closed_form_equals_fine_grid(seed):
    rng = np.random.default_rng(seed)
    y, dec, fm = _three(rng)
    y[0, :2] = np.nan
    m = np.isfinite(y)

    def mse(a):
        a = np.asarray(a)[:, None]
        return np.mean(
            ((a * dec[m][None, :] + (1 - a) * fm[m][None, :]) - y[m][None, :]) ** 2,
            axis=1,
        )

    coarse = np.linspace(0, 1, 1001)
    a0 = coarse[np.argmin(mse(coarse))]
    fine = np.clip(np.arange(a0 - 2e-3, a0 + 2e-3, 1e-7), 0, 1)
    a_grid = fine[np.argmin(mse(fine))]
    cf = L.closed_form_weight(y, dec, fm)
    assert abs(cf["alpha"] - a_grid) < 1e-6
    for a, k in ((0.0, "m0"), (0.5, "mh"), (1.0, "m1")):
        assert cf[k] == pytest.approx(mse([a])[0])
    g = L.grid_weight(y, dec, fm)
    assert len(g["grid"]) == 21 and abs(g["alpha"] - cf["alpha"]) <= 0.025 + 1e-12


def test_closed_form_identical_forecasts_and_clipping():
    rng = np.random.default_rng(0)
    y, dec, fm = _three(rng)
    cf = L.closed_form_weight(y, fm.copy(), fm)
    assert cf["alpha"] == 0.0 and np.isnan(cf["alpha_star"]) and cf["d"] == 0.0
    assert L.grid_weight(y, fm.copy(), fm)["alpha"] == 0.0
    assert (
        L.closed_form_weight(y, y + 1e-3, y + 5)["alpha"] == 1.0
    )  # alpha_star > 1 clipped
    assert L.closed_form_weight(y, y + 5, y)["alpha"] == 0.0


# ------------------------------------------------------------------------------------------------------------------------------ arms


def _fit_eval(seed=0, n_fit=300, n_eval=400, h=6):
    rng = np.random.default_rng(seed)
    yf, df, ff = _three(rng, n_fit, h)
    ye, de, fe = _three(rng, n_eval, h)
    t_fit = np.arange(1000, 1000 + n_fit)
    t_eval = np.arange(1000 + n_fit + h - 1, 1000 + n_fit + h - 1 + n_eval)
    return (yf, df, ff, ye, de, fe), t_fit, t_eval


def test_arms_fixed_weights_ignore_eval_rows():
    (yf, df, ff, ye, de, fe), tf, te = _fit_eval()
    a = L.arms(yf, df, ff, ye, de, fe, t_fit=tf, t_eval=te)
    rng = np.random.default_rng(9)
    b = L.arms(
        yf,
        df,
        ff,
        *(rng.normal(0, 50, ye.shape) for _ in range(3)),
        t_fit=tf,
        t_eval=te,
    )
    for k in ("w_chas", "w_selection", "w_lsq"):
        assert np.array_equal(a[k], b[k])
    keys = {"expert", "dec", "chas", "average", "selection", "lsq", "rolling", "hedge"}
    assert keys <= set(a)
    for k in keys:
        assert a[k].shape == ye.shape and np.isfinite(a[k]).all()
    assert np.allclose(a["chas"], a["w_chas"] * de + (1 - a["w_chas"]) * fe)
    assert np.allclose(a["average"], (de + fe) / 2)
    assert a["w_chas"] == L.closed_form_weight(yf, df, ff)["alpha"]


def test_arms_online_weights_are_causal():
    (yf, df, ff, ye, de, fe), tf, te = _fit_eval()
    h = ye.shape[1]
    a = L.arms(yf, df, ff, ye, de, fe, t_fit=tf, t_eval=te)
    rng = np.random.default_rng(11)
    for i in (0, 5, 100, 399):
        cut = np.flatnonzero(
            te + h > te[i]
        )  # rows not yet labelled at the origin of window i
        y2, d2, f2 = ye.copy(), de.copy(), fe.copy()
        for arr in (y2, d2, f2):
            arr[cut] = rng.normal(0, 50, (len(cut), h))
        b = L.arms(yf, df, ff, y2, d2, f2, t_fit=tf, t_eval=te)
        assert a["w_rolling"][i] == b["w_rolling"][i]
        assert a["w_hedge"][i] == b["w_hedge"][i]
    # the first evaluation window uses the last 60 fit windows only
    assert (
        a["w_rolling"][0] == L.closed_form_weight(yf[-60:], df[-60:], ff[-60:])["alpha"]
    )
    assert a["w_hedge"][0] == 0.5


def test_arms_rolling_matches_direct_loop():
    (yf, df, ff, ye, de, fe), tf, te = _fit_eval(seed=2, n_eval=120)
    h = ye.shape[1]
    w = L.rolling_weights(yf, df, ff, ye, de, fe, tf, te)
    Y, D, F, T = (
        np.vstack([yf, ye]),
        np.vstack([df, de]),
        np.vstack([ff, fe]),
        np.r_[tf, te],
    )
    for i, t in enumerate(te):
        lab = np.flatnonzero(T + h <= t)[-60:]
        assert w[i] == L.closed_form_weight(Y[lab], D[lab], F[lab])["alpha"]


def test_hedge_learning_rate():
    (yf, df, ff, ye, de, fe), tf, te = _fit_eval(n_eval=50, h=1)
    w = L.hedge_weights(ye, de, fe, te)
    eta = np.sqrt(8 * np.log(2) / 50)
    ld, lf = ((de - ye) ** 2).mean(1), ((fe - ye) ** 2).mean(1)
    k = 20  # with h = 1 and consecutive origins, windows 0..19 are labelled at window 20
    expect = np.exp(-eta * ld[:k].sum()) / (
        np.exp(-eta * ld[:k].sum()) + np.exp(-eta * lf[:k].sum())
    )
    assert w[k] == pytest.approx(expect)


def test_noise_forecast():
    a = L.noise_forecast(1599189, np.array([10, 20, 30]), 6, 0.0, 1.0, 100)
    b = L.noise_forecast(1599189, np.array([30]), 6, 0.0, 1.0, 100)
    assert np.array_equal(a[2], b[0])
    assert not np.array_equal(a[0], a[1])
    c = L.noise_forecast(1599190, np.array([10]), 6, 0.0, 1.0, 100)
    assert not np.array_equal(a[0], c[0])
    z = np.random.default_rng(20261207 + 1599189).standard_normal((100, 24))
    assert np.array_equal(
        L.noise_forecast(1599189, np.array([7]), 3, 2.0, 3.0, 100), 2 + 3 * z[[7], :3]
    )


# ------------------------------------------------------------------------------------------------------------------------ statistics


def test_cr2_hand_example():
    # values 1..6, clusters a a b b b c: mean 3.5, S = (-4, 1.5, 2.5), n = (2, 3, 1)
    # V = (16 / (4/6) + 2.25 / (3/6) + 6.25 / (5/6)) / 36 = (24 + 4.5 + 7.5) / 36 = 1, df = 36 / (4 + 9 + 1)
    r = L.cr2_interval([1, 2, 3, 4, 5, 6], list("aabbbc"), 0.95)
    df = 36 / 14
    assert (
        r["mean"] == 3.5
        and r["se"] == pytest.approx(1.0)
        and r["df"] == pytest.approx(df)
    )
    q = sps.t.ppf(0.975, df)
    assert r["lo"] == pytest.approx(3.5 - q) and r["hi"] == pytest.approx(3.5 + q)
    assert r["p"] == pytest.approx(2 * sps.t.sf(3.5, df))
    assert r["clusters"] == 3 and r["n"] == 6


def test_cr2_coverage_unequal_clusters():
    sizes = [15, 15, 15, 5, 5, 5, 5, 5, 1, 1, 1]  # the expected allocation of 5.1
    cl = np.repeat(np.arange(len(sizes)), sizes)
    rng = np.random.default_rng(20261207)
    hits, reps = 0, 3000
    for _ in range(reps):
        u = rng.normal(
            0, np.sqrt(0.15), len(sizes)
        )  # intra-institution correlation 0.15
        g = 0.4 + u[cl] + rng.normal(0, np.sqrt(0.85), len(cl))
        r = L.cr2_interval(g, cl, 0.95)
        hits += r["lo"] <= 0.4 <= r["hi"]
    cov = hits / reps
    assert 0.92 <= cov <= 0.985, cov


def test_cr2_pvalue_matches_interval():
    rng = np.random.default_rng(1)
    g, cl = rng.normal(0.3, 1, 40), rng.integers(0, 6, 40)
    r = L.cr2_interval(g, cl, 0.95)
    assert (r["p"] < 0.05) == (r["lo"] > 0 or r["hi"] < 0)


def test_decide_exactly_one_outcome():
    grid = np.round(np.arange(-3, 3.01, 0.25), 2)
    seen = set()
    for delta in (0.5, 1.0):
        for lo in grid:
            for hi in grid[grid >= lo]:
                out = L.decide(lo, hi, delta)
                conds = [
                    ("WORSE", hi < 0),
                    ("RELEVANT BENEFIT", lo > 0 and hi >= delta),
                    ("SMALL BENEFIT", lo > 0 and hi < delta),
                    ("EQUIVALENT", lo > -delta and hi < delta and lo <= 0),
                ]
                first = next((name for name, c in conds if c), "UNDETERMINED")
                assert out == first
                seen.add(out)
    assert seen == {
        "WORSE",
        "RELEVANT BENEFIT",
        "SMALL BENEFIT",
        "EQUIVALENT",
        "UNDETERMINED",
    }
    assert L.decide(-0.3, 0.4, 1.0) == "EQUIVALENT"
    assert (
        L.decide(-0.5, -0.1, 1.0) == "WORSE"
    )  # also inside the margin: the order decides
    assert L.decide(0.2, 1.0, 1.0) == "RELEVANT BENEFIT"
    assert L.decide(-1.2, 0.4, 1.0) == "UNDETERMINED"
    assert L.equivalence_margin(-0.3, 0.4) == 0.4


def test_bootstraps_and_holm():
    rng = np.random.default_rng(0)
    g, cl = rng.normal(1.0, 1, 60), np.repeat(np.arange(12), 5)
    lo, hi = L.cluster_bootstrap(g, cl, n=2000)
    assert lo < g.mean() < hi
    assert (lo, hi) == L.cluster_bootstrap(g, cl, n=2000)
    d = rng.normal(0.5, 1, 300)
    lo, hi = L.block_bootstrap(d, np.mean, 6, n=2000)
    assert lo < d.mean() < hi
    idx = L._mbb_indices(10, 3, 4, np.random.default_rng(0))
    assert idx.shape == (4, 10) and idx.max() <= 9
    assert np.allclose(L.holm([0.01, 0.04, 0.03, 0.2]), [0.04, 0.09, 0.09, 0.2])


def test_pw_block_length_needs_arch():
    try:
        import arch  # noqa: F401
    except ImportError:
        with pytest.raises(RuntimeError, match="arch is not importable"):
            L.pw_block_length(np.random.default_rng(0).normal(size=200))
    else:
        assert L.pw_block_length(np.random.default_rng(0).normal(size=200)) >= 1


# ------------------------------------------------------------------------------------------------------------------------ gates, log


def _git(cwd, *args):
    subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True)


def test_commit_check(tmp_path):
    remote, repo = tmp_path / "remote.git", tmp_path / "repo"
    _git(tmp_path, "init", "--bare", "-b", "main", str(remote))
    _git(tmp_path, "clone", str(remote), str(repo))
    _git(repo, "config", "user.email", "t@t")
    _git(repo, "config", "user.name", "t")
    f = repo / "prereg.md"
    f.write_text("v1\n")
    _git(repo, "add", "prereg.md")
    _git(repo, "commit", "-m", "x")
    _git(repo, "push", "origin", "main")
    res = L.commit_check(repo, [f])
    assert list(res) == [str(f)]
    f.write_text("v2\n")  # changed against HEAD
    with pytest.raises(L.SealError, match="changed"):
        L.commit_check(repo, [f])
    _git(repo, "commit", "-am", "y")  # committed, not pushed
    with pytest.raises(L.SealError, match="not in origin/main"):
        L.commit_check(repo, [f])
    g = repo / "sel.json"
    g.write_text("{}")
    with pytest.raises(L.SealError, match="not tracked"):
        L.commit_check(repo, [g])
    with pytest.raises(L.SealError, match="missing"):
        L.commit_check(repo, [repo / "nope"])


def test_require_stage_and_sealed(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "LOG", tmp_path / "PROGRESS.md")
    monkeypatch.setenv("REV1_STAGE", "smoke")
    L.require_stage("smoke")
    assert "stage smoke entered" in (tmp_path / "PROGRESS.md").read_text()
    with pytest.raises(L.SealError):
        L.require_stage("valb")
    with pytest.raises(ValueError):
        L.require_stage("dev")
    with pytest.raises(L.SealError):
        L.require_commit()  # not a test-reading stage
    d = tmp_path / "c1test"
    L.assert_sealed([d])
    d.mkdir()
    L.assert_sealed([d])
    (d / "x.npz").write_text("")
    with pytest.raises(L.SealError):
        L.assert_sealed([d])


# -------------------------------------------------------------------------------------------------------------------------- parallel


def _job_ok(job):
    Path(job["out"]).write_text("ok")


def _job_dies_once(job):
    flag = Path(job["out"] + ".tried")
    if not flag.exists():
        flag.write_text("1")
        os._exit(3)
    Path(job["out"]).write_text("ok")


def _job_always_fails(job):
    raise ValueError("boom")


def test_parallel_resume_restart_and_failure(tmp_path):
    log = tmp_path / "P.md"
    jobs = [{"out": str(tmp_path / f"j{i}.txt"), "name": f"j{i}"} for i in range(5)]
    Path(jobs[0]["out"]).write_text("old")
    assert P.run_jobs(jobs, _job_ok, n_workers=2, threads=1, log=log) == 0
    assert Path(jobs[0]["out"]).read_text() == "old"  # skipped, not rerun
    assert all(Path(j["out"]).exists() for j in jobs)
    assert log.read_text().count("job ok") == 4
    jobs2 = [{"out": str(tmp_path / f"d{i}.txt")} for i in range(3)]
    assert P.run_jobs(jobs2, _job_dies_once, n_workers=2, threads=1, log=log) == 0
    assert all(Path(j["out"]).exists() for j in jobs2)
    assert "died" in log.read_text()
    jobs3 = [{"out": str(tmp_path / "f.txt")}]
    assert P.run_jobs(jobs3, _job_always_fails, n_workers=1, threads=1, log=log) == 1
    assert "job FAILED" in log.read_text()


# ------------------------------------------------------------------------------------------------------------------------------ data


def test_load_raw_nab_aws_is_hourly_mean():
    s = L.load_raw("nab_aws_cpu")
    assert str(s.index.freq) == "<Hour>" and s.index.is_monotonic_increasing
    head = s.iloc[: L.make_parts(len(s))["valb"][1]]  # train, val-A, val-B only
    assert head.max() <= 100  # a percentage, not a sum of twelve
    assert s.name == "nab_aws_cpu"


def test_load_raw_burstgpt_segment_is_whole_days():
    s = L.load_raw("burstgpt_s1_1h")
    assert len(s) % 24 == 0 and s.index[0].hour == 0
    assert L.steps_per_day(s.index) == 24
    assert L.steps_per_day(L.load_raw("burstgpt_s1_5min").index) == 288


def test_load_ip_reserved_series():
    s = L.load_ip(12)  # id 12 was forecast in round 11 (reserved), not a pool candidate
    assert s.index.freq is not None and str(s.index.freq) == "<Hour>"
    assert len(s) == 6718 and s.dtype == np.float64
