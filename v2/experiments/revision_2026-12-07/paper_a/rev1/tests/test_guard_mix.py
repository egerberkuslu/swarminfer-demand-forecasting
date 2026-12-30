"""Tests of guard_mix.py (addition A2 of DEVIATIONS_REV1.md)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import guard_mix as GM  # noqa: E402
import stage_common as SC  # noqa: E402

H = 3


def _halves(off_first, off_second, n=20, seed=0):
    """Val-B rows whose expert error is +1 everywhere and whose decomposition error is off_first on the first half and
    off_second on the second half."""
    y = np.random.default_rng(seed).normal(size=(n, H))
    f = y + 1.0
    d = y.copy()
    d[: n // 2] += off_first
    d[n // 2 :] += off_second
    return y, d, f


def test_half_decisions_known_answers():
    # both halves: the decomposition expert is perfect on the first and better than the expert on the second half
    assert GM.half_decisions(*_halves(0.0, 0.5)) == (True, True)
    # one half: weight 1/3 from the first half helps the second; weight 1 from the second half hurts the first
    assert GM.half_decisions(*_halves(-2.0, 0.0)) == (True, False)
    # none: weight 1 from the first half hurts the second; weight 0 from the second half ties on the first
    assert GM.half_decisions(*_halves(0.0, 2.0)) == (False, False)


def _rows(n, t0, seed, d_off=0.0, f_off=1.0):
    y = np.random.default_rng(seed).normal(size=(n, H))
    return y, y + d_off, y + f_off, t0 + np.arange(n)


def test_weight_zero_gives_the_expert_exactly():
    yf, df, ff, tf = _rows(30, 0, 1)
    ye, de, fe, te = _rows(40, 100, 2)
    ff = yf.copy()  # the expert is exact on val-B, so the closed-form weight is 0
    fe = fe + 0.3
    g = GM.guard_arms(yf, df, ff, tf, ye, de, fe, te)
    assert g["alpha"] == 0.0
    for k in GM.ARMS:
        assert np.array_equal(g["fc"][k], fe), k
    assert not g["on3"].any()  # mixture equal to the expert: every origin is a tie


def test_g3_uses_labelled_windows_only():
    rng = np.random.default_rng(3)
    yf, df, ff, tf = _rows(80, 0, 4, d_off=0.0)
    ye = rng.normal(size=(120, H))
    de = ye + rng.normal(scale=1.5, size=ye.shape)
    fe = ye + 1.0
    te = 200 + np.arange(120)
    base = GM.online_on(yf, df, ff, tf, ye, de, fe, te, 0.7)
    assert base.any() and not base.all()
    for i in (0, 5, 37, 90, 119):
        late = te + H > te[i]  # windows not yet labelled at origin te[i]
        ye2, de2, fe2 = ye.copy(), de.copy(), fe.copy()
        ye2[late] = rng.normal(size=ye2[late].shape) * 50
        de2[late] += 99.0
        fe2[late] -= 99.0
        new = GM.online_on(yf, df, ff, tf, ye2, de2, fe2, te, 0.7)
        assert new[i] == base[i]


def test_g3_switches_to_the_expert_after_a_shift():
    yf, df, ff, tf = _rows(
        80, 0, 5
    )  # val-B: decomposition exact, expert off by 1, weight 1
    ye, de, fe, te = _rows(200, 100, 6)
    de[100:] += 5.0  # from window 100 on the decomposition expert is far worse
    g = GM.guard_arms(yf, df, ff, tf, ye, de, fe, te)
    assert g["alpha"] == 1.0
    on = g["on3"]
    assert on[:100].all()
    # mixture squared error 25 h per bad window, expert h per window: off once 3 bad windows are labelled
    first_off = np.argmax(~on)
    assert te[first_off] == te[100 + 2] + H
    assert not on[first_off:].any()
    assert np.array_equal(g["fc"]["g3"][first_off:], fe[first_off:])
    assert np.array_equal(g["fc"]["g3"][:100], g["fc"]["chas"][:100])


def test_g3_tie_goes_to_the_expert():
    yf, df, ff, tf = _rows(80, 0, 7, d_off=-1.0, f_off=1.0)
    ye, de, fe, te = _rows(50, 100, 8, d_off=-1.0, f_off=1.0)
    # weight 1: the mixture is the decomposition expert, with the same squared error as the expert in every window
    assert not GM.online_on(yf, df, ff, tf, ye, de, fe, te, 1.0).any()
    # weight 1/2: the mixture is exact, so it is used wherever a window is labelled
    assert GM.online_on(yf, df, ff, tf, ye, de, fe, te, 0.5).all()
    # no labelled window at all: a tie, the expert
    assert not GM.online_on(yf[:0], df[:0], ff[:0], tf[:0], ye, de, fe, te, 0.5)[
        :H
    ].any()


def test_guard_that_never_switches_off_equals_unguarded():
    yf, df, ff, tf = _rows(60, 0, 9)
    ye, de, fe, te = _rows(70, 100, 10)
    g = GM.guard_arms(yf, df, ff, tf, ye, de, fe, te)
    assert g["on1"] and g["on2"] and g["on3"].all()
    for k in GM.GUARDS:
        assert np.array_equal(g["fc"][k], g["fc"]["chas"]), k


def _unit(series, h, seed, rng, n=30):
    e = rng.uniform(0.5, 2.0, size=n)
    c = e + rng.normal(scale=0.3, size=n) + 0.1
    on3 = rng.random(n) < 0.6
    return dict(
        series=series,
        expert="E1",
        h=h,
        seed=seed,
        alpha=0.4,
        on1=bool(rng.random() < 0.5),
        on2=bool(rng.random() < 0.3),
        on3=on3,
        sse_expert=e,
        sse_chas=np.abs(c),
        n_obs=n * 2,
        rmse={"expert": float(np.sqrt(e.sum() / (n * 2)))},
    )


def _units():
    rng = np.random.default_rng(11)
    return [
        _unit(s, h, k, rng)
        for s in ("a", "b", "c", "d")
        for h in (1, 6)
        for k in (42, 123)
    ]


def test_random_control_reproducible_and_keeps_counts():
    """C45 (a, b): draws among the cells with a positive weight (g1, g2), among their pooled windows (g3, g13) and
    within each cell (g3_within); the guard's number of switched-off units is kept in every draw.
    """
    u = _units()
    for x in (u[0], u[5]):  # weight 0: CHA-S equals the expert, nothing to switch
        x["alpha"], x["sse_chas"] = 0.0, x["sse_expert"].copy()
        x["on3"] = np.zeros(len(x["on3"]), bool)
    pos = np.array([x["alpha"] > 0 for x in u])
    for gd in GM.CONTROLS:
        a, b = GM.control_rmse(u, gd, draws=50), GM.control_rmse(u, gd, draws=50)
        assert np.array_equal(a, b), gd
    r_exp = np.array([np.sqrt(x["sse_expert"].sum() / x["n_obs"]) for x in u])
    r_chas = np.array([np.sqrt(x["sse_chas"].sum() / x["n_obs"]) for x in u])
    for gd, key in (("g1", "on1"), ("g2", "on2")):
        R = GM.control_rmse(u, gd, draws=50)
        off = np.isclose(R, r_exp) & ~np.isclose(R, r_chas)
        assert (off.sum(axis=1) == sum(not x[key] for x in u if x["alpha"] > 0)).all()
        assert not off[:, ~pos].any() and np.allclose(R[:, ~pos], r_exp[~pos])
    # windows: with sse_chas - sse_expert = 1 in every window of a positive cell, the RMSE shows how many windows of
    # the cell stayed on CHA-S
    v = [dict(x, sse_chas=x["sse_expert"] + float(x["alpha"] > 0)) for x in u]
    s_exp = np.array([x["sse_expert"].sum() for x in v])
    n_obs = np.array([x["n_obs"] for x in v])
    win = np.array([len(x["on3"]) for x in v])

    def n_off(control):
        return win - np.rint(GM.control_rmse(v, control, draws=50) ** 2 * n_obs - s_exp)

    want3 = np.array([GM.off_windows(x, "g3").sum() for x in v])
    want13 = np.array([GM.off_windows(x, "g13").sum() for x in v])
    assert (n_off("g3_within")[:, pos] == want3[pos]).all()
    for control, want in (("g3", want3), ("g13", want13)):
        k = n_off(control)[:, pos]
        assert (k.sum(axis=1) == want[pos].sum()).all(), control
        assert (
            k != want[pos]
        ).any(), control  # the pooled draw does not keep the counts of the cells
        assert (k >= 0).all() and (k <= win[pos]).all()
    assert (
        want13[pos].sum() > want3[pos].sum()
    )  # g13 also switches off the cells that g1 switched off
    d = GM.draw_off(40, 7, np.random.default_rng(0), draws=100)
    assert (d.sum(axis=1) == 7).all() and len({r.tobytes() for r in d}) > 90
    # _pick: the sum over a random subset of the given size
    c = GM._pick(np.arange(1.0, 6.0), np.array([0, 5, 2]), np.random.default_rng(1))
    assert c[0] == 0 and c[1] == 15 and 3 <= c[2] <= 9


def test_draw_stats_match_the_tables():
    """draw_stats on the RMSE of a guard itself gives the mean gain and fifth percentile of the gain tables."""
    u = _units()
    for x in u:
        x["rmse"]["g3"] = float(
            np.sqrt(
                np.where(x["on3"], x["sse_chas"], x["sse_expert"]).sum() / x["n_obs"]
            )
        )
    per_seed = pd.DataFrame(
        [
            dict(series=x["series"], h=x["h"], arm=a, rmse=x["rmse"][a])
            for x in u
            for a in ("expert", "g3")
        ]
    )
    rows = per_seed.groupby(["series", "h", "arm"], as_index=False)["rmse"].mean()
    rows = rows.pivot(index=["series", "h"], columns="arm", values="rmse")
    rows = pd.DataFrame(
        [
            dict(
                series=s,
                expert="E1",
                expert_model="x",
                h=h,
                arm=a,
                rmse=r[a if a in ("expert", "g3") else "expert"],
            )
            for (s, h), r in rows.iterrows()
            for a in GM.ARMS
        ]
    )
    g = GM.gains(rows)
    mean_gain, p5 = GM.draw_stats(u, np.array([x["rmse"]["g3"] for x in u]), (1, 6))
    assert np.isclose(mean_gain[0], g["B_g3"].mean())
    s = GM.series_means(g, (1, 6))
    assert np.isclose(p5[0], np.percentile(s["B_g3"], 5))


DEV_TAB = SC.stage_dir("dev") / "tables" / "arms_vs_expert.csv"


@pytest.mark.skipif(not DEV_TAB.exists(), reason="stage D tables absent")
@pytest.mark.parametrize(
    "trace,h", [("cesnet", 1), ("abilene", 3), ("geant", 6), ("nab_twitter", 24)]
)
def test_unguarded_reproduces_registered_chas_on_stage_d(trace, h):
    try:
        cs = [GM.cell("dev", trace, h, s, SC.EXPERT_E1) for s in SC.SEEDS]
    except FileNotFoundError:
        pytest.skip("stage D forecasts absent")
    t = pd.read_csv(DEV_TAB)
    t = t[(t["trace"] == trace) & (t["h"] == h) & (t["dec"] == "dec")].set_index("arm")[
        "rmse"
    ]
    for arm in ("chas", "expert"):
        assert np.isclose(
            np.mean([c["rmse"][arm] for c in cs]), t[arm], rtol=1e-12, atol=0
        ), arm
