"""Tests of live_mix.py (addition A1 of DEVIATIONS_REV1.md)."""

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import live_mix as LM  # noqa: E402
import rev1_lib as R  # noqa: E402
import stage_common as SC  # noqa: E402


def _grid_min(M, n):
    """Lowest w' M w over the simplex grid with step 1/n (an upper bound of the minimum)."""
    K, best = len(M), np.inf
    for c in itertools.product(range(n + 1), repeat=K - 1):
        if sum(c) <= n:
            w = np.array([*c, n - sum(c)]) / n
            best = min(best, float(w @ M @ w))
    return best


@pytest.mark.parametrize("K", [2, 3, 4])
def test_simplex_weights_reach_the_minimum(K):
    rng = np.random.default_rng(K)
    for i in range(30):
        E = rng.normal(size=(K + 4, K)) * rng.uniform(0.2, 3.0, size=K)
        if i % 3 == 0:  # correlated errors: the minimum often lies on a face
            E += rng.normal(size=(K + 4, 1)) * 2
        M = E.T @ E
        w = LM.simplex_weights(M)
        assert (w >= 0).all() and abs(w.sum() - 1) < 1e-12
        assert w @ M @ w <= _grid_min(M, 40 if K < 4 else 20) + 1e-12


def test_simplex_weights_ties_and_degenerate_cases():
    # no information: the smaller subset, then the member order
    assert LM.simplex_weights(np.zeros((3, 3))).tolist() == [1.0, 0.0, 0.0]
    # two identical members ahead of the first: their pair is singular and dropped, the first of the two wins
    M = np.array([[4.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]])
    assert LM.simplex_weights(M).tolist() == [0.0, 1.0, 0.0]
    # uncorrelated errors: weights inverse to the squared errors
    assert np.allclose(LM.simplex_weights(np.diag([2.0, 1.0, 1.0])), [0.2, 0.4, 0.4])


def _two(seed=0, n_fit=80, n_ev=150, h=6):
    """Two forecasts in three regimes so that the closed-form weight is clipped at 0, interior, and clipped at 1."""
    rng = np.random.default_rng(seed)
    n = n_fit + n_ev
    y = rng.normal(size=(n, h))
    a, b = n_fit + 30, n_fit + 90
    e_fm, e_dec = rng.normal(size=(n, h)) * 0.8, rng.normal(size=(n, h))
    e_fm[:a] *= 0.6
    e_dec[:a] = 2 * e_fm[:a] + rng.normal(size=(a, h)) * 0.05  # fm ahead: weight 0
    e_dec[b:] *= 0.3
    e_fm[b:] = 2 * e_dec[b:] + rng.normal(size=(n - b, h)) * 0.05  # dec ahead: weight 1
    dec, fm = y + e_dec, y + e_fm
    y[rng.random(size=(n, h)) < 0.05] = np.nan  # masked targets
    t = np.arange(0, 3 * n, 3)
    f, e = slice(0, n_fit), slice(n_fit, n)
    return (y[f], dec[f], fm[f], t[f]), (y[e], dec[e], fm[e], t[e])


def test_two_members_equal_the_registered_rolling_and_closed_form_weights():
    (yf, df, ff, tf), (ye, de, fe, te) = _two()
    a = LM.mix_arms(yf, [df, ff], ye, [de, fe], tf, te)
    w_roll = R.rolling_weights(yf, df, ff, ye, de, fe, tf, te, W=60)
    assert w_roll.min() == 0.0 and w_roll.max() > 0.9  # both ends of the clip occur
    assert np.allclose(a["w_live"][:, 0], w_roll, atol=1e-9)
    assert np.allclose(a["w_live"].sum(axis=1), 1.0)
    assert abs(a["w_fixed"][0] - R.closed_form_weight(yf, df, ff)["alpha"]) < 1e-9
    assert np.allclose(a["equal"], (de + fe) / 2)


def test_masked_targets_are_ignored():
    (yf, df, ff, tf), (ye, de, fe, te) = _two(1)
    a = LM.mix_arms(yf, [df, ff], ye, [de, fe], tf, te)
    df2, de2 = df.copy(), de.copy()
    df2[~np.isfinite(yf)] = 1e6
    de2[~np.isfinite(ye)] = np.nan
    b = LM.mix_arms(yf, [df2, ff], ye, [de2, fe], tf, te)
    for k in ("w_live", "w_live200", "w_fixed"):
        assert np.array_equal(a[k], b[k])


def test_weights_use_labelled_windows_only():
    (yf, df, ff, tf), (ye, de, fe, te) = _two(2)
    h, j0 = ye.shape[1], 70
    a = LM.mix_arms(yf, [df, ff], ye, [de, fe], tf, te)
    ye2, de2 = ye.copy(), de.copy()
    ye2[j0:] += 5.0
    de2[j0:] -= 3.0
    b = LM.mix_arms(yf, [df, ff], ye2, [de2, fe], tf, te)
    before = te < te[j0] + h  # row j0 is labelled from te[j0] + h on
    assert before.sum() > j0 and not before.all()
    for k in ("w_live", "w_live200"):
        assert np.array_equal(a[k][before], b[k][before])
        assert not np.array_equal(a[k][~before], b[k][~before])
    assert np.array_equal(a["w_fixed"], b["w_fixed"])


def test_chosen_member_and_three_members():
    rng = np.random.default_rng(3)
    y = rng.normal(size=(200, 3))
    P = [y + rng.normal(size=y.shape) * s for s in (0.9, 0.3, 0.6)]
    t = np.arange(200)
    f, e = slice(0, 100), slice(100, 200)
    a = LM.mix_arms(y[f], [p[f] for p in P], y[e], [p[e] for p in P], t[f], t[e])
    assert np.array_equal(a["chosen"], P[1][e])
    assert a["w_live"].shape == (100, 3) and (a["w_live"] >= 0).all()
    assert np.allclose(a["w_live"].sum(axis=1), 1.0)
    assert np.argmax(a["w_fixed"]) == 1


ARMS = R.OUT / "dev" / "tables" / "arms_vs_expert.csv"


@pytest.mark.skipif(not ARMS.exists(), reason="stage D tables absent")
@pytest.mark.parametrize("trace,h", [("cesnet", 6), ("geant", 1), ("nab_twitter", 24)])
def test_agrees_with_the_registered_arms_of_stage_d(trace, h):
    arms = pd.read_csv(ARMS)
    arms = arms[(arms.trace == trace) & (arms.h == h)].set_index("arm")["rmse"]
    assert (
        abs(
            LM.cell("dev", trace, h, SC.DET_SEED, LM.M3)["equal"] - arms["ref_ensemble"]
        )
        < 1e-10
    )
    two = [LM.cell("dev", trace, h, s, (LM.DEC, SC.EXPERT_E1)) for s in SC.SEEDS]
    assert abs(np.mean([r["live"] for r in two]) - arms["rolling"]) < 1e-9
    assert abs(np.mean([r["fixed"] for r in two]) - arms["chas"]) < 1e-9
