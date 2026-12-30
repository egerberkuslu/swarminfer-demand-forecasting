"""Tests of r_stats.py (addition A2 of DEVIATIONS_REV1.md)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import c1_stats as CS  # noqa: E402
import r_stats as RS  # noqa: E402


def _g(seed=0, sizes=(18, 30, 13), shift=0.0):
    rng = np.random.default_rng(seed)
    fam = np.repeat(["m-large", "m-mid", "m-small"], sizes)
    return pd.DataFrame(
        {
            "series": [f"s{i}" for i in range(len(fam))],
            "family": fam,
            "G": rng.normal(shift, 2.0, size=len(fam)),
        }
    )


def test_interval_equals_the_registered_stratified_bootstrap():
    g = _g()
    ci = RS.interval(g, 0.975, n=2000)
    lo, hi = CS.stratified_series_bootstrap(
        g.rename(columns={"family": "institution"}), n=2000, level=0.975
    )
    assert (ci["lo"], ci["hi"]) == (lo, hi)
    assert abs(ci["mean"] - g["G"].mean()) < 1e-12
    assert ci["n"] == 61 and ci["strata"] == 3
    assert RS.interval(g, 0.975, n=2000) == ci  # reproducible


def test_non_finite_series_are_dropped_and_counted():
    g = _g(1)
    g.loc[3, "G"] = np.nan
    ci = RS.interval(g, 0.95, n=500)
    assert ci["n"] == 60 and ci["n_dropped_nonfinite"] == 1


def test_bootstrap_p():
    assert RS.boot_p(np.full(999, 0.5)) == 2 / 1000
    assert RS.boot_p(np.array([-1.0, 1.0] * 500)) == 1.0
    m = np.r_[np.full(950, 1.0), np.full(49, -1.0)]
    assert abs(RS.boot_p(m) - 2 * 50 / 1000) < 1e-12
    assert RS.interval(_g(2, shift=3.0), 0.95, n=2000)["p"] < 0.01


def test_primary_applies_the_rule_of_5_5():
    g = _g(3, sizes=(40, 40, 40))
    g["G"] = g["G"] * 0.05 + 0.1
    pr = RS.primary(g)
    assert pr["decision"] == "SMALL BENEFIT" and pr["delta_min"] == max(
        -pr["lo"], pr["hi"]
    )
    g["G"] -= 5
    assert RS.primary(g)["decision"] == "WORSE"


def test_tail():
    t = RS.tail(np.r_[np.linspace(0, 1, 99), -30.0])
    assert t["min"] == -30.0 and t["share_below_floor"] == 0.01 and t["n"] == 100
    assert t["p05"] == np.quantile(np.r_[np.linspace(0, 1, 99), -30.0], 0.05)


def test_holm_family_marks_both_directions():
    f = RS.holm_family(
        [
            {"name": "a", "lo": 0.2, "hi": 0.9, "p": 0.001},
            {"name": "b", "lo": -0.9, "hi": -0.1, "p": 0.002},
            {"name": "c", "lo": -0.1, "hi": 0.4, "p": 0.3},
        ]
    ).set_index("name")
    assert f.loc["a", "significant_favour"] and not f.loc["a", "significant_against"]
    assert f.loc["b", "significant_against"] and not f.loc["b", "significant_favour"]
    assert (
        not f.loc["c", "significant_favour"] and not f.loc["c", "significant_against"]
    )
    assert f.loc["c", "p_holm"] == 0.3 and abs(f.loc["a", "p_holm"] - 0.003) < 1e-12


def test_repair_criterion():
    eq, worse = {"decision": "EQUIVALENT"}, {"decision": "WORSE"}
    und = {"decision": "UNDETERMINED"}
    good, bad = {"p05": -0.4}, {"p05": -6.0}
    # harm without a guard, guard meets all three conditions
    r = RS.repair(eq, good, -2.0, worse, bad)
    assert r["verdict"] == "REPAIRED" and r["a_rp1_no_harm"] and r["b_tail_above_floor"]
    # the tail is not better than that of the random control
    assert RS.repair(eq, good, -0.3, worse, bad)["verdict"] == "NOT REPAIRED"
    # the tail of the guarded arm is below the floor
    assert RS.repair(eq, bad, -9.0, worse, bad)["verdict"] == "NOT REPAIRED"
    # RP1 is undetermined
    assert RS.repair(und, good, -2.0, und, bad)["verdict"] == "NOT REPAIRED"
    # no harm without a guard: never called a repair
    assert RS.repair(eq, good, -2.0, eq, good)["verdict"] == "NO HARM WITHOUT A GUARD"
    # an equivalent mean with a tail below the floor is harm
    assert RS.repair(eq, good, -2.0, eq, bad)["verdict"] == "REPAIRED"
