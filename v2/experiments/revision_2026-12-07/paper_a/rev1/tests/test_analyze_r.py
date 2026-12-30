"""Tests of analyze_r.py (DEVIATIONS_REV1.md A2, C45)."""

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import analyze_r as AR  # noqa: E402
import rev1_lib as R  # noqa: E402


def test_per_series_means_over_horizons_and_marks_a_missing_horizon():
    g = pd.DataFrame(
        {
            "series": ["a", "a", "a", "b", "b"],
            "h": [1, 6, 24, 1, 6],
            "B_g3": [1.0, 2.0, 3.0, 5.0, 7.0],
        }
    )
    s = AR.per_series(g, ["B_g3"], (1, 6, 24), {"a": "m-mid", "b": "m-small"})
    s = s.set_index("series")
    assert s.loc["a", "B_g3"] == 2.0 and np.isnan(s.loc["b", "B_g3"])
    assert s["family"].tolist() == ["m-mid", "m-small"]


def test_family_is_the_one_of_c45():
    assert len(AR.FAMILY) == 8 and len({n for n, _ in AR.FAMILY}) == 8
    assert not {f for _, f in AR.FAMILY} & {
        "E1:B_g3",
        "A1:B_m3_equal",
    }  # the primary ones


C1 = R.OUT / "c1"
NEED = [C1 / "tables" / f for f in ("guard_mix_gains.csv", "guard_mix_summary.json")]


@pytest.mark.skipif(
    not all(f.exists() for f in NEED), reason="tables of stage C1 absent"
)
def test_dry_run_on_the_tables_of_stage_c1(tmp_path, monkeypatch):
    """The whole analysis on a stage that was seen before A2 (institutions in the place of families): it runs, its
    unguarded gain agrees with the registered per-series gain of C1, and the outputs are complete.
    """
    td = tmp_path / "tables"
    td.mkdir()
    for f in (
        "guard_mix_gains.csv",
        "guard_mix_summary.json",
        "live_mix_gains.csv",
        "live_mix_summary.json",
    ):
        shutil.copy(C1 / "tables" / f, td / f)
    monkeypatch.setattr(R, "PROGRESS", tmp_path / "progress.md", raising=False)
    monkeypatch.setattr(R, "progress", lambda *a, **k: None)
    S = AR.analyze(test_dir=C1 / "test", out_dir=tmp_path, hs=(1, 6, 24), strict=False)
    assert (
        S["check.chas_E1_max_abs_diff"] < 1e-9
        and S["check.chas_E2_max_abs_diff"] < 1e-9
    )
    reg = pd.read_csv(C1 / "tables" / "series_gains.csv")
    p1 = reg[reg.comparison == "P1"]["G"].mean()
    assert (
        abs(S["plain.mean"] - p1) < 1e-9
        and S["plain.lo"] < S["plain.mean"] < S["plain.hi"]
    )
    assert S["RP1.decision"] in (
        "WORSE",
        "RELEVANT BENEFIT",
        "SMALL BENEFIT",
        "EQUIVALENT",
        "UNDETERMINED",
    )
    assert S["repair.verdict"] in (
        "REPAIRED",
        "NOT REPAIRED",
        "NO HARM WITHOUT A GUARD",
    )
    fam = pd.read_csv(td / "secondary_holm_r.csv")
    assert (
        len(fam) == 8
        and fam["p_holm"].between(0, 1).all()
        and (fam["p_holm"] >= fam["p"] - 1e-12).all()
    )
    for f in ("primary_r.csv", "tails_r.csv", "series_gains_r.csv"):
        assert (td / f).exists()
    assert (
        json.loads((tmp_path / "summary_r.json").read_text())["n_series"]
        == S["n_series"]
    )
