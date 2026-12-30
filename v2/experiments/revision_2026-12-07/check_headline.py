"""Recompute the headline means of the two registered rounds from the shipped per-series gains (seconds, pandas only)."""
from pathlib import Path
import pandas as pd

T = Path(__file__).resolve().parent / "paper_a" / "rev1" / "out"
c = pd.read_csv(T / "c1/tables/series_gains.csv")
c = c.dropna(subset=["G"]) if "G" in c else c
for p in ("P1", "P2"):
    g = c[c.comparison == p].G
    print(f"confirmation round {p}: series {len(g)}, mean gain {g.mean():.2f} %, series below -1 %: {(g < -1).sum()}")
r = pd.read_csv(T / "r/tables/series_gains_r.csv")
for name, col in (
    ("CHA-S with online guard", "E1:B_g3"),
    ("CHA-S without guard", "E1:B_chas"),
    ("equal-weight ensemble", "A1:B_m3_equal"),
):
    g = r[col]
    print(
        f"serving round, {name}: series {len(g)}, mean gain {g.mean():.2f} %, "
        f"5th percentile {g.quantile(0.05):.2f} %, below -1 %: {(g < -1).sum()}"
    )
