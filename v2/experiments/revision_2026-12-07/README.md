# Registered confirmation and serving rounds (December 2026)

This folder holds the code, the registration, the frozen selections and the result tables of the two rounds that carry a registered decision.

| Round | Series | Registered comparisons | Result |
|---|---|---|---|
| Confirmation round (`c1`) | 92 unused CESNET-TimeSeries24 IP series, 10 institutions | CHA-S with Chronos-Bolt against Chronos-Bolt, and CHA-S with the selected newer model against that model | +0.22 % and +0.08 %, both equivalent within a 1 % margin |
| Serving round (`r`) | 60 ServeGen client series | CHA-S with the online guard, and the equal-weight ensemble, against Chronos-Bolt | +0.94 % and +7.41 %, both above the margin rule. The repair criterion for the guard is **not** met, because the fifth percentile of the per-series gain stays below -1 % |

The development grid (`dev`, 25 cells) and the nine AI inference traces (`c2`) are descriptive.

## Contents

- `../../submission/paper_a/contract/REPAIR_PREREG_REV1.md`: the registration, byte for byte as committed. Its SHA-256 is in `paper_a/rev1/PREREG_REV1_COMMITTED`.
- `../../submission/paper_a/contract/DEVIATIONS_REV1.md`: every deviation, clarification and addition, in order, including the registration of the serving round (addition A2) and its outcome.
- `paper_a/rev1/*.py`, `run_*.sh`, `tests/`: library, stages, analyses and unit tests. `BUILD_SPEC.md` describes the layout.
- `paper_a/rev1/sel_rev1_*.json`, `pool_*.json`: frozen selections and series pools.
- `paper_a/rev1/out/{dev,c1,c2,r}/`: result tables, per-series records and summaries. In these files the decision name `RELEVANT BENEFIT` is the "significant gain" of the manuscript.
- `../audit_2026-11-01/paper_a/abase/search/`: hyper-parameter choices of an earlier round that `deep_base.py` reads.
- `check_headline.py`: recomputes the four headline means and the tail counts from the per-series tables in seconds.

The registration was timed only by a push to a private repository, so its date cannot be verified from outside.
The per-window forecasts (several GB) and the raw datasets are not in git. Some records contain absolute paths of the
machine on which they were written; they are kept unchanged so that the recorded digests stay valid.

## Use

```bash
python3 v2/experiments/revision_2026-12-07/check_headline.py

# tests and stages expect the workspace links described in ../repair_2026-10-12/README.md
cd v2/experiments/revision_2026-12-07/paper_a/rev1 && python -m pytest tests
```

Without the raw datasets and the saved forecasts, 7 tests stop on a missing input: three loader tests in `test_core.py`,
three comparisons with saved forecasts in `test_live_mix.py`, and the dry run in `test_analyze_r.py`. Four further tests
are skipped for the same reason. All other tests pass.
