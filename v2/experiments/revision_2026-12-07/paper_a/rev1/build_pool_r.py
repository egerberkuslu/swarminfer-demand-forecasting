"""Pool of the held-out round R (DEVIATIONS_REV1.md addition A2, paragraph "Held-out round R"; REPAIR_PREREG_REV1.md 3.2
and the rules of 5.1 as A2 restates them).

  REV1_STAGE=pool Z/.tsfm-venv/bin/python build_pool_r.py
      reads the language families of the ServeGen rate traces (data/raw/servegen_bailian_rate_traces/
      language_<family>_chunk-<n>-trace.csv; no header; column 1 = window start in seconds, step 600 s; column 2 = mean
      request rate, the series) and writes pool_r_rev1.json. It refuses to overwrite an existing pool file that differs.

What is read: the time stamps (column 1) of every row, and the values (column 2) of the rows of train and val-A only,
i.e. the first 70 per cent of the steps under the parts 60/10/15/15 of 3.2 (pandas stops parsing after those rows). The
sha256 of every input file is recorded (bytes, nothing parsed).

Rules of A2, in this order:
  candidates = every file of the families m-large, m-mid, m-small, ordered by sha256("REV1-A2-2026-12-11" + family +
  file number), e.g. sha256("REV1-A2-2026-12-11m-mid17");
  (a) missing share <= 0.05 and zero share <= 0.05 on train and val-A; (b) median of train > 0;
  (c) near-copy screen: Pearson r < 0.95 on train and val-A against every series accepted before it (pairwise complete,
      build_pool.corr_pairwise, the 3.2 outlier rule of the train part applied first, as build_pool does for its
      reference series); (d) at most 30 series per family; all that pass are taken.
  If fewer than 30 pass in total, the pool file records round_runs = false and stage_r.py refuses to run.

The stage reads a series through load_pool_series (full file, sha256 checked against the pool file); stage_c1's
series_files then cuts it after val-B for the val-B step exactly as for the confirmation pool. No per-series copy is
written here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_pool as BP  # noqa: E402
import rev1_lib as L  # noqa: E402

SRC = L.RAW / "servegen_bailian_rate_traces"
POOL_R_FILE = HERE / "pool_r_rev1.json"
SALT = "REV1-A2-2026-12-11"
FAMILIES = ("m-large", "m-mid", "m-small")
STEP_S = 600
CAP, MIN_POOL = 30, 30
MISS_MAX, ZERO_MAX, R_MAX = BP.MISS_MAX, BP.ZERO_MAX, BP.R_MAX
ID_BASE = 100_000  # series id = ID_BASE * (family index + 1) + file number (generator ids of K3 and K4)
START = "2000-01-01"  # nominal clock of the 10-minute index; the trace start is taken as midnight
PAT = re.compile(r"^language_(m-large|m-mid|m-small)_chunk-(\d+)-trace\.csv$")


def source_files(src=SRC) -> list[dict]:
    """Every file of the three families: {family, number, path}."""
    out = []
    for p in sorted(Path(src).iterdir()):
        m = PAT.match(p.name)
        if m:
            out.append({"family": m.group(1), "number": int(m.group(2)), "path": p})
    return out


def order_key(family, number, salt=SALT) -> str:
    return hashlib.sha256(f"{salt}{family}{int(number)}".encode()).hexdigest()


def trace_name(family, number) -> str:
    return f"sg_{family.replace('-', '')}_{int(number)}"


def series_id(family, number) -> int:
    return ID_BASE * (FAMILIES.index(family) + 1) + int(number)


def _stamps(path) -> np.ndarray:
    t = pd.read_csv(path, header=None, usecols=[0])[0].to_numpy(np.int64)
    assert (
        len(t) and t[0] == 0 and (np.diff(t) > 0).all() and (t % STEP_S == 0).all()
    ), path
    return t // STEP_S


def read_values(path, until=None) -> tuple[np.ndarray, int]:
    """Column 2 on the regular 10-minute grid (NaN for a missing row or an empty field) and the number of steps n. With
    `until`, only rows whose step is below `until` are parsed; the rest of the grid is NaN.
    """
    pos = _stamps(path)
    n = int(pos[-1]) + 1
    k = len(pos) if until is None else int(np.searchsorted(pos, until))
    x = np.full(n, np.nan)
    if k:
        v = pd.read_csv(path, header=None, usecols=[1], nrows=k)[1]
        x[pos[:k]] = pd.to_numeric(v, errors="coerce").to_numpy(np.float64)
    return x, n


def screen(x_tv, parts) -> dict:
    """(a), (b) on train and val-A (x_tv: the first tv_end steps)."""
    tr = x_tv[slice(*parts["train"])]
    return {
        "miss": float(np.mean(~np.isfinite(x_tv))),
        "zero": float(np.mean(x_tv == 0)),
        "median_train": float(np.nanmedian(tr))
        if np.isfinite(tr).any()
        else float("nan"),
    }


def draw(src=SRC) -> dict:
    """A2 in the registered order (module docstring). Returns counts, records of the accepted series and reasons."""
    files = source_files(src)
    assert files, f"no file of {FAMILIES} in {src}"
    rec, n_steps = {}, set()
    for f in files:
        pos = _stamps(f["path"])
        n_steps.add(int(pos[-1]) + 1)
    assert len(n_steps) == 1, f"files differ in length: {sorted(n_steps)}"
    n = n_steps.pop()
    parts = L.make_parts(n)
    end = BP.tv_end(parts)
    for f in files:
        x, _ = read_values(f["path"], until=end)
        key = (f["family"], f["number"])
        rec[key] = {**f, "x": x[:end], **screen(x[:end], parts)}
    order = sorted(rec, key=lambda k: order_key(*k))
    counts = []

    def count(label, keys):
        c = Counter(k[0] for k in keys)
        counts.append(
            {
                "rule": label,
                "pass": len(keys),
                "per_family": {fa: c.get(fa, 0) for fa in FAMILIES},
            }
        )

    count("files of the language families", order)
    reason = {}
    cand = []
    for k in order:
        r = rec[k]
        if not (r["miss"] <= MISS_MAX and r["zero"] <= ZERO_MAX):
            reason[k] = "missing_or_zero_share"
        elif not (np.isfinite(r["median_train"]) and r["median_train"] > 0):
            reason[k] = "median_train_not_positive"
        else:
            cand.append(k)
    count(
        "missing share <= 0.05 and zero share <= 0.05 (train + val-A)",
        [k for k in order if reason.get(k) != "missing_or_zero_share"],
    )
    count("median of train > 0", cand)
    TV = (
        np.stack([BP.flag_train_outliers(rec[k]["x"], parts) for k in cand], axis=1)
        if cand
        else np.zeros((end, 0))
    )
    CC = BP.corr_pairwise(TV, TV) if cand else np.zeros((0, 0))
    pos = {k: i for i, k in enumerate(cand)}
    acc, per_fam, r_before = [], Counter(), {}
    for k in cand:
        r = [CC[pos[k], pos[a]] for a in acc]
        r_before[k] = float(max(r, default=0.0))
        if r_before[k] >= R_MAX:
            reason[k] = "near_copy_accepted"
        elif per_fam[k[0]] >= CAP:
            reason[k] = "family_cap"
        else:
            reason[k] = "accepted"
            acc.append(k)
            per_fam[k[0]] += 1
    count(
        "near-copy screen: every already accepted series r < 0.95",
        [k for k in cand if reason[k] != "near_copy_accepted"],
    )
    count(f"at most {CAP} per family", acc)
    selected = [
        {
            "id": series_id(*k),
            "trace": trace_name(*k),
            "family": k[0],
            "file_number": k[1],
            "file": rec[k]["path"].name,
            "order_sha256": order_key(*k),
            "miss_train_vala": rec[k]["miss"],
            "zero_train_vala": rec[k]["zero"],
            "r_accepted_before_max": r_before[k],
        }
        for k in acc
    ]
    return {
        "n_steps": n,
        "parts": {p: list(v) for p, v in parts.items()},
        "counts": counts,
        "selected": selected,
        "reason": {f"{k[0]}/{k[1]}": v for k, v in sorted(reason.items())},
        "files": files,
    }


def pool_json(d, src=SRC) -> dict:
    """The pool file (no time-dependent field, so an identical draw gives an identical file)."""
    sel = d["selected"]
    sums = {}
    sf = Path(src) / "SHA256SUMS"
    if sf.exists():
        for ln in sf.read_text().splitlines():
            if ln.strip():
                h, name = ln.split(maxsplit=1)
                sums[name.strip()] = h
    shas = {f["path"].name: L.sha256_file(f["path"]) for f in d["files"]}
    for s in sel:
        s["sha256"] = shas[s["file"]]
    n_sel = len(sel)
    return {
        "registration": "DEVIATIONS_REV1.md A2 (held-out round R); REPAIR_PREREG_REV1.md 3.2, 5.1",
        "source_dir": str(Path(src).relative_to(L.Z))
        if Path(src).is_relative_to(L.Z)
        else str(src),
        "salt": SALT,
        "order": "ascending sha256(salt + family + file number)",
        "families": list(FAMILIES),
        "rules": {
            "missing_max": MISS_MAX,
            "zero_max": ZERO_MAX,
            "median_train_gt": 0,
            "near_copy_r": R_MAX,
            "near_copy_against": "every already accepted series, train and val-A, 3.2 train outlier rule first",
        },
        "caps": {"per_family": CAP},
        "min_pool": MIN_POOL,
        "read": f"time stamps of every row; values of the first {d['parts']['vala'][1]} of {d['n_steps']} steps only (train and val-A)",
        "step_seconds": STEP_S,
        "n_steps": d["n_steps"],
        "parts": d["parts"],
        "series_id_rule": f"{ID_BASE} * (family index + 1) + file number, family index in the order of 'families'",
        "index_start": START,
        "counts_per_rule": d["counts"],
        "n_selected": n_sel,
        "selected_per_family": dict(Counter(s["family"] for s in sel)),
        "round_runs": n_sel >= MIN_POOL,
        "round_runs_rule": f"if fewer than {MIN_POOL} pass in total the round is not run and the evaluation stays descriptive (A2)",
        "series": sel,
        "screened_reason": d["reason"],
        "inputs_sha256": shas,
        "inputs_match_SHA256SUMS": {k: sums.get(k) == v for k, v in shas.items()}
        if sums
        else None,
    }


def write_pool(pool: dict, path=POOL_R_FILE) -> bool:
    """Writes the pool file; refuses (SystemExit) if a different one exists. Returns True if written, False if equal."""
    text = json.dumps(pool, indent=1, default=float) + "\n"
    p = Path(path)
    if p.exists():
        if p.read_text() != text:
            raise SystemExit(
                f"the draw differs from the existing {p.name}; refusing to overwrite"
            )
        return False
    p.write_text(text)
    return True


def load_pool_series(sid, pool_file=None, until=None) -> pd.Series:
    """Raw 10-minute series of one pool member (no outlier rule, no filling; the stage applies 3.2), on the regular grid
    with a DatetimeIndex at frequency 10min from START. Refuses an id that is not in the pool file or a file whose
    sha256 differs from the one recorded there. `until`: parse values only below that step (NaN after), for the smoke run.
    """
    pool = json.loads(Path(pool_file or POOL_R_FILE).read_text())
    rec = {int(s["id"]): s for s in pool["series"]}
    sid = int(sid)
    assert sid in rec, f"{sid} is not in the pool of round R"
    p = (
        L.Z / pool["source_dir"] / rec[sid]["file"]
    )  # an absolute source_dir (tests) stays absolute
    assert L.sha256_file(p) == rec[sid]["sha256"], f"{p} differs from the pool file"
    x, n = read_values(p, until=until)
    assert n == pool["n_steps"]
    idx = pd.date_range(
        pool.get("index_start", START), periods=n, freq=f"{STEP_S // 60}min"
    )
    return pd.Series(x, index=idx, name=rec[sid]["trace"])


def main(argv=None) -> int:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)
    L.require_stage("pool")
    d = draw()
    pool = pool_json(d)
    wrote = write_pool(pool)
    L.progress(
        f"build_pool_r: {pool['n_selected']} series {pool['selected_per_family']}, round_runs {pool['round_runs']}; "
        f"{POOL_R_FILE.name} {'written' if wrote else 'unchanged (identical draw)'}"
    )
    print(
        json.dumps(
            {
                k: pool[k]
                for k in (
                    "counts_per_rule",
                    "n_selected",
                    "selected_per_family",
                    "round_runs",
                )
            },
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
