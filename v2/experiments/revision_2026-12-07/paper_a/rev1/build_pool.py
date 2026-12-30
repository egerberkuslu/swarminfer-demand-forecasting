"""Pool of stage C1 (REPAIR_PREREG_REV1.md sections 2, 3.2, 3.3, 5.1 and gate 4 of section 7; DEVIATIONS_REV1.md D2, C3, C11).

  REV1_STAGE=pool Z/.tsfm-venv/bin/python build_pool.py --counts-only
      applies the rules of 5.1 in the registered order and writes only out/c1/pool_counts.json (counts per rule, allocation
      over institutions and subnets, the use union against the 5,723 of the data map, the text check of the would-be pool).
  REV1_STAGE=pool Z/.tsfm-venv/bin/python build_pool.py
      the same draw, then out/c1/pool_manifest.json, out/c1/unused_check.json, the raw re-read of the selected ids from the
      11 GB archive into out/c1/raw/<id>.parquet (D2; an id that cannot be re-read is removed, logged and not replaced), and
      pool_rev1.json (C11).

Rules of 5.1, in the registered order (every statistic on train and val-A hours only, D2: on the admissible cache):
  candidates = admissible IP series (the round-10 cache) that are in no use list, ordered by sha256("REV1-2026-12-07" + id);
  (a) missing share <= 0.05 and zero share <= 0.05 on train and val-A hours; (b) median of train > 0;
  (c) at least 690 stride-1 test windows at h = 6 under the part rule of 3.2 and the 512-point rule of 3.3, counted from the
      time stamps and the missingness pattern only (no value of val-B or test is read);
  (d) near-copy screen r < 0.95 on train and val-A hours against the parent institution, every reserved series and every
      series already accepted; (e) at most 15 per institution and 5 per subnet; all that pass are taken; if fewer than 40
      pass, the draw is repeated with caps 20 and 6.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rev1_lib as L  # noqa: E402

Z = L.Z
FC = Z / "experiments" / "repair_2026-10-12" / "fresh_cells"
RESERVED = FC / "reserved_series.json"
SCAN_INFO = Z / "experiments" / "repair_2026-10-12" / "round10" / "scan10_info.json"
EXTRA = Z / "data" / "raw" / "cesnet_ts24_extra"
REL = EXTRA / "ids_relationship.csv"
ARCHIVE = EXTRA / "ip_full_head" / "ip_full_head_11000000000.tar.gz"
TIMES = Z / "data" / "raw" / "cesnet" / "times.tar.gz"
INST_CACHE = FC / "cache" / "cesnet_institutions_hourly.parquet"
SUB_CACHE = FC / "cache" / "cesnet_subnets_hourly.parquet"
SAMPLE_CACHE = FC / "cache" / "cesnet_ips_hourly.parquet"
THESIS = Path("/home/ege/Desktop/doktora-tez-denemeler")
PAPERS = Path("/home/ege/papers")
WALK_TOPS = (Z, THESIS, PAPERS)

OUT_C1 = L.OUT / "c1"
COUNTS_FILE = OUT_C1 / "pool_counts.json"
MANIFEST_FILE = OUT_C1 / "pool_manifest.json"
UNUSED_FILE = OUT_C1 / "unused_check.json"
RAW_DIR = OUT_C1 / "raw"

SALT = "REV1-2026-12-07"
H, NEED_CTX, MIN_WIN = 6, 512, 690
MISS_MAX, ZERO_MAX, R_MAX = 0.05, 0.05, 0.95
CAPS, CAPS_FALLBACK, MIN_POOL = (15, 5), (20, 6), 40
MIN_COMMON = 100  # a correlation over fewer common points counts as 0 (as round10/build_pool10.corr)
DATA_MAP_UNUSED = 5723
PREFIX = "ip_addresses_full/agg_1_hour/"
PAT = re.compile(r"cesnet_ipf?(\d+)(?!\d)")
SKIP_DIRS = {".git", "node_modules", "__pycache__"}
TEXT_EXT = ("json", "csv", "md", "txt", "tex", "py", "log", "yaml", "yml")


# ------------------------------------------------------------------------------------------------------------------------- order and parts


def hash_order(ids, salt=SALT) -> list[int]:
    """5.1: ascending sha256(salt + decimal id)."""
    return sorted(
        (int(i) for i in ids),
        key=lambda i: hashlib.sha256(f"{salt}{i}".encode()).hexdigest(),
    )


def tv_end(parts) -> int:
    """5.1: end of the train and val-A hours."""
    assert parts["vala"][0] == parts["train"][1]
    return parts["vala"][1]


def screen_stats(col, parts) -> dict:
    """5.1 (a), (b), (c) for one series of the cache. Values are read on train and val-A hours only; the window count of (c)
    uses only the positions of the missing hours (3.2 part rule, 3.3 rule of 512 gap-free past points, stride 1, h = 6).
    """
    x = np.asarray(col, np.float64)
    assert x.ndim == 1 and len(x) == parts["test"][1]
    tv = x[: tv_end(parts)]
    tr = x[slice(*parts["train"])]
    pattern = np.where(np.isfinite(x), 0.0, np.nan)
    n_test = len(L.window_ends(parts, "test", H, NEED_CTX, 1, series=pattern))
    return {
        "miss": float(np.mean(~np.isfinite(tv))),
        "zero": float(np.mean(tv == 0)),
        "median_train": (
            float(np.nanmedian(tr)) if np.isfinite(tr).any() else float("nan")
        ),
        "n_test_windows_h6": int(n_test),
    }


def passes(stats, rule) -> bool:
    """5.1 (a) to (c), one rule at a time in the registered order."""
    return {
        "missing_zero": stats["miss"] <= MISS_MAX and stats["zero"] <= ZERO_MAX,
        "median_train": np.isfinite(stats["median_train"])
        and stats["median_train"] > 0,
        "test_windows": stats["n_test_windows_h6"] >= MIN_WIN,
    }[rule]


def flag_train_outliers(x, parts) -> np.ndarray:
    """3.2 outlier rule for a reference series of the near-copy screen (parent institution, reserved subnet, institution or
    IP-sample series): values above 100 x the median of the train hours become NaN. Input: train and val-A hours.
    """
    x = np.array(x, np.float64)
    med = np.nanmedian(x[slice(*parts["train"])])
    if np.isfinite(med) and med > 0:
        x[x > L.OUTLIER_FACTOR * med] = np.nan
    return x


# ----------------------------------------------------------------------------------------------------------------------------- correlation


def _standardise(A) -> np.ndarray:
    A = np.asarray(A, np.float64)
    if A.ndim == 1:
        A = A[:, None]
    mu = np.nanmean(np.where(np.isfinite(A), A, np.nan), axis=0)
    sd = np.nanstd(A, axis=0)
    sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
    return (A - mu) / sd


def corr_pairwise(A, B) -> np.ndarray:
    """5.1 (d): Pearson correlation of every column of A (T x a) with every column of B (T x b) over the hours where both are
    observed (pairwise complete); 0 where fewer than 100 common hours or a constant column on them (round 10 convention).
    """
    A, B = _standardise(A), _standardise(B)
    assert A.shape[0] == B.shape[0]
    MA, MB = np.isfinite(A).astype(np.float64), np.isfinite(B).astype(np.float64)
    A0, B0 = np.where(MA > 0, A, 0.0), np.where(MB > 0, B, 0.0)
    n = MA.T @ MB
    sa, sb = A0.T @ MB, MA.T @ B0
    cov = n * (A0.T @ B0) - sa * sb
    va = n * ((A0**2).T @ MB) - sa**2
    vb = n * (MA.T @ B0**2) - sb**2
    with np.errstate(invalid="ignore", divide="ignore"):
        r = cov / np.sqrt(va * vb)
    bad = (
        (n < MIN_COMMON)
        | (va <= 1e-9 * n**2)
        | (vb <= 1e-9 * n**2)
        | ~np.isfinite(r)
    )
    r[bad] = 0.0
    return r


def max_corr_blocked(A, B, block=1000) -> tuple[np.ndarray, np.ndarray]:
    """Row-wise max over the columns of B and its argmax, in blocks of columns of A (memory)."""
    out, arg = np.empty(A.shape[1]), np.zeros(A.shape[1], np.int64)
    if B.shape[1] == 0:
        out[:] = 0.0
        return out, arg
    for i in range(0, A.shape[1], block):
        r = corr_pairwise(A[:, i : i + block], B)
        arg[i : i + block] = r.argmax(1)
        out[i : i + block] = r.max(1)
    return out, arg


# --------------------------------------------------------------------------------------------------------------------------------- draw


def select(order, parent_r, reserved_r, cc, inst, sub, caps) -> tuple[list, dict]:
    """5.1 (d) and (e): walk the survivors of (a) to (c) in hash order; reject a near-copy of the parent institution, of a
    reserved series or of an already accepted series (r >= 0.95), then apply the caps per institution and per subnet; accept
    the rest. order: ids; parent_r, reserved_r: {id: r}; cc: {(id, id2): r} or a callable; inst, sub: {id: group}.
    Returns the accepted ids in order and {id: reason}."""
    ci, cs = caps
    get = cc if callable(cc) else (lambda a, b: cc[(a, b)])
    acc, reason, n_i, n_s = [], {}, Counter(), Counter()
    for sid in order:
        if np.isfinite(parent_r[sid]) and parent_r[sid] >= R_MAX:
            reason[sid] = "near_copy_parent"
        elif reserved_r[sid] >= R_MAX:
            reason[sid] = "near_copy_reserved"
        elif any(get(sid, a) >= R_MAX for a in acc):
            reason[sid] = "near_copy_accepted"
        elif n_i[inst[sid]] >= ci:
            reason[sid] = "institution_cap"
        elif n_s[sub[sid]] >= cs:
            reason[sid] = "subnet_cap"
        else:
            reason[sid] = "accepted"
            acc.append(sid)
            n_i[inst[sid]] += 1
            n_s[sub[sid]] += 1
    assert max(n_i.values(), default=0) <= ci and max(n_s.values(), default=0) <= cs
    return acc, reason


# ---------------------------------------------------------------------------------------------------------------------------- use lists


def _walk_json(x, key=None, out=None):
    """(key, leaf) pairs of a JSON document (key = name of the nearest enclosing dict entry)."""
    out = [] if out is None else out
    if isinstance(x, dict):
        for k, v in x.items():
            _walk_json(v, k, out)
    elif isinstance(x, list):
        for v in x:
            _walk_json(v, key, out)
    else:
        out.append((key, x))
    return out


def ids_of_file(p) -> set[int]:
    """IP ids marked as used by one use-list file. A manifest that lists every screened id with a reason counts only its
    accepted series (acc_series), as in eqfm2/build_pool_eqfm2.ids_in_text; any other file counts every cesnet_ip<id> or
    cesnet_ipf<id> name in its text, plus the integer ids of the structured lists (accepted_ids, members, entries[].id of
    cesnet_ip entries, and ids of the POOL_*_IDS files)."""
    p = Path(p)
    text = p.read_text(errors="ignore")
    try:
        d = json.loads(text)
    except ValueError:
        d = None
    if isinstance(d, dict) and "acc_series" in d:
        return {
            int(m.group(1)) for n in d["acc_series"] for m in [PAT.fullmatch(n)] if m
        }
    ids = {int(m.group(1)) for m in PAT.finditer(text)}
    if d is None:
        return ids
    for k, v in _walk_json(d):
        if k in ("accepted_ids", "members") and isinstance(v, int):
            ids.add(v)
        if k == "ids" and isinstance(v, int) and p.name.startswith("POOL_"):
            ids.add(v)

    def entries(x):
        if isinstance(x, dict):
            for k, v in x.items():
                if k == "entries" and isinstance(v, list):
                    for e in v:
                        if (
                            isinstance(e, dict)
                            and str(e.get("name", "")).startswith("cesnet_ip")
                            and "id" in e
                        ):
                            ids.add(int(e["id"]))
                entries(v)
        elif isinstance(x, list):
            for v in x:
                entries(v)

    entries(d)
    return ids


def _walk(top):
    for dp, dns, fns in os.walk(top):
        dns[:] = [
            d
            for d in dns
            if d not in SKIP_DIRS and "venv" not in d and Path(dp, d) != HERE
        ]
        yield dp, dns, fns


def is_use_list(name) -> bool:
    """Use-list files of the data map, section 2: reserved_series.json and every reservation block, partition_F.json, the
    pool files (pool*.json, among them every round's pool*_manifest.json and the F+G pool_f*.json), the POOL_*.json id files
    of both papers, and the F+G used-id lists."""
    return name.endswith(".json") and (
        name.startswith(("pool", "POOL_", "reserved", "used_ids"))
        or name == "partition_F.json"
    )


def scan_tops(tops=WALK_TOPS) -> tuple[list[Path], dict]:
    """One walk of the repositories (Z, the thesis, ~/papers; .git, virtual environments and this folder skipped): the use-list
    files under Z and every file or folder name containing cesnet_ip<id> or cesnet_ipf<id> (a built series, a forecast file).
    """
    files, names = [], {}
    for top in tops:
        if not Path(top).exists():
            continue
        for dp, dns, fns in _walk(top):
            for x in dns + fns:
                for m in PAT.finditer(x):
                    names.setdefault(int(m.group(1)), str(Path(dp, x)))
            if str(dp).startswith(str(Z)):
                files += [Path(dp, f) for f in fns if is_use_list(f)]
    return sorted(files), names


def reserved_series(path=RESERVED) -> dict[str, set[int]]:
    """Series named in reserved_series.json, by level: ip (cesnet_ip / cesnet_ipf names), sub, inst (cesnet_inst names and the
    bare institution ids of the CESNET lists of round 3 to 5)."""
    out = {"ip": set(), "sub": set(), "inst": set()}
    for k, v in _walk_json(json.loads(Path(path).read_text())):
        if not isinstance(v, str):
            continue
        for pre, lev in (("cesnet_inst", "inst"), ("cesnet_sub", "sub")):
            m = re.fullmatch(pre + r"(\d+)", v)
            if m:
                out[lev].add(int(m.group(1)))
        m = re.fullmatch(r"cesnet_ipf?(\d+)", v)
        if m:
            out["ip"].add(int(m.group(1)))
        if k == "cesnet" and v.isdigit():
            out["inst"].add(int(v))
    return out


def use_union() -> dict:
    """5.1 candidates: union of every use list of the data map (section 2 of scout_data_pools.md), recomputed: the use-list
    files, the name walk, and the 1,000 ids of the IP sample."""
    files, walk = scan_tops()
    per = {str(f): ids_of_file(f) for f in files}
    per["name walk (Z, thesis, ~/papers)"] = set(walk)
    per["ip sample (1,000 ids)"] = {
        int(c) for c in pd.read_parquet(SAMPLE_CACHE).columns
    }
    used = set().union(*per.values())
    return {"used": used, "per_source": per, "files": files, "walk": walk}


# ---------------------------------------------------------------------------------------------------------------------------- the draw


def load_inputs() -> dict:
    """Admissible cache (checked against the round-10 scan), relationship file, calendar and parts."""
    info = json.loads(SCAN_INFO.read_text())
    assert (
        L.sha256_file(L.IP_CACHE) == info["cache_sha256"]
    ), "admissible cache changed since the round-10 scan"
    cache = pd.read_parquet(L.IP_CACHE)
    if "timestamp" in cache.columns:
        cache = cache.set_index("timestamp")
    assert cache.index.is_monotonic_increasing and len(cache) == len(
        pd.date_range(cache.index[0], cache.index[-1], freq="1h")
    ), "cache is not a regular hourly grid"
    parts = L.make_parts(len(cache))
    rel = pd.read_csv(REL)
    assert rel.id_ip.is_unique
    return {
        "cache": cache,
        "parts": parts,
        "ip2inst": dict(zip(rel.id_ip.astype(int), rel.id_institution.astype(int))),
        "ip2sub": dict(
            zip(rel.id_ip.astype(int), rel.id_institution_subnet.astype(int))
        ),
        "scan_info": info,
    }


def reference_matrix(cache, parts, ids_by_level) -> tuple[np.ndarray, list[str]]:
    """Train and val-A hours of the reserved series that have values on disk (IP-full from the admissible cache as stored;
    IP sample, subnets and institutions from their caches with the 3.2 train-median outlier rule).
    """
    end, cols, names = tv_end(parts), [], []
    have = set(map(int, cache.columns))
    ipf = sorted(ids_by_level["ip"] & have)
    if ipf:
        cols.append(cache[[str(i) for i in ipf]].iloc[:end].to_numpy(np.float64))
        names += [f"ip{i}" for i in ipf]
    for lev, path, ids in (
        ("ip", SAMPLE_CACHE, ids_by_level["ip"] - have),
        ("sub", SUB_CACHE, ids_by_level["sub"]),
        ("inst", INST_CACHE, ids_by_level["inst"]),
    ):
        df = pd.read_parquet(path).reindex(cache.index)
        df.columns = df.columns.astype(int)
        for i in sorted(ids & set(df.columns)):
            cols.append(flag_train_outliers(df[i].to_numpy()[:end], parts)[:, None])
            names.append(f"{lev}{i}")
    return (np.hstack(cols) if cols else np.empty((end, 0))), names


def draw(inp, uu, raise_caps=False) -> dict:
    """5.1 in the registered order. Returns counts, the accepted ids and their records."""
    cache, parts = inp["cache"], inp["parts"]
    end = tv_end(parts)
    adm = [int(c) for c in cache.columns]
    used = uu["used"]
    counts = [("admissible (round-10 cache)", len(adm))]
    cand = [i for i in hash_order(adm) if i not in used]
    counts.append(("in no use list", len(cand)))
    norel = [i for i in cand if i not in inp["ip2inst"]]
    cand = [i for i in cand if i in inp["ip2inst"]]
    counts.append(("with a relationship record (institution, subnet)", len(cand)))
    stats = {i: screen_stats(cache[str(i)].to_numpy(), parts) for i in cand}
    for rule, label in (
        (
            "missing_zero",
            "missing share <= 0.05 and zero share <= 0.05 (train + val-A)",
        ),
        ("median_train", "median of train > 0"),
        (
            "test_windows",
            ">= 690 test windows at h = 6 (3.2, 3.3; time stamps and missingness only)",
        ),
    ):
        cand = [i for i in cand if passes(stats[i], rule)]
        counts.append((label, len(cand)))
    TV = cache[[str(i) for i in cand]].iloc[:end].to_numpy(np.float64)
    inst = {i: inp["ip2inst"][i] for i in cand}
    sub = {i: inp["ip2sub"][i] for i in cand}
    # parent institution (3.2 train-median outlier rule on its train hours)
    idf = pd.read_parquet(INST_CACHE).reindex(cache.index)
    idf.columns = idf.columns.astype(int)
    parent_r = {}
    for k, i in enumerate(cand):
        if inst[i] in idf.columns:
            par = flag_train_outliers(idf[inst[i]].to_numpy()[:end], parts)
            parent_r[i] = float(corr_pairwise(TV[:, k], par)[0, 0])
        else:
            parent_r[i] = float("nan")
    res = reserved_series()
    REF, ref_names = reference_matrix(cache, parts, res)
    rmax, rarg = max_corr_blocked(TV, REF)
    reserved_r = {i: float(rmax[k]) for k, i in enumerate(cand)}
    reserved_with = {
        i: (ref_names[rarg[k]] if ref_names else None) for k, i in enumerate(cand)
    }
    CC = corr_pairwise(TV, TV)
    pos = {i: k for k, i in enumerate(cand)}
    ccf = lambda a, b: CC[pos[a], pos[b]]
    caps = CAPS
    acc, reason = select(cand, parent_r, reserved_r, ccf, inst, sub, caps)
    first = {"caps": list(caps), "accepted": len(acc)}
    if (
        len(acc) < MIN_POOL or raise_caps
    ):  # 5.1 (fewer than 40 pass) or 5.8 (power flag at valb, D16)
        caps = CAPS_FALLBACK
        acc, reason = select(cand, parent_r, reserved_r, ccf, inst, sub, caps)
    # sequential counts of (d) and (e) in the registered order
    rc = Counter(reason.values())
    left = len(cand)
    for r, label in (
        ("near_copy_parent", "near-copy screen: parent institution r < 0.95"),
        ("near_copy_reserved", "near-copy screen: every reserved series r < 0.95"),
        (
            "near_copy_accepted",
            "near-copy screen: every already accepted series r < 0.95",
        ),
        ("institution_cap", f"institution cap {caps[0]}"),
        ("subnet_cap", f"subnet cap {caps[1]}"),
    ):
        left -= rc.get(r, 0)
        counts.append((label, left))
    assert left == len(acc)
    # diagnostic of the reading of "reserved": the accepted series against every used series with values on disk
    broad = {
        "ip": used | {int(c) for c in pd.read_parquet(SAMPLE_CACHE).columns},
        "sub": set(pd.read_parquet(SUB_CACHE).columns.astype(int)),
        "inst": set(pd.read_parquet(INST_CACHE).columns.astype(int)),
    }
    BR, br_names = reference_matrix(cache, parts, broad)
    bmax, barg = (
        max_corr_blocked(TV[:, [pos[i] for i in acc]], BR) if acc else (np.empty(0), [])
    )
    records = []
    for k, i in enumerate(acc):
        others = [CC[pos[i], pos[j]] for j in acc[:k]]
        records.append(
            {
                "id": i,
                "institution": inst[i],
                "subnet": sub[i],
                **{k2: v for k2, v in stats[i].items() if k2 != "median_train"},
                "r_parent": parent_r[i],
                "r_reserved_max": reserved_r[i],
                "r_reserved_max_with": reserved_with[i],
                "r_accepted_before_max": float(max(others, default=0.0)),
                "r_all_used_max": float(bmax[k]),
                "r_all_used_max_with": br_names[barg[k]] if br_names else None,
            }
        )
    avail = Counter(inst[i] for i in cand)
    return {
        "counts": counts,
        "caps": list(caps),
        "first_caps_result": first,
        "fallback_used": caps == CAPS_FALLBACK,
        "accepted": acc,
        "records": records,
        "reason": {**{i: "no_relationship_record" for i in norel}, **reason},
        "after_rules_a_to_c_per_institution": dict(sorted(avail.items())),
        "parent_missing": int(sum(1 for i in cand if not np.isfinite(parent_r[i]))),
        "reference_series": {
            "reserved_literal": len(ref_names),
            "all_used_diagnostic": len(br_names),
        },
        "accepted_failing_all_used_screen": [
            r["id"] for r in records if r["r_all_used_max"] >= R_MAX
        ],
        "n_cand_after_c": len(cand),
    }


def union_report(uu, adm) -> dict:
    """The recomputed use union against the 5,723 of the data map, with the admissible ids that a single source marks."""
    adm = set(adm)
    per = {k: v & adm for k, v in uu["per_source"].items()}
    used = uu["used"] & adm
    cnt = Counter(i for v in per.values() for i in v)
    sole = {k: len([i for i in v if cnt[i] == 1]) for k, v in per.items()}
    return {
        "use_list_files": len(uu["files"]),
        "ids_marked_used_any_level": len(uu["used"]),
        "admissible_marked_used": len(used),
        "admissible_unused": len(adm) - len(used),
        "data_map_unused": DATA_MAP_UNUSED,
        "difference_vs_data_map": len(adm) - len(used) - DATA_MAP_UNUSED,
        "admissible_marked_per_source": {k: len(v) for k, v in per.items() if v},
        "admissible_marked_only_by_this_source": {k: v for k, v in sole.items() if v},
    }


# ------------------------------------------------------------------------------------------------------------------------- unused check


def text_hits(ids, tops=WALK_TOPS) -> dict:
    """Every text file of the repositories (Z, thesis, ~/papers; this folder excluded) that names one of the ids as
    cesnet_ip<id> or cesnet_ipf<id>. A manifest with acc_series counts only if an id is accepted in it (screening lists name
    every admissible id with a reason)."""
    ids = sorted(set(ids))
    if not ids:
        return {}
    pat = r"cesnet_ipf?(" + "|".join(map(str, ids)) + r")([^0-9]|$)"
    rx = re.compile(pat)
    hits = {}
    for top in tops:
        if not Path(top).exists():
            continue
        cmd = [
            "grep",
            "-rlE",
            "--exclude-dir=.git",
            "--exclude-dir=*venv*",
            "--exclude-dir=node_modules",
        ]
        cmd += [f"--include=*.{e}" for e in TEXT_EXT] + [pat, str(top)]
        for f in subprocess.run(cmd, capture_output=True, text=True).stdout.split("\n"):
            if not f:
                continue
            p = Path(f)
            if HERE == p.parent or HERE in p.parents:
                continue
            try:
                d = json.loads(p.read_text()) if p.suffix == ".json" else None
            except ValueError:
                d = None
            if isinstance(d, dict) and "acc_series" in d:
                got = {
                    int(m.group(1))
                    for n in d["acc_series"]
                    for m in [PAT.fullmatch(n)]
                    if m
                } & set(ids)
            else:
                got = {
                    int(m.group(1)) for m in rx.finditer(p.read_text(errors="ignore"))
                }
            if got:
                hits[str(p)] = sorted(got)
    return hits


def unused_check(acc, uu) -> dict:
    """Section 5.1 / gate 4: for every selected id, the proof that it is in no use list (membership in every source of the
    union, the name walk, the text search)."""
    hits = text_hits(acc)
    per_id = {}
    for i in acc:
        per_id[str(i)] = {
            "in_use_union": i in uu["used"],
            "sources_marking_it": [k for k, v in uu["per_source"].items() if i in v],
            "name_walk_path": uu["walk"].get(i),
            "text_files_naming_it": [f for f, v in hits.items() if i in v],
        }
    clean = all(
        not v["in_use_union"]
        and not v["sources_marking_it"]
        and not v["name_walk_path"]
        and not v["text_files_naming_it"]
        for v in per_id.values()
    )
    return {
        "n_series": len(acc),
        "sources_checked": len(uu["per_source"]),
        "source_files_sha256": {str(f): L.sha256_file(f) for f in uu["files"]},
        "text_search_tops": [str(t) for t in WALK_TOPS],
        "per_id": per_id,
        "clean": clean,
    }


# ------------------------------------------------------------------------------------------------------------------------------ raw re-read


class _HashingReader:
    """File object that feeds every byte read into a sha256 (the archive is hashed in the same pass)."""

    def __init__(self, fh):
        self.fh, self.h, self.n = fh, hashlib.sha256(), 0

    def read(self, size=-1):
        b = self.fh.read(size)
        self.h.update(b)
        self.n += len(b)
        return b

    def finish(self):
        for b in iter(lambda: self.read(1 << 24), b""):
            pass
        return self.h.hexdigest()


def times_map(path=None) -> pd.Series:
    """id_time -> UTC hour without zone, as round7/build_pool7.times_map (the calendar of the scan)."""
    with tarfile.open(path or TIMES, "r:gz") as t:
        times = pd.read_csv(io.BytesIO(t.extractfile("times/times_1_hour.csv").read()))
    times["time"] = pd.to_datetime(times["time"], utc=True).dt.tz_convert(None)
    return times.set_index("id_time")["time"]


def parse_member(data: bytes, tmap, calendar) -> pd.Series:
    """D2: n_bytes at one hour of one IP, mapped to the calendar of the cache exactly as the round-10 scan did, but with NO
    outlier rule: NaN where the hour is absent from the archive."""
    df = pd.read_csv(io.BytesIO(data), usecols=["id_time", "n_bytes"])
    s = df.set_index("id_time")["n_bytes"].astype("float64")
    s.index = tmap.reindex(s.index).values
    s = s[~pd.isna(s.index)]
    s = s[~s.index.duplicated()]
    return s.reindex(calendar)


def reread_raw(ids, calendar, out_dir=RAW_DIR, archive=ARCHIVE) -> dict:
    """D2: one sequential pass over the tar.gz that extracts only the members agg_1_hour/<folder>/<id>.csv of the selected ids
    and writes out/c1/raw/<id>.parquet (column value, hourly index). The pass stops reading members when the hourly part ends
    and then only hashes the rest of the file. Returns the ids found, the ids not found, the seconds and the archive sha256.
    """
    want = set(map(int, ids))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmap, found, seen_hourly, ended = times_map(), {}, False, False
    t0 = time.time()
    with open(archive, "rb") as raw:
        fh = _HashingReader(raw)
        t = tarfile.open(fileobj=fh, mode="r|gz")
        try:
            for m in t:
                if m.name.startswith(PREFIX) and m.isfile() and m.name.endswith(".csv"):
                    seen_hourly = True
                    sid = int(Path(m.name).stem)
                    if sid in want:
                        s = parse_member(t.extractfile(m).read(), tmap, calendar)
                        p = out_dir / f"{sid}.parquet"
                        s.rename("value").to_frame().rename_axis(
                            "timestamp"
                        ).to_parquet(p)
                        found[sid] = {"member": m.name, "sha256": L.sha256_file(p)}
                elif seen_hourly and not m.name.startswith(PREFIX):
                    ended = True
                    break
        except (tarfile.ReadError, EOFError, OSError) as e:
            L.progress(f"build_pool: archive stream ended: {e!r}")
        t_members = time.time() - t0
        offset = fh.n
        sha = fh.finish()
    return {
        "found": found,
        "missing": sorted(want - set(found)),
        "hourly_part_ended": ended,
        "compressed_bytes_read_for_members": offset,
        "seconds_members": round(t_members, 1),
        "seconds_total_with_hash": round(time.time() - t0, 1),
        "archive_sha256": sha,
    }


def load_pool_series(series_id, pool_file=None, raw_dir=None) -> pd.Series:
    """Raw hourly n_bytes of one selected id of the C1 pool (D2): pandas Series on the hourly calendar of the cache, NaN where
    the hour is missing in the archive, no outlier rule and no filling (the stage applies rev1_lib.preprocess, 3.2 and C3).
    Refuses an id that is not in the pool file or whose file differs from the sha256 recorded there.
    """
    pool = json.loads(Path(pool_file or L.POOL_FILE).read_text())
    rec = {int(s["id"]): s for s in pool["series"]}
    sid = int(series_id)
    assert sid in rec, f"{sid} is not in the C1 pool"
    p = Path(raw_dir or RAW_DIR) / f"{sid}.parquet"
    assert L.sha256_file(p) == rec[sid]["raw_sha256"], f"{p} differs from the pool file"
    s = pd.read_parquet(p)["value"].astype(np.float64)
    n = len(s)
    s = s.asfreq("1h")
    assert len(s) == n, "raw series is not a regular hourly grid"
    return s.rename(str(sid))


# --------------------------------------------------------------------------------------------------------------------------------- main


def inputs_sha256(uu) -> dict:
    out = {
        str(p): L.sha256_file(p)
        for p in (
            L.IP_CACHE,
            REL,
            INST_CACHE,
            SUB_CACHE,
            SAMPLE_CACHE,
            RESERVED,
            SCAN_INFO,
        )
    }
    out["use_list_files"] = {str(f): L.sha256_file(f) for f in uu["files"]}
    return out


def _counts_json(d, ur, inp, uu, check=None) -> dict:
    acc = d["accepted"]
    return {
        "registration": "REPAIR_PREREG_REV1.md section 5.1 (D2: screens on the admissible cache)",
        "salt": SALT,
        "parts": {k: list(v) for k, v in inp["parts"].items()},
        "rules": {
            "missing_max": MISS_MAX,
            "zero_max": ZERO_MAX,
            "median_train_gt": 0,
            "min_test_windows_h6": MIN_WIN,
            "need_context": NEED_CTX,
            "near_copy_r": R_MAX,
            "caps": list(CAPS),
            "caps_if_fewer_than_40": list(CAPS_FALLBACK),
        },
        "use_union": ur,
        "counts_per_rule": [{"rule": r, "pass": n} for r, n in d["counts"]],
        "caps_used": d["caps"],
        "result_with_caps_15_5": d["first_caps_result"],
        "fallback_needed": d["fallback_used"],
        "n_selected": len(acc),
        "allocation_institution": dict(
            sorted(Counter(r["institution"] for r in d["records"]).items())
        ),
        "allocation_subnet": dict(
            sorted(Counter(r["subnet"] for r in d["records"]).items())
        ),
        "n_subnets": len({r["subnet"] for r in d["records"]}),
        "candidates_after_rules_a_to_c_per_institution": d[
            "after_rules_a_to_c_per_institution"
        ],
        "parent_series_missing_for": d["parent_missing"],
        "reference_series_of_near_copy_screen": d["reference_series"],
        "selected_failing_screen_against_all_used_series": len(
            d["accepted_failing_all_used_screen"]
        ),
        "unused_text_check": check,
        "inputs_sha256": inputs_sha256(uu),
    }


def main(counts_only: bool, raise_caps: bool = False):
    L.require_stage("pool")
    t0 = time.time()
    inp = load_inputs()
    uu = use_union()
    ur = union_report(uu, map(int, inp["cache"].columns))
    L.progress(
        f"build_pool: use union {ur['admissible_unused']} unused admissible (data map {DATA_MAP_UNUSED})"
    )
    d = draw(inp, uu, raise_caps)
    acc = d["accepted"]
    hits = text_hits(acc)
    check = {
        "clean": not hits,
        "files_naming_a_selected_id": {f: len(v) for f, v in hits.items()},
    }
    out = _counts_json(d, ur, inp, uu, check)
    out["seconds"] = round(time.time() - t0)
    OUT_C1.mkdir(parents=True, exist_ok=True)
    if counts_only:
        COUNTS_FILE.write_text(json.dumps(out, indent=1, default=float))
        show = {
            k: out[k]
            for k in (
                "counts_per_rule",
                "caps_used",
                "fallback_needed",
                "n_selected",
                "allocation_institution",
                "n_subnets",
                "unused_text_check",
            )
        }
        show["use_union"] = {
            k: ur[k]
            for k in ("admissible_unused", "data_map_unused", "difference_vs_data_map")
        }
        print(json.dumps(show, indent=1, default=float))
        L.progress(
            f"build_pool --counts-only: {len(acc)} series, caps {d['caps']}, written {COUNTS_FILE.name}"
        )
        return
    if L.POOL_FILE.exists():
        old = [s["id"] for s in json.loads(L.POOL_FILE.read_text())["selected"]]
        if (
            raise_caps
        ):  # 5.8: the larger pool keeps every series of the first draw, in the same order
            assert [
                i for i in acc if i in set(old)
            ] == old, "the draw with raised caps does not contain the existing pool; refusing to overwrite"
        else:
            assert (
                old == acc
            ), "the draw differs from the existing pool_rev1.json; refusing to overwrite"
    uc = unused_check(acc, uu)
    UNUSED_FILE.write_text(json.dumps(uc, indent=1))
    assert uc[
        "clean"
    ], f"a selected id is in a use list or named in a text file: see {UNUSED_FILE}"
    MANIFEST_FILE.write_text(
        json.dumps(
            {
                **out,
                "acc_series": [f"cesnet_ip{i}" for i in acc],
                "series": d["records"],
                "screened_reason_by_id": {str(k): v for k, v in d["reason"].items()},
            },
            indent=1,
            default=float,
        )
    )
    L.progress(
        f"build_pool: raw re-read of {len(acc)} ids from {ARCHIVE.name} (one pass)"
    )
    rr = reread_raw(acc, inp["cache"].index)
    assert (
        rr["archive_sha256"] == inp["scan_info"]["archive_sha256"]
    ), "archive differs from the round-10 scan"
    for i in rr["missing"]:
        L.progress(
            f"build_pool: id {i} cannot be re-read from the archive: removed, not replaced (D2)"
        )
    # consistency of the raw values with the cache on train and val-A hours only (where the cache holds a value)
    end = tv_end(inp["parts"])
    agree = {}
    for i in rr["found"]:
        raw = pd.read_parquet(RAW_DIR / f"{i}.parquet")["value"].to_numpy(np.float64)[
            :end
        ]
        c = inp["cache"][str(i)].to_numpy(np.float64)[:end]
        ok = np.isfinite(c)
        agree[i] = bool(
            np.all(np.isfinite(raw[ok]))
            and np.allclose(raw[ok], c[ok], rtol=1e-6, atol=0)
        )
    rec = {r["id"]: r for r in d["records"]}
    series = [
        {
            "id": i,
            "institution": rec[i]["institution"],
            "subnet": rec[i]["subnet"],
            "raw_sha256": rr["found"][i]["sha256"],
            "raw_matches_cache_train_vala": agree[i],
        }
        for i in acc
        if i in rr["found"]
    ]
    pool = {
        "registration": "REPAIR_PREREG_REV1.md section 5.1; DEVIATIONS_REV1.md D2, C11",
        "salt": SALT,
        "caps": d["caps"],
        "fallback_used": d["fallback_used"],
        "caps_raised_under_5_8": bool(raise_caps),
        "counts_per_rule": out["counts_per_rule"],
        "selected": [
            {"id": i, "institution": rec[i]["institution"], "subnet": rec[i]["subnet"]}
            for i in acc
        ],
        "series": series,
        "removed_unreadable": rr["missing"],
        "raw_reread": {k: v for k, v in rr.items() if k != "found"},
        "inputs_sha256": {**out["inputs_sha256"], str(ARCHIVE): rr["archive_sha256"]},
        "manifest_sha256": L.sha256_file(MANIFEST_FILE),
        "unused_check_sha256": L.sha256_file(UNUSED_FILE),
    }
    L.POOL_FILE.write_text(json.dumps(pool, indent=1, default=float))
    L.progress(
        f"build_pool: pool_rev1.json with {len(series)} series ({len(rr['missing'])} removed), raw pass {rr['seconds_members']} s, "
        f"hash to end {rr['seconds_total_with_hash']} s, raw = cache on train+val-A for {sum(agree.values())}/{len(agree)}"
    )
    print(
        json.dumps(
            {
                "n_series": len(series),
                "removed": rr["missing"],
                "raw_reread": pool["raw_reread"],
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--counts-only",
        action="store_true",
        help="counts and allocation only; writes no pool file",
    )
    ap.add_argument(
        "--raise-caps",
        action="store_true",
        help="5.8: caps 20 and 6 after the power flag of the val-B step (deviation D16); the existing pool must be contained",
    )
    a = ap.parse_args()
    main(a.counts_only, a.raise_caps)
