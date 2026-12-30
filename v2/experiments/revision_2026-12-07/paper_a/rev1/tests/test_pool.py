"""Tests of build_pool.py (REPAIR_PREREG_REV1.md section 5.1, DEVIATIONS_REV1.md D2) on synthetic data only.

Run: env -u PYTHONPATH PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 Z/.tsfm-venv/bin/python -m pytest R/tests/test_pool.py -q
"""

import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R))
import build_pool as B  # noqa: E402
import rev1_lib as L  # noqa: E402

N = 6718  # length of the CESNET calendar


def _ip(seed, n=N, gaps=()):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    x = 1e6 * (5 + np.sin(2 * np.pi * t / 24 + seed) + rng.normal(0, 0.5, n))
    for a, b in gaps:
        x[a:b] = np.nan
    return x


def test_order_is_registered_hash_order():
    ids = [10, 12, 13, 999, 4242, 1599216]
    want = sorted(
        ids,
        key=lambda i: hashlib.sha256(("REV1-2026-12-07" + str(i)).encode()).hexdigest(),
    )
    assert B.SALT == "REV1-2026-12-07"
    assert B.hash_order(ids) == want
    assert B.hash_order(list(reversed(ids))) == want
    assert B.hash_order(ids) != sorted(ids)


def test_screen_ignores_valb_and_test_values():
    parts = L.make_parts(N)
    x = _ip(1, gaps=[(100, 110), (5000, 5010)])
    x[200:230] = 0.0
    s0 = B.screen_stats(x, parts)
    y = x.copy()
    lo = parts["valb"][0]
    fin = np.isfinite(y[lo:])
    y[lo:][fin] = np.random.default_rng(7).normal(
        0, 1e9, fin.sum()
    )  # every val-B and test value changes, the pattern does not
    y[lo:][fin & (np.arange(N - lo) % 7 == 0)] = 0.0
    assert B.screen_stats(y, parts) == s0
    for rule in ("missing_zero", "median_train", "test_windows"):
        assert B.passes(B.screen_stats(y, parts), rule) == B.passes(s0, rule)
    assert s0["n_test_windows_h6"] == len(
        L.window_ends(parts, "test", 6, 512, 1, series=x)
    )
    # the window count does follow the missingness pattern of the test part
    z = x.copy()
    z[parts["test"][0] + 300 : parts["test"][0] + 340] = np.nan
    assert B.screen_stats(z, parts)["n_test_windows_h6"] < s0["n_test_windows_h6"]


def test_screen_thresholds():
    parts = L.make_parts(N)
    end = B.tv_end(parts)
    x = _ip(2)
    x[: int(0.06 * end)] = 0.0
    assert not B.passes(B.screen_stats(x, parts), "missing_zero")
    x = _ip(3)
    x[np.arange(0, end, 15)] = np.nan  # 6.7 % missing
    assert not B.passes(B.screen_stats(x, parts), "missing_zero")
    x = _ip(4)
    x[: parts["train"][1]] = 0.0
    assert not B.passes(B.screen_stats(x, parts), "median_train")
    x = _ip(5)
    x[
        parts["test"][0] : parts["test"][0] + 400
    ] = np.nan  # long gap: fewer than 690 test windows with 512 past points
    st = B.screen_stats(x, parts)
    assert st["n_test_windows_h6"] < 690 and not B.passes(st, "test_windows")
    assert B.passes(B.screen_stats(_ip(6), parts), "test_windows")


def test_corr_pairwise_matches_numpy():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(500, 4)) * 1e9 + 3e9
    Bm = np.column_stack(
        [A[:, 0] * 2.5 + 1e8, rng.normal(size=500), A[:, 2] + rng.normal(0, 1e9, 500)]
    )
    A[rng.random(A.shape) < 0.1] = np.nan
    Bm[rng.random(Bm.shape) < 0.1] = np.nan
    r = B.corr_pairwise(A, Bm)
    for i in range(A.shape[1]):
        for j in range(Bm.shape[1]):
            ok = np.isfinite(A[:, i]) & np.isfinite(Bm[:, j])
            assert abs(r[i, j] - np.corrcoef(A[ok, i], Bm[ok, j])[0, 1]) < 1e-9
    assert r[0, 0] > 0.999
    short = np.full(500, np.nan)
    short[:50] = rng.normal(size=50)
    assert (
        B.corr_pairwise(short, A[:, :1])[0, 0] == 0.0
    )  # fewer than 100 common hours count as 0


def _select_inputs(X, inst, sub, parent=None, reserved=None):
    ids = list(range(X.shape[1]))
    cc = B.corr_pairwise(X, X)
    pr = {
        i: float(B.corr_pairwise(X[:, i], parent)[0, 0])
        if parent is not None
        else float("nan")
        for i in ids
    }
    rr = dict(
        zip(
            ids,
            B.max_corr_blocked(
                X, reserved if reserved is not None else np.empty((len(X), 0))
            )[0],
        )
    )
    return (
        ids,
        pr,
        rr,
        (lambda a, b: cc[a, b]),
        dict(zip(ids, inst)),
        dict(zip(ids, sub)),
    )


def test_near_copy_screen_rejects_scaled_copy():
    T = 2000
    X = np.column_stack([_ip(s, n=T) for s in range(4)])
    X = np.column_stack(
        [X, 3.0 * X[:, 1] + 7.0]
    )  # id 4: scaled copy of the accepted id 1
    ids, pr, rr, cc, inst, sub = _select_inputs(X, [0, 1, 2, 3, 4], [0, 1, 2, 3, 4])
    acc, why = B.select(ids, pr, rr, cc, inst, sub, (15, 5))
    assert acc == [0, 1, 2, 3] and why[4] == "near_copy_accepted"
    # a scaled copy of the parent institution and of a reserved series
    parent = 0.5 * X[:, 0]
    reserved = np.column_stack([10.0 * X[:, 2] - 4.0])
    ids, pr, rr, cc, inst, sub = _select_inputs(
        X[:, :4], [0, 1, 2, 3], [0, 1, 2, 3], parent=parent, reserved=reserved
    )
    acc, why = B.select(ids, pr, rr, cc, inst, sub, (15, 5))
    assert (
        why[0] == "near_copy_parent"
        and why[2] == "near_copy_reserved"
        and acc == [1, 3]
    )


def test_caps_are_respected():
    rng = np.random.default_rng(1)
    n = 80
    X = rng.normal(size=(300, n))
    inst = [i % 3 for i in range(n)]  # 3 institutions
    sub = [i % 9 for i in range(n)]  # 9 subnets, three per institution
    ids, pr, rr, cc, I, S = _select_inputs(X, inst, sub)
    for caps in ((15, 5), (20, 6), (4, 1)):
        acc, why = B.select(ids, pr, rr, cc, I, S, caps)
        ci = pd.Series([I[i] for i in acc]).value_counts()
        cs = pd.Series([S[i] for i in acc]).value_counts()
        assert ci.max() <= caps[0] and cs.max() <= caps[1]
        assert len(acc) == min(3 * caps[0], 9 * caps[1])
        assert {"institution_cap", "subnet_cap"} & set(why.values())
        assert all(why[i] == "accepted" for i in acc)


def _fake_env(tmp, monkeypatch):
    """A synthetic admissible cache, relationship file, institution/subnet/sample caches and reserved list; the filesystem
    walk of the use lists is replaced by a fixed union."""
    idx = pd.date_range("2023-10-09", periods=N, freq="1h")
    ids = list(range(100, 160))
    cache = pd.DataFrame({str(i): _ip(i).astype(np.float32) for i in ids}, index=idx)
    cache.index.name = "timestamp"
    p_cache = tmp / "cache.parquet"
    cache.to_parquet(p_cache)
    scan = tmp / "scan.json"
    scan.write_text(
        json.dumps({"cache_sha256": L.sha256_file(p_cache), "archive_sha256": "x"})
    )
    rel = pd.DataFrame(
        {
            "id_ip": ids,
            "id_institution": [i % 4 for i in ids],
            "id_institution_subnet": [i % 12 for i in ids],
        }
    )
    rel.to_csv(tmp / "rel.csv", index=False)
    for name, cols in (
        ("inst", range(4)),
        ("sub", range(12)),
        ("sample", range(5000, 5003)),
    ):
        df = pd.DataFrame({c: _ip(1000 + c, n=N - 1) for c in cols}, index=idx[:-1])
        df.to_parquet(tmp / f"{name}.parquet")
    (tmp / "reserved.json").write_text(
        json.dumps(
            {
                "x": {"series": ["cesnet_ip100", "cesnet_sub3"]},
                "reserved": {"cesnet": ["2"]},
            }
        )
    )
    for k, v in {
        "SCAN_INFO": scan,
        "REL": tmp / "rel.csv",
        "INST_CACHE": tmp / "inst.parquet",
        "SUB_CACHE": tmp / "sub.parquet",
        "SAMPLE_CACHE": tmp / "sample.parquet",
        "RESERVED": tmp / "reserved.json",
        "OUT_C1": tmp / "c1",
        "COUNTS_FILE": tmp / "c1" / "pool_counts.json",
        "MANIFEST_FILE": tmp / "c1" / "pool_manifest.json",
        "UNUSED_FILE": tmp / "c1" / "unused_check.json",
        "RAW_DIR": tmp / "c1" / "raw",
    }.items():
        monkeypatch.setattr(B, k, v)
    monkeypatch.setattr(L, "IP_CACHE", p_cache)
    monkeypatch.setattr(L, "POOL_FILE", tmp / "pool_rev1.json")
    monkeypatch.setattr(L, "LOG", tmp / "PROGRESS.md")
    used = {100, 101, 102}
    monkeypatch.setattr(
        B,
        "use_union",
        lambda: {"used": used, "per_source": {"fake": used}, "files": [], "walk": {}},
    )
    monkeypatch.setattr(B, "text_hits", lambda ids, tops=None: {})
    monkeypatch.setenv("REV1_STAGE", "pool")
    return ids, used


def test_counts_only_writes_no_pool_file(tmp_path, monkeypatch):
    ids, used = _fake_env(tmp_path, monkeypatch)
    B.main(counts_only=True)
    assert not L.POOL_FILE.exists()
    assert (
        not B.MANIFEST_FILE.exists()
        and not B.UNUSED_FILE.exists()
        and not B.RAW_DIR.exists()
    )
    out = json.loads(B.COUNTS_FILE.read_text())
    steps = [c["pass"] for c in out["counts_per_rule"]]
    assert steps[0] == len(ids) and steps[1] == len(ids) - len(used)
    assert all(a >= b for a, b in zip(steps, steps[1:]))
    assert out["n_selected"] == steps[-1] and out["n_selected"] <= 4 * 15
    assert max(out["allocation_subnet"].values()) <= out["caps_used"][1]
    assert "selected" not in out and "series" not in out


def test_counts_only_refuses_other_stage(tmp_path, monkeypatch):
    _fake_env(tmp_path, monkeypatch)
    monkeypatch.setenv("REV1_STAGE", "valb")
    with pytest.raises(L.SealError):
        B.main(counts_only=True)
    assert not B.COUNTS_FILE.exists()


def _tar(tmp, members):
    p = tmp / "arch.tar.gz"
    with tarfile.open(p, "w:gz") as t:
        for name, data in members:
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            t.addfile(ti, io.BytesIO(data))
    return p


def test_raw_reread_and_load(tmp_path, monkeypatch):
    cal = pd.date_range("2023-10-09", periods=10, freq="1h")
    times = "id_time,time\n" + "".join(
        f"{k},{(cal[0] + pd.Timedelta(hours=k)).isoformat()}+00:00\n" for k in range(10)
    )
    tp = tmp_path / "times.tar.gz"
    with tarfile.open(tp, "w:gz") as t:
        ti = tarfile.TarInfo("times/times_1_hour.csv")
        ti.size = len(times.encode())
        t.addfile(ti, io.BytesIO(times.encode()))
    monkeypatch.setattr(B, "TIMES", tp)

    def csv(rows):
        return (
            "id_time,n_flows,n_bytes\n" + "".join(f"{k},1,{v}\n" for k, v in rows)
        ).encode()

    arch = _tar(
        tmp_path,
        [
            ("ip_addresses_full/identifiers.csv", b"x\n"),
            (
                "ip_addresses_full/agg_1_hour/0/7.csv",
                csv([(0, 5), (1, 6), (3, 9e12)]),
            ),  # hour 2 absent, 9e12 kept (no outlier rule)
            ("ip_addresses_full/agg_1_hour/0/8.csv", csv([(0, 1)])),
            ("ip_addresses_full/agg_1_hour/1/9.csv", csv([(k, k) for k in range(10)])),
            ("ip_addresses_full/agg_1_day/0/7.csv", csv([(0, 100)])),
        ],
    )
    rr = B.reread_raw([7, 9, 11], cal, out_dir=tmp_path / "raw", archive=arch)
    assert (
        sorted(rr["found"]) == [7, 9]
        and rr["missing"] == [11]
        and rr["hourly_part_ended"]
    )
    assert rr["archive_sha256"] == hashlib.sha256(arch.read_bytes()).hexdigest()
    assert not (tmp_path / "raw" / "8.parquet").exists()
    pool = {
        "series": [
            {"id": i, "raw_sha256": rr["found"][i]["sha256"]} for i in rr["found"]
        ]
    }
    pf = tmp_path / "pool.json"
    pf.write_text(json.dumps(pool))
    s = B.load_pool_series(7, pool_file=pf, raw_dir=tmp_path / "raw")
    assert isinstance(s, pd.Series) and len(s) == 10 and s.index.freq == "h"
    assert (
        s.iloc[0] == 5
        and s.iloc[1] == 6
        and np.isnan(s.iloc[2])
        and s.iloc[3] == 9e12
        and s.iloc[4:].isna().all()
    )
    with pytest.raises(AssertionError):
        B.load_pool_series(8, pool_file=pf, raw_dir=tmp_path / "raw")
