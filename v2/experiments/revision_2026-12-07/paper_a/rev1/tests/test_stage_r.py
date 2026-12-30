"""Tests of the held-out round R (DEVIATIONS_REV1.md A2): build_pool_r.py and stage_r.py on synthetic 10-minute series with
the cheap stand-in models of tests/test_c1.py.

1. pool rule: admission from train and val-A only (values after the 70 per cent mark, even unparsable, change nothing),
   order by sha256 of the registered string, cap of 30 per family, near-copy screen, "fewer than 30: not run", refusal
   to overwrite a different pool file, the loader (sha256 check, 10-minute index, `until`)
2. configuration: season length 144, need 512, stride 1, horizons 1, 6, 24, seeds 42, 123, 2024, Chronos-2 the only E2
   candidate, routing of jobs to dec_period and c2_models, round_r restores stage_c1, the gate refuses
3. one end-to-end pass of both steps on a temporary directory (val-B step identical whether the test part is garbage or
   NaN; nothing under the sealed folder; exit code 3 of D15 when jobs fail)
Run: env -u PYTHONPATH PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 ../../../../.tsfm-venv/bin/python -m pytest tests/test_stage_r.py -p no:cacheprovider
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import build_pool_r as BPR  # noqa: E402
import c2_models as CM  # noqa: E402
import rev1_lib as R  # noqa: E402
import stage_c1 as C1  # noqa: E402
import stage_common as SC  # noqa: E402
import stage_r as SR  # noqa: E402

N = 2016
END = R.make_parts(N)["vala"][1]  # 1411: train and val-A


@pytest.fixture(autouse=True)
def _log(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "LOG", tmp_path / "PROGRESS_TEST.md")


def _good(seed, n=N):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    ph = rng.uniform(0, 2 * np.pi)
    return 5 + 2 * np.sin(2 * np.pi * t / 144 + ph) + rng.normal(0, 1.0, n)


def _write(path, x, tail=None):
    """ServeGen layout: start seconds, mean rate (empty if NaN), four unused columns; `tail` replaces the rate text of
    every row from END on."""
    lines = []
    for i, v in enumerate(x):
        r = "" if not np.isfinite(v) else repr(float(v))
        if tail is not None and i >= END:
            r = tail
        lines.append(f"{600 * i},{r},1.0,Gamma,0.1,0.2")
    path.write_text("\n".join(lines) + "\n")


def _src(
    root: Path, n_large=33, n_mid=4, n_small=3, tail=None, after=None, start=END
) -> Path:
    """m-large: n_large good files plus one with 10 % zeros; m-mid: n_mid good plus one with 10 % missing and one with a
    negative train median and no zero; m-small: n_small good plus one near-copy of m-mid file 0. `after(x)` rewrites the
    values from step `start` on (default: the end of val-A)."""
    root.mkdir(parents=True, exist_ok=True)
    sets = []
    for k in range(n_large):
        sets.append(("m-large", k, _good(1000 + k)))
    z = _good(7)
    z[np.random.default_rng(1).choice(END, END // 10, replace=False)] = 0.0
    sets.append(("m-large", 900, z))
    for k in range(n_mid):
        sets.append(("m-mid", k, _good(2000 + k)))
    m = _good(8)
    m[np.random.default_rng(2).choice(END, END // 10, replace=False)] = np.nan
    sets.append(("m-mid", 901, m))
    sets.append(("m-mid", 902, _good(9) - 10))
    for k in range(n_small):
        sets.append(("m-small", k, _good(3000 + k)))
    sets.append(
        ("m-small", 903, _good(2000) + np.random.default_rng(3).normal(0, 0.01, N))
    )
    for fam, k, x in sets:
        x = x.copy()
        if after is not None:
            x[start:] = after(x[start:])
        _write(root / f"language_{fam}_chunk-{k}-trace.csv", x, tail)
    (root / "reason_deepseek-r1_chunk-0-trace.csv").write_text(
        "0,1\n"
    )  # another family: ignored
    return root


def _strip(p):
    """Pool file without the hashes of the input bytes (which differ when the bytes after val-A differ)."""
    p = json.loads(json.dumps(p))
    p.pop("inputs_sha256")
    p.pop("source_dir")
    p.pop("inputs_match_SHA256SUMS")
    for s in p["series"]:
        s.pop("sha256")
    return p


# ------------------------------------------------------------------------------------------------------ 1. pool rule


def test_pool_admission_order_cap_and_train_vala_only(tmp_path):
    a = BPR.pool_json(BPR.draw(_src(tmp_path / "a")), tmp_path / "a")
    assert a["n_steps"] == N and a["parts"]["vala"] == [1210, END]
    sel = a["series"]
    fam = pd.Series([s["family"] for s in sel]).value_counts().to_dict()
    assert fam == {
        "m-large": 30,
        "m-mid": 4,
        "m-small": 3,
    }  # cap 30; one of the near-copy pair rejected
    assert a["round_runs"] and a["n_selected"] == 37
    rs = a["screened_reason"]
    assert (
        rs["m-large/900"] == "missing_or_zero_share"
        and rs["m-mid/901"] == "missing_or_zero_share"
    )
    assert rs["m-mid/902"] == "median_train_not_positive"
    assert sum(v == "family_cap" for v in rs.values()) == 3
    assert sorted([rs["m-mid/0"], rs["m-small/903"]]) == [
        "accepted",
        "near_copy_accepted",
    ]
    # order: ascending sha256("REV1-A2-2026-12-11" + family + file number), cap applied along that order
    keys = [
        hashlib.sha256(
            f"REV1-A2-2026-12-11{s['family']}{s['file_number']}".encode()
        ).hexdigest()
        for s in sel
    ]
    assert keys == sorted(keys) == [s["order_sha256"] for s in sel]
    large_all = sorted((BPR.order_key("m-large", k), k) for k in range(33))
    assert [s["file_number"] for s in sel if s["family"] == "m-large"] == [
        k for _, k in large_all[:30]
    ]
    assert (
        a["counts_per_rule"][-1]["pass"] == 37
        and a["counts_per_rule"][0]["per_family"]["m-large"] == 34
    )
    assert all(s["id"] == BPR.series_id(s["family"], s["file_number"]) for s in sel)
    # values after the 70 per cent mark do not enter admission: zeros, NaN, or text that cannot be parsed
    for tag, kw in (
        ("zeros", dict(after=lambda v: 0 * v)),
        ("nan", dict(after=lambda v: np.nan * v)),
        ("text", dict(tail="NOT-A-NUMBER")),
    ):
        b = BPR.pool_json(BPR.draw(_src(tmp_path / tag, **kw)), tmp_path / tag)
        assert _strip(b) == _strip(a), tag
        assert b["inputs_sha256"] != a["inputs_sha256"]


def test_pool_below_30_not_run_and_overwrite_refused(tmp_path):
    p = BPR.pool_json(BPR.draw(_src(tmp_path / "s", n_large=10)), tmp_path / "s")
    assert p["n_selected"] == 10 + 4 + 3 and not p["round_runs"]
    f = tmp_path / "pool_r.json"
    assert BPR.write_pool(p, f) and not BPR.write_pool(
        p, f
    )  # identical draw: nothing written
    with pytest.raises(SystemExit, match="not run"):
        SR.pool_r({"pool_file": f})
    q = BPR.pool_json(BPR.draw(_src(tmp_path / "t")), tmp_path / "t")
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        BPR.write_pool(q, f)
    assert json.loads(f.read_text()) == json.loads(json.dumps(p, default=float))


def test_loader(tmp_path):
    src = _src(tmp_path / "l", n_large=1, n_mid=0, n_small=0)
    p = BPR.pool_json(BPR.draw(src), src)
    f = tmp_path / "pool.json"
    BPR.write_pool(p, f)
    sid = p["series"][0]["id"]
    s = BPR.load_pool_series(sid, f)
    assert (
        len(s) == N
        and s.index.freqstr in ("10min", "10T")
        and R.steps_per_day(s.index) == 144
    )
    assert np.isfinite(s.to_numpy()[END:]).all()
    u = BPR.load_pool_series(sid, f, until=END)
    assert np.isnan(u.to_numpy()[END:]).all() and np.array_equal(
        u.to_numpy()[:END], s.to_numpy()[:END]
    )
    path = src / p["series"][0]["file"]
    path.write_text(path.read_text() + "\n")
    with pytest.raises(AssertionError, match="differs from the pool file"):
        BPR.load_pool_series(sid, f)


# --------------------------------------------------------------------------------------------------- 2. configuration


def test_configuration():
    cfg = SR.default_cfg()
    assert cfg["period"] == 144 and cfg["need"] == 512 and cfg["stride"] == 1
    assert tuple(cfg["hs"]) == (1, 6, 24) and tuple(cfg["seeds"]) == (42, 123, 2024)
    assert tuple(cfg["e2_candidates"]) == ("chronos2_zs",)
    assert cfg["stage_valb"] == "r/valb" and cfg["stage_test"] == "r/test"
    assert (
        cfg["sealed"] == (R.OUT / "r" / "test",)
        and cfg["pool_file"] == HERE / "pool_r_rev1.json"
    )
    assert (
        cfg["sel_e2"].name == "sel_rev1_r_e2.json"
        and cfg["sel_k2"].name == "sel_rev1_r_k2.json"
    )
    assert [(n, s["length"], s["period"]) for n, s in cfg["k2_candidates"]] == [
        ("theta-L168", 168, 144),
        ("theta-L512", 512, 144),
    ]
    ov = cfg["spec_override"]
    chosen = json.loads((HERE / "sel_rev1_dec.json").read_text())["chosen"]
    assert ov["dec"] == {"variant": chosen, "period": 144}
    assert ov["seasonal_naive"]["period"] == 144 and ov["tirex_zs"] == {
        "model": "tirex_zs"
    }
    sp = C1.specs(cfg, C1.load_sel(cfg))
    assert (
        sp["chronos2_zs"] == {"model": "chronos2_zs"}
        and "flowstate_zs" not in sp
        and "timesfm3_zs" not in sp
    )
    assert sp[C1.E1]["model"].startswith("chronos_bolt")
    # routing: the decomposition expert to dec_period, controls with a period to c2_models, the cache job of dec_period
    j = SC.make_job(
        "r/valb",
        "sg_x_1",
        "dec",
        sp["dec"],
        6,
        42,
        ["valb"],
        "valb",
        "/x.npy",
        stride=1,
        need=512,
    )
    assert SR.route(j, 144, 512)["module"] == "dec_period"
    j = SC.make_job(
        "r/valb",
        "sg_x_1",
        "theta",
        cfg["k2_candidates"][1][1],
        6,
        42,
        ["vala"],
        "valb",
        "/x.npy",
    )
    assert SR.route(j, 144, 512)["module"] == "c2_models"
    j = SC.make_job(
        "r/valb",
        "sg_x_1",
        "chronos2_zs",
        sp["chronos2_zs"],
        6,
        42,
        ["vala"],
        "valb",
        "/x.npy",
    )
    assert "module" not in SR.route(j, 144, 512)
    w = SR.route(
        SC.warm_job("r/valb", "sg_x_1", 512, ["valb"], "valb", "/x.npy"), 144, 512
    )
    assert (
        w["kind"],
        w["period"],
        w["L"],
        w["need"],
        w["series_file"],
        w["mask_after"],
    ) == ("warm_period", 144, 512, 512, "/x.npy", "valb")
    # round_r rebinds four names of stage_c1 and restores them
    before = {k: getattr(C1, k) for k in ("pool", "_run", "power", "CS")}
    with SR.round_r():
        assert (
            C1.pool is SR.pool_r
            and C1.CS.checks_56 is SR.checks_56_r
            and C1.CS.gains is SR.CS.gains
        )
    assert {k: getattr(C1, k) for k in before} == before


def test_gate_refuses(tmp_path, monkeypatch):
    cfg = {"sealed": (tmp_path / "r" / "test",), "commit_files": []}
    monkeypatch.delenv("REV1_STAGE", raising=False)
    with pytest.raises(R.SealError):
        SR.gate("valb", cfg)
    monkeypatch.setenv("REV1_STAGE", "valb")
    (tmp_path / "r" / "test").mkdir(parents=True)
    (tmp_path / "r" / "test" / "x.npz").write_bytes(b"x")
    with pytest.raises(R.SealError, match="test output exists"):
        SR.gate("valb", cfg)


# --------------------------------------------------------------------------------------------------- 3. end to end

STUB = {
    "dec": {"model": "seasonal_naive", "length": 168, "period": 144},
    "chronos_bolt": {"model": "naive", "length": 168},
    "chronos2_zs": {"model": "naive", "length": 168},
    "tirex_zs": {"model": "seasonal_naive", "length": 168, "period": 144},
    "seasonal_naive": {"model": "seasonal_naive", "length": 168, "period": 144},
}


def _cfg(root: Path, garbage: bool) -> dict:
    after = (
        (lambda v: np.random.default_rng(9).normal(0, 1e4, len(v)))
        if garbage
        else (lambda v: np.nan * v)
    )
    test0 = R.make_parts(N)["test"][
        0
    ]  # only the test part differs between the two variants
    src = _src(root / "src", n_large=3, n_mid=2, n_small=1, after=after, start=test0)
    pool = BPR.pool_json(BPR.draw(src), src)
    pool["round_runs"] = True  # the steps are tested here, the rule of 30 above
    BPR.write_pool(pool, root / "pool_r.json")

    def seq(jobs, n=1):
        for j in jobs:
            CM.run_job(j)
        return 0

    def seq_arms(jobs):
        for j in jobs:
            C1.arm_job(j)
        return 0

    cfg = SR.default_cfg()
    cfg.update(
        stage_valb=root / "r" / "valb",
        stage_test=root / "r" / "test",
        series_dir=root / "r" / "series",
        test_series_dir=root / "r" / "test" / "series",
        sealed=(root / "r" / "test",),
        pool_file=root / "pool_r.json",
        load_raw=lambda sid: BPR.load_pool_series(sid, root / "pool_r.json"),
        sel_e2=root / "sel_rev1_r_e2.json",
        sel_k2=root / "sel_rev1_r_k2.json",
        hs=(1, 6),
        seeds=(42, 123),
        k2_candidates=[
            ("theta-L168", {"model": "naive", "length": 168}),
            ("theta-L512", {"model": "seasonal_naive", "length": 512, "period": 144}),
        ],
        spec_override=dict(STUB),
        runner=seq,
        arm_runner=seq_arms,
        gate=False,
        check_weights=False,
    )
    return cfg


def test_end_to_end_both_steps(tmp_path):
    out = {}
    for tag in ("garbage", "nan"):
        cfg = _cfg(tmp_path / tag, tag == "garbage")
        assert SR.run_step("valb", cfg) == 0
        d = SC.stage_dir(cfg["stage_valb"])
        st = json.loads((d / "valb_status.json").read_text())
        assert (
            st["complete"]
            and st["n_series_kept"] == 6
            and not st["removed_before_test"]
        )
        assert st["round"].startswith("R") and "stage_r.py" in st["code_sha256_round"]
        assert set(st["e2"].values()) == {"chronos2_zs"}
        sanity = json.loads((d / "sanity.json").read_text())
        assert "bootstrap" in sanity["E1"]["K4"]["interval"] and sanity["verdict"] in (
            "PASS",
            "STOP",
        )
        assert (
            json.loads((d / "power.json").read_text())[
                "flag_sd_above_1.5_or_icc_above_0.4"
            ]
            is False
        )
        out[tag] = {
            "gains": pd.read_csv(d / "gains_valb.csv"),
            "sanity": sanity,
            "k2": json.loads(cfg["sel_k2"].read_text())["choices"],
            "files": {
                p.relative_to(d): SC.load_fc(p) for p in sorted(d.glob("val*/*.npz"))
            },
        }
        assert not (
            tmp_path / tag / "r" / "test"
        ).exists()  # nothing under the sealed folder
        for f in Path(cfg["series_dir"]).glob("*.npy"):
            assert np.isnan(np.load(f)[R.make_parts(N)["test"][0] :]).all()
        meta = json.loads(next(Path(cfg["series_dir"]).glob("*.json")).read_text())
        assert meta["freq"] in ("10min", "10T") and meta["n"] == N
        # c2_models ran the controls with period 144 (sidecar hash), the family is the cluster column
        side = json.loads(
            next(d.glob("valb/*__seasonal_naive__h6__s42.json")).read_text()
        )
        assert "c2_models.py" in side["code_sha256"] and side["spec"]["period"] == 144
        assert set(out[tag]["gains"]["institution"]) <= {"m-large", "m-mid", "m-small"}
    a, b = out["garbage"], out["nan"]
    pd.testing.assert_frame_equal(a["gains"], b["gains"])
    assert (
        a["sanity"] == b["sanity"]
        and a["k2"] == b["k2"]
        and a["files"].keys() == b["files"].keys()
    )
    for k in a["files"]:
        for arr in a["files"][k]:
            assert np.array_equal(
                a["files"][k][arr], b["files"][k][arr], equal_nan=True
            ), (k, arr)
    # test step
    cfg = _cfg(tmp_path / "garbage", True)
    d = SC.stage_dir(cfg["stage_valb"])
    if (
        a["sanity"]["verdict"] != "PASS"
    ):  # plumbing only: the stand-in models need not pass the check
        SC.write_json(d / "sanity.json", {**a["sanity"], "verdict": "PASS"})
    assert SR.run_step("test", cfg) == 0
    td = SC.stage_dir(cfg["stage_test"])
    ts = json.loads((td / "test_status.json").read_text())
    assert ts["complete"] and ts["n_series"] == 6 and ts["round"].startswith("R")
    rows = pd.read_csv(td / "metrics_seed.csv")
    assert (
        set(rows["arm"]) >= set(C1.ARMS) - {"cha_l", "cha_lr"}
        and rows["rmse"].notna().all()
    )
    assert (td / "metrics_series_h.csv").exists() and set(rows["expert_model"]) >= {
        "chronos2_zs"
    }


def test_stop_d15_and_refusal_after_stop(tmp_path):
    cfg = _cfg(tmp_path / "f", False)
    cfg["runner"] = lambda jobs, n=1: 1  # every forecast job "failed twice"
    assert SR.run_step("valb", cfg) == 3
    assert (
        not cfg["sel_e2"].exists()
        and not (SC.stage_dir(cfg["stage_valb"]) / "valb_status.json").exists()
    )
    with SR.round_r(), pytest.raises(SystemExit, match="has not finished"):
        C1.run_test(cfg)
