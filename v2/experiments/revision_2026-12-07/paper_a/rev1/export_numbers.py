"""Every number of REV1 that a paper may quote, in ONE flat JSON (REPAIR_PREREG_REV1.md sections 4 to 6, DEVIATIONS_REV1.md).

Reads what the analysis scripts write (never a forecast file) and writes
  out/rev1_numbers.json          {key: {"value": v, "source": "<path relative to rev1/>"}}
  out/rev1_numbers_missing.json  expected keys whose source does not exist yet (or lacks them), and read errors
It runs at any time on partial results (an absent file only adds its expected keys to the missing list) and needs no
stage gate: it reads derived tables and summaries only.

Keys are ASCII and dot-separated; each component matches [A-Za-z0-9_-]+. A decimal point inside a component is written
as "p" (gamma 0.25 -> g0p25, "3.9c" -> 3p9c); any other character outside the set becomes "_". Values are numbers,
strings, booleans or null (NaN). Horizons are written h<h>, gammas g<gamma>.

Key families (T = trace of rev1_lib.DEV_TRACES or AI_TRACES, H = h1 ... h24, M = model file name, A = arm name):

| family                         | keys                                                                   | source                                   |
|--------------------------------|------------------------------------------------------------------------|------------------------------------------|
| constants                      | rev1.n_models, rev1.n_dev_traces, rev1.n_dev_cells, rev1.n_seeds_*,     | the code (stage_common, stage_c1/c2,     |
|                                | rev1.need_context, c1.stride, c1.n_horizons, c2.n_traces, c2.stride_*,  | analyze_signal)                          |
|                                | signal.n_gammas, signal.n_draws, signal.n_null                         |                                          |
| pool of C1                     | c1.pool.{n_series,n_institutions,n_subnets,caps_institution,caps_subnet,| pool_rev1.json                           |
|                                | fallback_used,n_candidates}, c1.pool.rule.<i>.pass, c1.pool.inst.<id>.n |                                          |
| environment                    | env.<M>.max_context, env.<M>.revision, env.<M>.s_per_1000_h24          | env_rev1.json, env_moirai.json           |
| choices of stage D             | dev.sel.dec.variant, dev.sel.dec.mean_rank.<V>, dev.sel.bolt.size,      | sel_rev1_{dec,fm,deep,stat}.json         |
|                                | dev.sel.bolt.mean_rank.<size>, dev.sel.moirai.<T>.patch,                |                                          |
|                                | dev.sel.deep.<family>.<T>.{config,lookback}, dev.sel.deep.{n_choices,   |                                          |
|                                | n_config1,n_lookback512}, dev.sel.stat.<M>.<T>.<H>.lookback,            |                                          |
|                                | dev.sel.stat.<M>.{n_cells,n_lookback512}, dev.sel.stat.xgboost.n_depth5 |                                          |
| choices of C1                  | c1.sel.e2.count.<M>, c1.sel.k2.{n_cells,n_lookback512}                 | sel_rev1_c1_{e2,k2}.json                 |
| scaled RMSE, stage D           | dev.rmse.<T>.<H>.<M>, dev.rmse_sd.<T>.<H>.<M>, dev.rmse.<T>.mean.<M>    | out/dev/tables/rmse_models.csv           |
| rank of CHA-S                  | dev.rank_chas.<T>.<H>, dev.rank_chas.<T>.<H>.n_models, dev.rank_chas.mean| out/dev/tables/rank_chas.csv             |
| gain of CHA-S, stage D         | dev.gain.<T>.<H>.{G,R_expert,R_chas,lo_b24,hi_b24,lo_bh,hi_bh,lo_b2h,   | out/dev/tables/gain_chas.csv             |
|                                | hi_b2h,eq_margin_b24,weight_mean,weight_nonzero_seeds},                 |                                          |
|                                | dev.gain.<T>.mean, dev.gain.summary.<field>                             | gain_summary.json                        |
| arms and controls, stage D     | dev.arm.<T>.<H>.<A>.{rmse,G}, dev.arm.mean.<A>.G                        | out/dev/tables/arms_vs_expert.csv        |
| weights, stage D               | dev.weight.<T>.<H>.{mean,alpha_star,lo_b24,hi_b24,best_alpha_eval,      | out/dev/tables/weights.csv               |
|                                | share_gain_expected,K1,K2,K3}                                           |                                          |
| peak error                     | dev.peak.<T>.<H>.<M>.{rmse,share_under,daily_rmse}                      | out/dev/tables/peak.csv                  |
| quantiles, provisioning        | dev.q.<T>.<H>.<M>.{pinball_q90,coverage_q90,under_share,mean_shortfall, | out/dev/tables/quantiles.csv             |
|                                | mean_excess}                                                            |                                          |
| cost                           | dev.cost.<M>.{fit_s,latency_ms,rss_mb,gpu_mb}                           | out/dev/tables/cost.csv                  |
| window shares (D7)             | dev.windows.<T>.<part>.<H>.{n,share_removed_rule512}                   | out/dev/tables/window_share.csv          |
| C1 summary                     | c1.<every key of summary_c1.json> (P1.*, P2.*, sec.*, attr.*, end.*,    | out/c1/summary_c1.json                   |
|                                | sens.*, check56test.*, w.*, q.*, cost.*, n_series, ...)                 |                                          |
| C1 valb                        | c1.valb.sanity.<...>, c1.valb.power.<...>, c1.valb.{n_series_kept,      | out/c1/valb/{sanity,power,valb_status}   |
|                                | n_removed}                                                              |                                          |
| C2                             | c2.<every key of summary_c2.json>, c2.gain.<T>.<H>.{G,R_expert,R_chas,   | out/c2/summary_c2.json, out/c2/tables/   |
|                                | lo_b24,hi_b24,lo_bh,hi_bh,lo_b2h,hi_b2h,lo_b288,hi_b288,weight_mean},   | gain_chas.csv, metrics_models.csv        |
|                                | c2.rmse.<T>.<H>.<M>                                                     |                                          |
| signal (D12)                   | signal.dev.<summary keys>, signal.dev.degr.<T>.g<gamma>.{weight,gain,   | out/dev/tables/signal_*,                 |
|                                | ref_k3.weight,ref_k3.gain,ref_k1.weight,ref_k1.gain,diff_k3,diff_k1},   |                                          |
|                                | signal.c1.<summary keys>                                                | out/c1/tables/signal_summary_c1.json     |

  PYTHONPATH= ../../../../.tsfm-venv/bin/python export_numbers.py
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rev1_lib as R  # noqa: E402
import stage_common as SC  # noqa: E402

DEV_MODELS = SC.STAT + SC.DEEP + SC.FM_RUN + ["chas", "cha_l", "cha_lr"]
C2_TABLE = (
    "chas",
    "chronos_bolt",
    "chronos2_zs",
    "tirex_zs",
    "flowstate_zs",
    "timesfm3_zs",
    "theta",
    "arima",
    "naive",
    "seasonal_naive",
)
SCORES = ("weight", "rmse_exp", "log_ratio", "last_err")
_OK = re.compile(r"[^A-Za-z0-9_-]")


def comp(x) -> str:
    """One key component: decimal points to 'p', other characters outside [A-Za-z0-9_-] to '_'."""
    if isinstance(x, (float, np.floating)) and float(x).is_integer():
        x = int(x)
    s = re.sub(r"(\d)\.(\d)", r"\1p\2", str(x))
    s = _OK.sub("_", s).strip("_")
    return s or "x"


_SPLIT = re.compile(
    r"(?<!\d)\.|\.(?!\d)"
)  # a dot that is not a decimal point separates components


def key(*parts) -> str:
    """Join parts into a key: a string part is split at every dot that is not a decimal point, each piece made a
    component by comp()."""
    out = []
    for p in parts:
        out += [comp(q) for q in _SPLIT.split(p)] if isinstance(p, str) else [comp(p)]
    return ".".join(out)


def hk(h) -> str:
    return f"h{int(h)}"


def val(v):
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return None if not math.isfinite(float(v)) else float(v)
    if v is None or isinstance(v, (int, str)):
        return v
    return str(v)


class Numbers:
    def __init__(self, here: Path):
        self.here, self.values, self.expected, self.errors = Path(here), {}, {}, []

    def rel(self, p) -> str:
        p = Path(p)
        try:
            return str(p.relative_to(self.here))
        except ValueError:
            return str(p)

    def add(self, k, v, src):
        if isinstance(v, str) and len(v) > 400:
            v = v[:400]
        if k in self.values and self.values[k]["value"] != val(v):
            self.errors.append(
                f"key collision {k} ({self.values[k]['source']} vs {self.rel(src)})"
            )
            return
        self.values[k] = {"value": val(v), "source": self.rel(src)}

    def expect(self, keys, src):
        for k in keys:
            self.expected.setdefault(k, self.rel(src))

    def flatten(self, prefix, d, src):
        """Nested dict -> keys; a list of numbers -> .i<k> (a pair -> .lo, .hi); a list of other things -> .n."""
        if isinstance(d, dict):
            for k, v in d.items():
                self.flatten(key(prefix, str(k)), v, src)
        elif isinstance(d, (list, tuple)):
            if d and all(
                isinstance(x, (int, float)) and not isinstance(x, bool) for x in d
            ):
                names = (
                    ("lo", "hi") if len(d) == 2 else [f"i{i}" for i in range(len(d))]
                )
                for n, x in zip(names, d):
                    self.add(f"{prefix}.{n}", x, src)
            else:
                self.add(f"{prefix}.n", len(d), src)
        else:
            self.add(prefix, d, src)


def _json(p):
    return json.loads(Path(p).read_text()) if Path(p).exists() else None


def _csv(p):
    return pd.read_csv(p) if Path(p).exists() and Path(p).stat().st_size > 1 else None


# ---------------------------------------------------------------------------------------------------------- families


def constants(N: Numbers):
    import analyze_signal as AS
    import stage_c1 as C1
    import stage_c2 as C2

    src = HERE / "stage_common.py"
    for k, v in {
        "rev1.n_models": len(SC.BENCHMARK),
        "rev1.n_dev_traces": len(R.DEV_TRACES),
        "rev1.n_dev_horizons": len(SC.H_ALL),
        "rev1.n_dev_cells": len(R.DEV_TRACES) * len(SC.H_ALL),
        "rev1.n_seeds_published": len(SC.SEEDS),
        "rev1.n_seeds_dec_selection": len(SC.DEC_SEL_SEEDS),
        "rev1.need_context": SC.NEED,
        "rev1.need_context_geant": SC.need_for("geant"),
        "rev1.n_deep_configs": 12,
    }.items():
        N.add(k, v, src)
    src = HERE / "stage_c1.py"
    for k, v in {
        "c1.stride": C1.STRIDE,
        "c1.n_horizons": 3,
        "c1.n_seeds_dec": 3,
        "c1.delta": 1.0,
    }.items():
        N.add(k, v, src)
    src = HERE / "stage_c2.py"
    for k, v in {
        "c2.n_traces": len(C2.TRACES),
        "c2.n_horizons": len(C2.HS),
        "c2.n_seeds_dec": len(C2.DEC_SEEDS),
        "c2.stride_1h": C2.STRIDES[24],
        "c2.stride_5min": C2.STRIDES[288],
        "c2.need_context_5min": C2.LOOKBACK_5MIN,
    }.items():
        N.add(k, v, src)
    src = HERE / "analyze_signal.py"
    for k, v in {
        "signal.n_gammas": len(AS.GAMMAS),
        "signal.n_draws": AS.N_DRAWS,
        "signal.n_null": AS.N_NULL,
        "signal.bad_quantile": AS.BAD_Q,
    }.items():
        N.add(k, v, src)


def pool(N: Numbers):
    p = N.here / "pool_rev1.json"
    N.expect(["c1.pool.n_series", "c1.pool.n_institutions", "c1.pool.n_subnets"], p)
    d = _json(p)
    if d is None:
        return
    s = d["series"]
    N.add("c1.pool.n_series", len(s), p)
    N.add("c1.pool.n_institutions", len({x["institution"] for x in s}), p)
    N.add("c1.pool.n_subnets", len({x["subnet"] for x in s}), p)
    N.add("c1.pool.caps_institution", d["caps"][0], p)
    N.add("c1.pool.caps_subnet", d["caps"][1], p)
    N.add("c1.pool.fallback_used", d.get("fallback_used"), p)
    N.add("c1.pool.n_removed_unreadable", len(d.get("removed_unreadable", [])), p)
    for i, r in enumerate(d.get("counts_per_rule", [])):
        N.add(f"c1.pool.rule.r{i}.pass", r["pass"], p)
        N.add(f"c1.pool.rule.r{i}.name", r["rule"], p)
        if r["rule"] == "in no use list":
            N.add("c1.pool.n_candidates", r["pass"], p)
    for inst in sorted({x["institution"] for x in s}):
        N.add(f"c1.pool.inst.i{inst}.n", sum(x["institution"] == inst for x in s), p)


def env(N: Numbers):
    p = N.here / "env_rev1.json"
    d = _json(p)
    if d is not None:
        for m, r in d.get("models", {}).items():
            N.add(
                key("env", m, "max_context"), r.get("context", {}).get("max_context"), p
            )
            N.add(key("env", m, "revision"), str(r.get("revision", ""))[:8], p)
        for m, r in d.get("timing", {}).items():
            if isinstance(r, dict) and "seconds_per_1000" in r:
                N.add(key("env", m, "s_per_1000_h24"), r["seconds_per_1000"], p)
    p = N.here / "env_moirai.json"
    d = _json(p)
    if d is not None:
        r = d.get("model", {})
        N.add("env.moirai_zs.max_context", r.get("context", {}).get("max_context"), p)
        N.add("env.moirai_zs.revision", str(r.get("revision", ""))[:8], p)


def selections(N: Numbers):
    p = N.here / "sel_rev1_dec.json"
    N.expect(["dev.sel.dec.variant", "dev.sel.bolt.size"], p)
    d = _json(p)
    if d is not None:
        N.add("dev.sel.dec.variant", d["chosen"], p)
        for v, r in d.get("mean_rank", {}).items():
            N.add(key("dev.sel.dec.mean_rank", v), r, p)
        N.add("dev.sel.dec.n_cells", d.get("n_cells"), p)
    p = N.here / "sel_rev1_fm.json"
    d = _json(p)
    if d is not None:
        b = d["chronos_bolt"]
        N.add("dev.sel.bolt.size", b["chosen"].replace("chronos_bolt_", ""), p)
        for v, r in b.get("mean_rank", {}).items():
            N.add(key("dev.sel.bolt.mean_rank", v.replace("chronos_bolt_", "")), r, p)
        for tr, r in d.get("moirai_zs", {}).get("choices", {}).items():
            N.add(key("dev.sel.moirai", tr, "patch"), r.get("chosen"), p)
    p = N.here / "sel_rev1_deep.json"
    d = _json(p)
    if d is not None:
        n = c1 = l512 = 0
        for fam, per in d["choices"].items():
            for tr, r in per.items():
                if r.get("chosen") is None:
                    continue
                n += 1
                c1 += r["chosen_config"] == 1
                L = r["chosen"].get("input_chunk_length")
                l512 += L == 512
                N.add(key("dev.sel.deep", fam, tr, "config"), r["chosen_config"], p)
                N.add(key("dev.sel.deep", fam, tr, "lookback"), L, p)
        N.add("dev.sel.deep.n_choices", n, p)
        N.add("dev.sel.deep.n_config1", c1, p)
        N.add("dev.sel.deep.n_lookback512", l512, p)
    p = N.here / "sel_rev1_stat.json"
    d = _json(p)
    if d is not None:
        for m, per in d["choices"].items():
            if m == "fixed":
                continue
            n = l512 = d5 = 0
            for tr, hh in per.items():
                for h, r in hh.items():
                    c = r.get("chosen")
                    if c is None:
                        continue
                    n += 1
                    l512 += c.get("length") == 512
                    d5 += c.get("max_depth") == 5
                    N.add(
                        key("dev.sel.stat", m, tr, hk(h), "lookback"),
                        c.get("length"),
                        p,
                    )
            N.add(key("dev.sel.stat", m, "n_cells"), n, p)
            N.add(key("dev.sel.stat", m, "n_lookback512"), l512, p)
            if m == "xgboost":
                N.add("dev.sel.stat.xgboost.n_depth5", d5, p)
    p = N.here / "sel_rev1_c1_e2.json"
    d = _json(p)
    if d is not None:
        ch = [c for c in d["choices"].values() if c]
        for m in sorted(set(ch)):
            N.add(key("c1.sel.e2.count", m), ch.count(m), p)
    p = N.here / "sel_rev1_c1_k2.json"
    d = _json(p)
    if d is not None:
        cs = [
            r["chosen"]
            for per in d["choices"].values()
            for r in per.values()
            if r.get("chosen")
        ]
        N.add("c1.sel.k2.n_cells", len(cs), p)
        N.add("c1.sel.k2.n_lookback512", sum(c.get("length") == 512 for c in cs), p)


def dev_tables(N: Numbers, out: Path):
    td = out / "dev" / "tables"
    cells = [(tr, h) for tr in R.DEV_TRACES for h in SC.H_ALL]
    p = td / "rmse_models.csv"
    N.expect(
        [
            key("dev.rmse", tr, hk(h), m)
            for tr, h in cells
            for m in DEV_MODELS
            if SC.runs_on(tr, m)
        ],
        p,
    )
    df = _csv(p)
    if df is not None:
        df = df[(df["dec"].fillna("") == "") | (df["dec"] == "dec")]
        for r in df.to_dict("records"):
            N.add(key("dev.rmse", r["trace"], hk(r["h"]), r["model"]), r["rmse"], p)
            N.add(
                key("dev.rmse_sd", r["trace"], hk(r["h"]), r["model"]),
                r.get("rmse_sd"),
                p,
            )
        for (tr, m), g in df.groupby(["trace", "model"]):
            N.add(key("dev.rmse", tr, "mean", m), g["rmse"].mean(), p)
    p = td / "rank_chas.csv"
    N.expect([key("dev.rank_chas", tr, hk(h)) for tr, h in cells], p)
    df = _csv(p)
    if df is not None:
        df = df[df["dec"] == "dec"]
        for r in df.to_dict("records"):
            N.add(key("dev.rank_chas", r["trace"], hk(r["h"])), r["rank_chas"], p)
            N.add(
                key("dev.rank_chas", r["trace"], hk(r["h"]), "n_models"),
                r["n_models"],
                p,
            )
        if len(df):
            N.add("dev.rank_chas.mean", df["rank_chas"].mean(), p)
    p = td / "gain_chas.csv"
    gf = (
        "G",
        "R_expert",
        "R_chas",
        "lo_b24",
        "hi_b24",
        "lo_bh",
        "hi_bh",
        "lo_b2h",
        "hi_b2h",
        "eq_margin_b24",
        "weight_mean",
        "weight_nonzero_seeds",
    )
    N.expect(
        [
            key("dev.gain", tr, hk(h), f)
            for tr, h in cells
            for f in ("G", "lo_b24", "hi_b24", "eq_margin_b24")
        ],
        p,
    )
    df = _csv(p)
    if df is not None:
        df = df[df["dec"] == "dec"]  # stage D: the decomposition expert "dec"
        for r in df.to_dict("records"):
            for f in gf:
                if f in r:
                    N.add(key("dev.gain", r["trace"], hk(r["h"]), f), r[f], p)
        for tr, g in df.groupby("trace"):
            N.add(key("dev.gain", tr, "mean"), g["G"].mean(), p)
        N.add("dev.gain.n_cells", len(df), p) if len(df) else None
    p = td / "gain_summary.json"
    d = _json(p)
    if d is not None:
        N.flatten("dev.gain.summary", d, p)
    p = td / "arms_vs_expert.csv"
    df = _csv(p)
    if df is not None:
        df = df[df["dec"] == "dec"]  # stage D: the decomposition expert "dec"
        for r in df.to_dict("records"):
            N.add(
                key("dev.arm", r["trace"], hk(r["h"]), r["arm"], "rmse"), r["rmse"], p
            )
            N.add(
                key("dev.arm", r["trace"], hk(r["h"]), r["arm"], "G"),
                r["G_vs_expert"],
                p,
            )
        for a, g in df.groupby("arm"):
            N.add(key("dev.arm.mean", a, "G"), g["G_vs_expert"].mean(), p)
    p = td / "weights.csv"
    df = _csv(p)
    if df is not None:
        df = df[df["dec"] == "dec"]  # stage D: the decomposition expert "dec"
        for (tr, h), g in df.groupby(["trace", "h"]):
            for f, col in (
                ("mean", "weight"),
                ("alpha_star", "alpha_star"),
                ("lo_b24", "lo_b24"),
                ("hi_b24", "hi_b24"),
                ("best_alpha_eval", "best_alpha_eval"),
                ("K1", "K1"),
                ("K2", "K2"),
                ("K3", "K3"),
            ):
                if col in g:
                    N.add(
                        key("dev.weight", tr, hk(h), f),
                        pd.to_numeric(g[col], errors="coerce").mean(),
                        p,
                    )
            if "gain_expected" in g:
                N.add(
                    key("dev.weight", tr, hk(h), "share_gain_expected"),
                    g["gain_expected"].astype(str).str.lower().eq("true").mean(),
                    p,
                )
    p = td / "peak.csv"
    df = _csv(p)
    if df is not None:
        df = df[(df["dec"].fillna("") == "") | (df["dec"] == "dec")]
        for r in df.to_dict("records"):
            for f, col in (
                ("rmse", "peak_rmse"),
                ("share_under", "peak_share_under"),
                ("daily_rmse", "daily_peak_rmse"),
            ):
                N.add(
                    key("dev.peak", r["trace"], hk(r["h"]), r["model"], f),
                    r.get(col),
                    p,
                )
    p = td / "quantiles.csv"
    df = _csv(p)
    if df is not None:
        df = df[(df["dec"].fillna("") == "") | (df["dec"] == "dec")]
        for r in df.to_dict("records"):
            for f in (
                "pinball_q90",
                "coverage_q90",
                "under_share",
                "mean_shortfall",
                "mean_excess",
            ):
                N.add(key("dev.q", r["trace"], hk(r["h"]), r["model"], f), r.get(f), p)
    p = td / "cost.csv"
    df = _csv(p)
    if df is not None:
        for r in df.to_dict("records"):
            for f, col in (
                ("fit_s", "fit_seconds_mean"),
                ("latency_ms", "latency_ms_per_window_mean"),
                ("rss_mb", "rss_peak_mb_max"),
                ("gpu_mb", "gpu_peak_mb_max"),
            ):
                N.add(key("dev.cost", r["model"], f), r.get(col), p)
    p = td / "window_share.csv"
    df = _csv(p)
    if df is not None:
        for r in df.to_dict("records"):
            N.add(
                key("dev.windows", r["trace"], r["part"], hk(r["h"]), "n"),
                r["n_applied"],
                p,
            )
            N.add(
                key(
                    "dev.windows",
                    r["trace"],
                    r["part"],
                    hk(r["h"]),
                    "share_removed_rule512",
                ),
                r["share_removed_rule512"],
                p,
            )
    p = td / "missing.json"
    d = _json(p)
    if d is not None:
        N.add("dev.n_missing", d.get("n_missing", len(d.get("missing", []))), p)


def c1(N: Numbers, out: Path):
    p = out / "c1" / "summary_c1.json"
    core = [
        f"{c}.{f}"
        for c in ("P1", "P2")
        for f in ("mean", "lo", "hi", "p", "decision", "delta_min", "n", "clusters")
    ]
    core += [
        "attr.P1.verdict",
        "attr.P2.verdict",
        "check56test.verdict_K4",
        "n_series",
        "n_institutions",
    ]
    N.expect([key("c1", k) for k in core], p)
    d = _json(p)
    if d is not None:
        for k, v in d.items():
            if isinstance(v, (dict, list)):
                N.flatten(key("c1", k), v, p)
            else:
                N.add(key("c1", k), v, p)
    v = out / "c1" / "valb"
    for name in ("sanity", "power"):
        p = v / f"{name}.json"
        N.expect(
            [
                f"c1.valb.{name}.verdict"
                if name == "sanity"
                else "c1.valb.power.flag_sd_above_1p5_or_icc_above_0p4"
            ],
            p,
        )
        d = _json(p)
        if d is not None:
            d = {k: x for k, x in d.items() if k != "registration"}
            N.flatten(f"c1.valb.{name}", d, p)
    p = v / "valb_status.json"
    d = _json(p)
    if d is not None:
        N.add("c1.valb.n_series_kept", d.get("n_series_kept"), p)
        N.add("c1.valb.n_removed", len(d.get("removed_before_test", {})), p)


def c2(N: Numbers, out: Path):
    import stage_c2 as C2

    p = out / "c2" / "summary_c2.json"
    d = _json(p)
    if d is not None:
        N.flatten("c2", {k: x for k, x in d.items() if k != "registration"}, p)
    p = out / "c2" / "tables" / "gain_chas.csv"
    N.expect(
        [
            key("c2.gain", tr, hk(h), f)
            for tr in C2.TRACES
            for h in C2.HS
            for f in ("G", "lo_b24", "hi_b24")
        ],
        p,
    )
    df = _csv(p)
    if df is not None:
        for r in df.to_dict("records"):
            for f in (
                "G",
                "R_expert",
                "R_chas",
                "lo_b24",
                "hi_b24",
                "lo_bh",
                "hi_bh",
                "lo_b2h",
                "hi_b2h",
                "lo_b288",
                "hi_b288",
                "weight_mean",
                "n_windows",
            ):
                if f in r and r[f] == r[f]:
                    N.add(key("c2.gain", r["trace"], hk(r["h"]), f), r[f], p)
    p = out / "c2" / "tables" / "metrics_models.csv"
    N.expect(
        [
            key("c2.rmse", tr, hk(h), m)
            for tr in C2.TRACES
            for h in C2.HS
            for m in C2_TABLE
        ],
        p,
    )
    df = _csv(p)
    if df is not None:
        for r in df.to_dict("records"):
            m = str(r["model"]).replace("arm:", "arm_")
            N.add(key("c2.rmse", r["trace"], hk(r["h"]), m), r["rmse"], p)


def signal(N: Numbers, out: Path):
    p = out / "dev" / "tables" / "signal_summary.json"
    N.expect([key("signal.dev.natural", s, "auc") for s in SCORES], p)
    d = _json(p)
    if d is not None:
        dd = {k: x for k, x in d.items() if k != "registration"}
        dd.get("degradation", {}).pop("by_trace_gamma", None)
        N.flatten("signal.dev", dd, p)
    p = out / "dev" / "tables" / "signal_degradation_trace.csv"
    df = _csv(p)
    if df is not None:
        for r in df.to_dict("records"):
            g = "g" + comp(r["gamma"])
            N.add(key("signal.dev.degr", r["trace"], g, "weight"), r["weight_mean"], p)
            N.add(key("signal.dev.degr", r["trace"], g, "gain"), r["gain_mean"], p)
            for ref in ("k3", "k1"):  # D12 reference curves
                for f in ("weight", "gain"):
                    c = f"ref_{ref}_{f}_mean"
                    if c in r:
                        N.add(
                            key("signal.dev.degr", r["trace"], g, f"ref_{ref}", f),
                            r[c],
                            p,
                        )
                if f"diff_{ref}" in r:
                    N.add(
                        key("signal.dev.degr", r["trace"], g, f"diff_{ref}"),
                        r[f"diff_{ref}"],
                        p,
                    )
    p = out / "c1" / "tables" / "signal_summary_c1.json"
    N.expect([key("signal.c1", e, s, "auc") for e in ("E1", "E2") for s in SCORES], p)
    d = _json(p)
    if d is not None:
        N.flatten("signal.c1", {k: x for k, x in d.items() if k != "registration"}, p)


def additions(N: Numbers, out: Path):
    """Additions A1 (live_mix.py) and A2 (guard_mix.py, round R: pool_r_rev1.json, analyze_r.py) of DEVIATIONS_REV1.md.
    a1.<stage>.*, a2.<stage>.<expert set>.*, per-series means over the horizons and per-cell gains for stage C2,
    r.pool.*, r.valb.*, r.<every key of summary_r.json>."""
    skip = ("registration", "note", "stage", "missing", "members_m3", "windows")
    for st in ("dev", "c1", "c2", "r"):
        td = out / st / "tables"
        p = td / "live_mix_summary.json"
        d = _json(p)
        if d is not None:
            N.flatten(
                f"a1.{st}",
                {
                    k: x
                    for k, x in d.items()
                    if k not in skip and k != "series_dropped_nan"
                },
                p,
            )
            N.add(f"a1.{st}.n_missing", len(d.get("missing", [])), p)
        p = td / "guard_mix_summary.json"
        d = _json(p)
        if d is not None:
            N.flatten(f"a2.{st}", d["by_expert"], p)
            N.add(f"a2.{st}.n_missing", len(d["missing"]), p)
            N.add(f"a2.{st}.seen_before_a2", d["seen_before_A2"], p)
            N.add(f"a2.{st}.window_g3", d["window_g3"], p)
            N.add(f"a2.{st}.control_draws", d["control"]["draws"], p)
    # stage C2: per trace (mean over the horizons) and per cell
    for fam, name in (("a1", "live_mix_gains.csv"), ("a2", "guard_mix_gains.csv")):
        p = out / "c2" / "tables" / name
        t = _csv(p)
        if t is None:
            continue
        cols = [c for c in t.columns if c not in ("series", "expert", "h")]
        for tr, g in t.groupby("series"):
            for c in cols:
                N.add(key(f"{fam}.c2.trace", tr, c), float(g[c].mean()), p)
                N.add(key(f"{fam}.c2.trace", tr, c, "min"), float(g[c].min()), p)
        for r in t.to_dict("records"):
            for c in cols:
                N.add(key(f"{fam}.c2.cell", r["series"], hk(r["h"]), c), r[c], p)
    # round R
    p = HERE / "pool_r_rev1.json"
    d = _json(p)
    if d is not None:
        N.add("r.pool.n_series", d["n_selected"], p)
        N.add("r.pool.n_steps", d["n_steps"], p)
        N.add("r.pool.cap_family", d["caps"]["per_family"], p)
        N.add("r.pool.min_pool", d["min_pool"], p)
        for fa, n in d["selected_per_family"].items():
            N.add(key("r.pool.family", fa, "n"), n, p)
        for i, r in enumerate(d["counts_per_rule"]):
            N.add(f"r.pool.rule.r{i}.pass", r["pass"], p)
            for fa, n in r["per_family"].items():
                N.add(key(f"r.pool.rule.r{i}", fa), n, p)
        for q, (lo, hi) in d["parts"].items():
            N.add(f"r.pool.part.{q}.n_steps", hi - lo, p)
    for name in ("sanity", "valb_status"):
        p = out / "r" / "valb" / f"{name}.json"
        d = _json(p)
        if d is not None and name == "sanity":
            N.flatten("r.valb.sanity", d, p)
        elif d is not None:
            N.add("r.valb.n_series_kept", d.get("n_series_kept"), p)
            N.add("r.valb.n_removed", len(d.get("removed_before_test", {})), p)
    p = out / "r" / "summary_r.json"
    N.expect(["r.RP1.decision", "r.RP2.decision", "r.repair.verdict"], p)
    d = _json(p)
    if d is not None:
        N.flatten("r", {k: x for k, x in d.items() if k != "registration"}, p)


def traces(N: Numbers):
    """3.2: length and the sizes of the four parts of every development trace and AI inference trace, in steps."""
    import rev1_lib as R
    import stage_c2 as C2

    src = HERE / "rev1_lib.py"
    sizes = {}
    for tr in R.DEV_TRACES:
        _, parts, _, _ = SC.load_series(tr)
        sizes[tr] = parts
    for tr in C2.TRACES:
        sizes[tr] = R.make_parts(C2.N_STEPS[tr])
    for tr, parts in sizes.items():
        N.add(key("trace", tr, "n_steps"), parts["test"][1], src)
        for q, (lo, hi) in parts.items():
            N.add(key("trace", tr, f"n_{q}"), hi - lo, src)


FAMILIES = (
    constants,
    pool,
    env,
    selections,
    dev_tables,
    c1,
    c2,
    signal,
    additions,
    traces,
)


def export(here=HERE, out=None) -> dict:
    """Collect every family (each one in try/except, so partial or malformed outputs never stop the export)."""
    here = Path(here)
    out = Path(out) if out is not None else here / "out"
    N = Numbers(here)
    for f in FAMILIES:
        try:
            f(N) if f in (constants, pool, env, selections, traces) else f(N, out)
        except Exception as e:  # noqa: BLE001
            N.errors.append(f"{f.__name__}: {type(e).__name__}: {e}")
    bad = [
        k for k in N.values if not re.fullmatch(r"[A-Za-z0-9_-]+(\.[A-Za-z0-9_-]+)*", k)
    ]
    assert not bad, bad[:5]
    missing = {k: s for k, s in sorted(N.expected.items()) if k not in N.values}
    out.mkdir(parents=True, exist_ok=True)
    SC.write_json(out / "rev1_numbers.json", dict(sorted(N.values.items())))
    SC.write_json(
        out / "rev1_numbers_missing.json",
        {
            "n_present": len(N.values),
            "n_missing": len(missing),
            "missing": missing,
            "errors": N.errors,
        },
    )
    return {"values": N.values, "missing": missing, "errors": N.errors}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--out",
        default=None,
        help="the out/ folder to read and write (default rev1/out)",
    )
    a = ap.parse_args(argv)
    r = export(HERE, a.out)
    fam = {}
    for k in r["values"]:
        f = ".".join(k.split(".")[:2])
        fam[f] = fam.get(f, 0) + 1
    print(
        json.dumps(
            {
                "present": len(r["values"]),
                "missing": len(r["missing"]),
                "errors": r["errors"],
                "families": fam,
            },
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
