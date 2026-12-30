"""MOIRAI inference of REV1 (submission/paper_a/contract/REPAIR_PREREG_REV1.md 3.1, 3.3, 3.4, 3.5), run only by Z/.moirai-venv/bin/python
(uni2ts needs torch < 2.5 and is absent from .tsfm-venv). Same interface as fm_infer.py:
  fit(spec, series, parts, h, seed) -> None        zero-shot
  predict(handle, spec, series, t_ends, h) -> {"p": (n, h) median, "q": (n, 9, h) sample quantiles 0.1 ... 0.9, "ctx_len": (n,)}
  check_weights()                                   fm_infer.check_weights() plus the MOIRAI weight file (env_moirai.json)
spec = {"model": "moirai_zs", "patch_size": 32 | 64 (chosen by the caller on val-A, 3.4), "seed": int (sampling seed,
default 42; the published a18 run used the five seeds of grid.seeds_for), "num_samples": int (default 20 as published)}.

Model as in the repaired a18 run (src/models/sota_2025.py::MoiraiForecaster, experiments/audit_2026-10-18/paper_a/run_audit_a.py
MOIRAI_HP): Salesforce/moirai-1.1-R-small, 20 samples, explicit patch size; copied and changed here: the context is the 3.3 one
(min(max context, gap-free history), no padding added by us; the library pads to a multiple of the patch internally with a mask),
quantiles are taken from the samples, and every window is forecast in its own call with the sampling seed reset, so a window's
forecast is a function of its context and the seed only (does not depend on the other windows of the call).

Maximum context (3.3): config.json gives max_seq_len = 512. That field counts tokens (patches), not time steps; read literally as
a step count it equals the registration's expected 512 for MOIRAI and the published input_chunk_length, and that is what is
used. Read as tokens it would allow (512 - ceil(h / patch)) * patch steps. Recorded in env_moirai.json.

CLI (MOIRAI environment only, never reads a test part):
  .moirai-venv/bin/python fm_moirai.py fetch   load at the pinned revision, hash, config maximum, pip freeze -> env_moirai.json
  .moirai-venv/bin/python fm_moirai.py time    seconds per 1,000 windows at h = 24 for patch 32 and 64, peak GPU MB
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fm_infer as F  # noqa: E402  (context, LEVELS, sha256_file, GPU guard; imports no model library at module level)

NAME = "moirai_zs"
M = F.MODELS[NAME]
ENV_PATH = HERE / "env_moirai.json"
PATCHES = (32, 64)
_LOADED: dict = {}


def _read_env() -> dict:
    if not ENV_PATH.exists():
        raise RuntimeError(f"{ENV_PATH} missing: run `fm_moirai.py fetch` first (3.1)")
    return json.loads(ENV_PATH.read_text())


def config_max_context() -> dict:
    """3.3: max_seq_len of config.json at the pinned revision (see module docstring for the unit)."""
    cfg = json.loads(F._hub_file(NAME, "config.json").read_text())
    return {
        "max_context": int(cfg["max_seq_len"]),
        "source": "config.json max_seq_len (a token count, used as steps)",
        "patch_sizes": cfg.get("patch_sizes"),
    }


def max_context(h) -> int:
    return int(_read_env()["model"]["context"]["max_context"])


def check_weights() -> dict:
    """3.1: every weight hash of env_rev1.json (fm_infer.check_weights) and the MOIRAI weight file of env_moirai.json."""
    seen = F.check_weights()  # in this environment the default list includes moirai_zs
    assert any(k.startswith(NAME + "/") for k in seen)
    return seen


def _module():
    if "module" not in _LOADED:
        from uni2ts.model.moirai import MoiraiModule

        F._gpu_guard()
        _LOADED["module"] = (
            MoiraiModule.from_pretrained(M["repo"], revision=M["rev"])
            .to(F.DEVICE)
            .eval()
        )
    return _LOADED["module"]


def _forecaster(h, L, patch, num_samples):
    """MoiraiForecast for one (h, context length, patch, samples); cached, it holds no state beyond the shared module."""
    from uni2ts.model.moirai import MoiraiForecast

    key = (h, L, patch, num_samples)
    if key not in _LOADED:
        _LOADED[key] = (
            MoiraiForecast(
                module=_module(),
                prediction_length=h,
                context_length=L,
                patch_size=patch,
                num_samples=num_samples,
                target_dim=1,
                feat_dynamic_real_dim=0,
                past_feat_dynamic_real_dim=0,
            )
            .to(F.DEVICE)
            .eval()
        )
    return _LOADED[key]


def _run(x, h, patch, num_samples, seed):
    """One window: x (L,) float32 context. Returns (num_samples, h) samples. The tensor's length is asserted."""
    L = len(x)
    f = _forecaster(h, L, patch, num_samples)
    past = torch.from_numpy(x.astype(np.float32))[None, :, None].to(F.DEVICE)
    assert past.shape == (1, L, 1), "context length given to the model"
    torch.manual_seed(seed)
    with torch.no_grad():
        s = f(
            past_target=past,
            past_observed_target=torch.ones_like(past, dtype=torch.bool),
            past_is_pad=torch.zeros((1, L), dtype=torch.bool, device=F.DEVICE),
        )
    s = s.float().cpu().numpy()
    if s.ndim == 4:
        s = s[..., 0]
    assert s.shape == (1, num_samples, h), s.shape
    return s[0]


def fit(spec, series, parts, h, seed):
    """Zero-shot: nothing to fit (3.4 choice of the patch is the caller's, on val-A)."""
    assert spec["model"] == NAME and int(spec["patch_size"]) in PATCHES
    return None


def predict(handle, spec, series, t_ends, h):
    """3.3/3.5: one call per window (seed reset), median and quantiles 0.1 ... 0.9 of the samples; reads series[: t + 1] only."""
    assert spec["model"] == NAME and handle is None
    patch, seed, ns = (
        int(spec["patch_size"]),
        int(spec.get("seed", 42)),
        int(spec.get("num_samples", 20)),
    )
    assert patch in PATCHES
    cap = max_context(h)
    t_ends = np.asarray(t_ends, dtype=np.int64)
    n = len(t_ends)
    q = np.zeros((n, len(F.LEVELS), h), np.float32)
    ctx_len = np.zeros(n, np.int64)
    for i, t in enumerate(t_ends):
        c = F.context(series, int(t), cap)
        assert (
            0 < len(c) == min(cap, len(F.context(series, int(t), 10**9)))
        ), f"context of window {t}"
        s = _run(c, h, patch, ns, seed)
        q[i] = np.quantile(s, F.LEVELS, axis=0)
        ctx_len[i] = len(c)
    assert np.isfinite(q).all() and np.all(np.diff(q, axis=1) >= 0)
    return {"p": q[:, F.LEVELS.index(0.5)].copy(), "q": q, "ctx_len": ctx_len}


# ----------------------------------------------------------------------------- CLI


def fetch():
    mod = _module()
    shas = {f: F.sha256_file(F._hub_file(NAME, f)) for f in M["files"]}
    import importlib.metadata as md

    env = {
        "registration": "submission/paper_a/contract/REPAIR_PREREG_REV1.md 3.1, 3.3",
        "python": sys.executable,
        "device": torch.cuda.get_device_name(0),
        "model": {
            "name": NAME,
            "repo": M["repo"],
            "revision": M["rev"],
            "weights_sha256": shas,
            "context": config_max_context(),
            "dtype": sorted(
                {str(p.dtype).replace("torch.", "") for p in mod.parameters()}
            ),
            "device": F.DEVICE,
            "num_samples_default": 20,
            "patch_sizes_allowed": list(PATCHES),
        },
        "libraries": {
            p: md.version(p)
            for p in [
                "torch",
                "uni2ts",
                "numpy",
                "pandas",
                "pyarrow",
                "scipy",
                "gluonts",
                "huggingface-hub",
                "safetensors",
            ]
        },
        "pip_freeze": subprocess.run(
            [sys.executable, "-m", "pip", "freeze"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.split("\n"),
        "timing": json.loads(ENV_PATH.read_text()).get("timing", {})
        if ENV_PATH.exists()
        else {},
    }
    ENV_PATH.write_text(json.dumps(env, indent=1) + "\n")
    print(json.dumps(env["model"], indent=1))


def time_all(h=24, n_win=1000):
    x, parts = F._cesnet_dev()
    t_ends = np.linspace(600, parts["valb"][1] - h - 1, n_win).astype(int)
    env = _read_env()
    for patch in PATCHES:
        _module()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        out = predict(None, {"model": NAME, "patch_size": patch}, x, t_ends, h)
        dt = time.time() - t0
        rec = {
            "h": h,
            "windows": n_win,
            "seconds": round(dt, 2),
            "seconds_per_1000": round(dt * 1000 / n_win, 2),
            "peak_gpu_mb": round(torch.cuda.max_memory_allocated() / 2**20),
            "ctx_len_max": int(out["ctx_len"].max()),
            "ctx_len_min": int(out["ctx_len"].min()),
        }
        env["timing"][f"patch{patch}"] = rec
        print(patch, rec, flush=True)
        ENV_PATH.write_text(json.dumps(env, indent=1) + "\n")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "fetch":
        fetch()
    elif cmd == "time":
        time_all()
    else:
        raise SystemExit(__doc__)
