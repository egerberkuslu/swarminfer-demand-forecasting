"""Foundation-model inference of REV1 (submission/paper_a/contract/REPAIR_PREREG_REV1.md, sections 3.1, 3.3, 3.5, 3.6, 3.7).

Interface of BUILD_SPEC.md (addendum of 7 December):
  fit(spec, series, parts, h, seed) -> handle      None for a zero-shot model; the Chronos-T5 LoRA variant fine-tunes on train,
                                                   picks and restores its best epoch on val-A (3.4)
  predict(handle, spec, series, t_ends, h) -> {"p": (n, h), "q": (n, 9, h) if the model gives quantiles,
                                               "p_mean": (n, h) if the model also gives a mean (3.5 sensitivity),
                                               "ctx_len": (n,) context lengths actually given to the model}
  check_weights(names=None)                         recomputes the sha256 of every weight file, raises on a difference (3.1)
spec is {"model": <name in MODELS>, ...}; MOIRAI takes "patch_size" (32 or 64, chosen by the caller on val-A).

Context (3.3): every window gets context(series, t, cap) with cap = max_context(name, h), the maximum read from the model's
configuration at the pinned revision (env_rev1.json), minus the horizon reservation the library itself enforces (FlowState,
TimesFM-2.5). No padding is added here; windows are grouped by context length so that a batch never mixes lengths. The model
call asserts on the length of the tensor it receives. Inside some libraries a context is still aligned to the patch size with
masked values (TimesFM, TiRex up to its 2048 training length, Bolt/Chronos-2 to 16-step patches); that is the model's own input
handling, not padding added by this module.

Batches: every model call has a fixed number of rows per model (MODELS[...]["batch"]); a short chunk is filled by repeating its
last context and those rows are dropped. Reason: the bf16 models (Chronos-Bolt, Chronos-2, TiRex's sLSTM cell) change their
output by up to 0.02 scaled units with the batch size; at a fixed batch size a window's forecast does not depend on the other
windows in its call (checked), so a forecast is a function of its context only. Exception: Chronos-T5 draws its 20 samples
from one random stream per call (seed reset per call), so its forecast also depends on the other windows of the call; it is
reproducible for the same t_ends. One window per call would remove that but costs 250 s per 1,000 windows. Models whose
contexts are mostly of distinct lengths (Chronos-2, TimesFM) use batch 1.

Point forecast (3.5): the median of the (sorted) quantiles; Chronos-T5 gives samples, its quantiles are taken from the 20
samples; TTM gives only a point forecast (no "q"). "p_mean" is the library's mean output for TiRex (the library returns the
0.5 quantile under that name), FlowState (weighted mean of its quantiles) and TimesFM-2.5 (its mean head); TimesFM-3.0 has no
mean output.

Code copied and changed from src/models/ (sota_2025.py, tsfm_2026.py, timesfm_model.py, chronos_model.py) and from
experiments/audit_2026-10-18/paper_a/a_q1/qfm.py: the wrappers there feed a 168-step window, pad short contexts, keep only one
output; here every model gets the 3.3 context and returns quantiles. TimesFM-2.5 is called through the official timesfm package
(same repository and revision darts pins) instead of darts, whose fixed input_chunk_length would need a model per context length.
The Chronos-T5 LoRA fine-tune is copied from chronos_model.py with a hand-written LoRA (peft is not installed in .tsfm-venv), a
val-A loss per epoch and best-epoch restore (3.4).

CLI (run by the builder or coordinator, never reads a test part):
  .tsfm-venv/bin/python fm_infer.py fetch    load every model once at its pinned revision, hash, check FM2_FROZEN, write env_rev1.json
  .tsfm-venv/bin/python fm_infer.py time     seconds per 1,000 windows at h = 24 on CESNET train/val-A/val-B, into env_rev1.json
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
ENV_PATH = HERE / "env_rev1.json"
ENV_MOIRAI = HERE / "env_moirai.json"
FM2_FROZEN = ROOT / "experiments/audit_2026-11-01/paper_a/eqfm2/FM2_FROZEN.json"
LEVELS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
GPU_LIMIT_BYTES = 6 * 1024**3
DEVICE = "cuda"

sys.path.insert(0, str(HERE))
from rev1_lib import context  # noqa: E402  (3.2/3.3 gap-free history ending at t)


# name: Hugging Face repository, pinned commit, weight files, loader kind, dtype on GPU, batch size (GPU < 6 GB)
MODELS = {
    "chronos_bolt_tiny": dict(
        repo="amazon/chronos-bolt-tiny",
        rev="a0e552de83495b5c28c14c71c374f3e33280b340",
        files=["model.safetensors"],
        kind="bolt",
        dtype="bfloat16",
        batch=32,
    ),
    "chronos_bolt_mini": dict(
        repo="amazon/chronos-bolt-mini",
        rev="251268337516a88e253628c43e1d26ec577b376b",
        files=["model.safetensors"],
        kind="bolt",
        dtype="bfloat16",
        batch=32,
    ),
    "chronos_bolt_small": dict(
        repo="amazon/chronos-bolt-small",
        rev="772f3d25d38aec6d914c8949dab4462e2d46f5d8",
        files=["model.safetensors"],
        kind="bolt",
        dtype="bfloat16",
        batch=32,
        fm2="bolt",
    ),
    "chronos_bolt_base": dict(
        repo="amazon/chronos-bolt-base",
        rev="5d9f166d69f47aef3401367a7b842e78fe97b121",
        files=["model.safetensors"],
        kind="bolt",
        dtype="bfloat16",
        batch=32,
    ),
    "chronos_zs": dict(
        repo="amazon/chronos-t5-small",
        rev="a971ba21945c4f1796b17a91fe69214b5f4ad472",
        files=["model.safetensors"],
        kind="t5",
        dtype="bfloat16",
        batch=16,
    ),
    "chronos_ft": dict(
        repo="amazon/chronos-t5-tiny",
        rev="29d808298f1a62493e7b9a5e08529d0d930fa189",
        files=["model.safetensors"],
        kind="t5",
        dtype="bfloat16",
        batch=16,
        finetune=True,
    ),
    "chronos2_zs": dict(
        repo="autogluon/chronos-2",
        rev="60088152a34e242427b44c3100014473a0157d53",
        files=["model.safetensors"],
        kind="chronos2",
        dtype="bfloat16",
        batch=1,
        fm2="chronos2",
    ),
    "chronos2_small_zs": dict(
        repo="autogluon/chronos-2-small",
        rev="ddec01313e50b6bc58ebaa92ede81bc24a3d9f9a",
        files=["model.safetensors"],
        kind="chronos2",
        dtype="bfloat16",
        batch=1,
    ),
    "tirex_zs": dict(
        repo="NX-AI/TiRex",
        rev="63c740922493f5fbe60b277609ec62babfba2762",
        files=["model.ckpt"],
        kind="tirex",
        dtype="float32",
        batch=32,
        fm2="tirex",
    ),
    "flowstate_zs": dict(
        repo="ibm-granite/granite-timeseries-flowstate-r1",
        rev="b80e0f1b1c2d90edebe3d4f243ad046a3f935daa",
        files=["model.safetensors"],
        kind="flowstate",
        dtype="float32",
        batch=8,
    ),
    "timesfm_zs": dict(
        repo="google/timesfm-2.5-200m-pytorch",
        rev="1d952420fba87f3c6dee4f240de0f1a0fbc790e3",
        files=["model.safetensors"],
        kind="timesfm25",
        dtype="float32",
        batch=1,
    ),
    "timesfm3_zs": dict(
        repo="google/timesfm-3.0-pytorch",
        rev="297aa8f81ab7e152fa70c00de64e2da596d50572",
        files=["model.safetensors"],
        kind="timesfm3",
        dtype="float32",
        batch=1,
    ),
    "ttm_zs": dict(
        repo="ibm-granite/granite-timeseries-ttm-r2",
        rev="d6a79570cac0f33d526601cd3a0fc7c80a8f9a2f",
        files=["model.safetensors"],
        kind="ttm",
        dtype="float32",
        batch=64,
    ),
    "moirai_zs": dict(
        repo="Salesforce/moirai-1.1-R-small",
        rev="0c24ab99db2c1a70ea2a0fc03bf113329772ac64",
        files=["model.safetensors"],
        kind="moirai",
        dtype="float32",
        batch=16,
        unavailable="uni2ts needs torch < 2.5: runs in Z/.moirai-venv through fm_moirai.py",
    ),
}
AVAILABLE = [n for n, m in MODELS.items() if "unavailable" not in m]


# ----------------------------------------------------------------------------- environment, weights, context maxima (3.1, 3.3)


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def _hub_file(name, filename, local_only=True):
    from huggingface_hub import hf_hub_download

    m = MODELS[name]
    return Path(
        hf_hub_download(
            m["repo"], filename, revision=m["rev"], local_files_only=local_only
        )
    )


def _read_env() -> dict:
    if not ENV_PATH.exists():
        raise RuntimeError(f"{ENV_PATH} missing: run `fm_infer.py fetch` first (3.1)")
    return json.loads(ENV_PATH.read_text())


def config_max_context(name) -> dict:
    """3.3: the maximum context as the configuration at the pinned revision gives it, with where it was read."""
    m = MODELS[name]
    if m["kind"] == "tirex":
        ck = torch.load(
            _hub_file(name, "model.ckpt"), map_location="cpu", weights_only=True
        )
        return {
            "max_context": int(ck["hyper_parameters"]["train_ctx_len"]),
            "source": "model.ckpt hyper_parameters.train_ctx_len",
        }
    cfg = json.loads(_hub_file(name, "config.json").read_text())
    if "chronos_config" in cfg:
        return {
            "max_context": int(cfg["chronos_config"]["context_length"]),
            "source": "config.json chronos_config.context_length",
        }
    if (
        m["kind"] == "timesfm3"
    ):  # config.json has no context field; the library constant is the only maximum
        from timesfm3 import timesfm3_forecaster as tf3

        return {
            "max_context": int(tf3._MAX_CONTEXT_LENGTH),
            "source": "timesfm3.timesfm3_forecaster._MAX_CONTEXT_LENGTH (config.json has none)",
        }
    out = {
        "max_context": int(cfg["context_length"]),
        "source": "config.json context_length",
    }
    if m["kind"] == "flowstate":
        out["decoder_patch_len"] = int(cfg["decoder_patch_len"])
    if m["kind"] == "timesfm25":
        out["horizon_length"] = int(cfg["horizon_length"])
    return out


def max_context(name, h) -> int:
    """3.3 cap for one model and horizon: the configured maximum, less what the library reserves for the horizon so that it
    never truncates the context we pass (FlowState: context_length - max(0, h - decoder_patch_len); TimesFM-2.5: context +
    horizon rounded up to its 128-step output patch must not exceed context_length)."""
    e = _read_env()["models"][name]["context"]
    c = e["max_context"]
    if MODELS[name]["kind"] == "flowstate":
        return c - max(0, h - e["decoder_patch_len"])
    if MODELS[name]["kind"] == "timesfm25":
        return c - math.ceil(h / e["horizon_length"]) * e["horizon_length"]
    return c


def check_weights(names=None) -> dict:
    """3.1: recompute the sha256 of every weight file of the pinned revisions and compare with env_rev1.json and, for
    Chronos-Bolt-small, Chronos-2 and TiRex, with eqfm2/FM2_FROZEN.json. Raises RuntimeError on any difference.
    Called from the MOIRAI environment (uni2ts importable), the default also covers moirai_zs, whose record is in
    env_moirai.json.
    """
    env = _read_env()
    fm2 = json.loads(FM2_FROZEN.read_text())["weights_sha256"]
    if names is None:
        names = list(env["models"])
        if importlib.util.find_spec("uni2ts") is not None:
            names.append("moirai_zs")
    names = list(names)
    if "moirai_zs" in names:
        env["models"]["moirai_zs"] = json.loads(ENV_MOIRAI.read_text())["model"]
    bad, seen = [], {}
    for n in names:
        rec = env["models"][n]
        for fname, want in rec["weights_sha256"].items():
            try:
                got = sha256_file(_hub_file(n, fname))
            except (
                Exception
            ) as ex:  # file missing from the cache counts as a difference
                bad.append(f"{n}/{fname}: {type(ex).__name__}")
                continue
            seen[f"{n}/{fname}"] = got
            if got != want:
                bad.append(f"{n}/{fname}: {got} != env {want}")
        key = MODELS[n].get("fm2")
        if key and rec["weights_sha256"][MODELS[n]["files"][0]] != fm2[key]:
            bad.append(f"{n}: env hash differs from FM2_FROZEN[{key}]")
    if bad:
        raise RuntimeError("weight hash check failed (3.1): " + "; ".join(bad))
    return seen


# ----------------------------------------------------------------------------- model loading


_LOADED: dict = {}


def _gpu_guard():
    """Other builders share the GPU: cap this process at 6 GB."""
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, GPU_LIMIT_BYTES / total), 0)


def _dtype(name):
    return getattr(torch, MODELS[name]["dtype"])


def _load(name):
    """Load through the library's own loader at the pinned revision (downloads on first use). One model in memory at a time."""
    if name in _LOADED:
        return _LOADED[name]
    m = MODELS[name]
    if "unavailable" in m:
        raise NotImplementedError(f"{name}: {m['unavailable']}")
    _LOADED.clear()
    torch.cuda.empty_cache()
    _gpu_guard()
    k, repo, rev = m["kind"], m["repo"], m["rev"]
    if k == "bolt":
        from chronos import ChronosBoltPipeline

        obj = ChronosBoltPipeline.from_pretrained(
            repo, revision=rev, device_map=DEVICE, dtype=_dtype(name)
        )
    elif k == "t5":
        from chronos import ChronosPipeline

        obj = ChronosPipeline.from_pretrained(
            repo, revision=rev, device_map=DEVICE, dtype=_dtype(name)
        )
    elif k == "chronos2":
        from chronos import Chronos2Pipeline

        obj = Chronos2Pipeline.from_pretrained(
            repo, revision=rev, device_map=DEVICE, dtype=_dtype(name)
        )
    elif k == "tirex":
        from tirex import load_model

        obj = load_model(repo, device=DEVICE, hf_kwargs={"revision": rev})
    elif k == "flowstate":
        from tsfm_public import FlowStateForPrediction

        obj = (
            FlowStateForPrediction.from_pretrained(repo, revision=rev).to(DEVICE).eval()
        )
    elif k == "timesfm25":
        import timesfm

        obj = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
            repo, revision=rev, torch_compile=False
        )
        obj.model.to(DEVICE).eval()
        obj._compiled_for = None
    elif k == "timesfm3":
        import timesfm

        obj = timesfm.TimesFM3Forecaster.from_pretrained(
            repo, device=DEVICE, revision=rev, per_core_batch_size=m["batch"]
        )
    elif k == "ttm":
        from tsfm_public import TinyTimeMixerForPrediction

        obj = (
            TinyTimeMixerForPrediction.from_pretrained(repo, revision=rev)
            .to(DEVICE)
            .eval()
        )
    else:
        raise ValueError(k)
    _LOADED[name] = obj
    return obj


def _torch_module(name, obj):
    k = MODELS[name]["kind"]
    if k in ("bolt", "t5", "chronos2"):
        return obj.model
    if k == "timesfm25":
        return obj.model
    if k == "timesfm3":
        return obj.model
    return obj


# ----------------------------------------------------------------------------- one call per batch of equal-length contexts


def _run(name, obj, X, h, seed):
    """X (B, L) float32 contexts of one length. Returns dict with q (B, 9, h) [and p_mean (B, h)] or p (B, h) for TTM."""
    B, L = X.shape
    k = MODELS[name]["kind"]
    with torch.no_grad():
        if k == "bolt":
            t = torch.from_numpy(X)
            assert t.shape == (B, L), "context length given to the model"
            q, _ = obj.predict_quantiles(
                t, prediction_length=h, quantile_levels=list(LEVELS)
            )
            return {"q": q.float().numpy().transpose(0, 2, 1)}
        if k == "t5":
            t = torch.from_numpy(X)
            assert (
                t.shape == (B, L) and L <= obj.tokenizer.config.context_length
            ), "context length given to the model"
            torch.manual_seed(seed)
            s = obj.predict(
                t, prediction_length=h, num_samples=20, limit_prediction_length=False
            )
            s = s.float().cpu().numpy()  # (B, 20, h)
            assert s.shape == (B, 20, h)
            return {"q": np.quantile(s, LEVELS, axis=1).transpose(1, 0, 2)}
        if k == "chronos2":
            ts = [torch.from_numpy(r) for r in X]
            assert all(x.shape == (L,) for x in ts), "context length given to the model"
            qs, _ = obj.predict_quantiles(
                ts, prediction_length=h, quantile_levels=list(LEVELS), batch_size=B
            )
            return {
                "q": np.stack([x.float().cpu().numpy()[0].T for x in qs])
            }  # (n_var, h, 9) -> (9, h)
        if k == "tirex":
            t = torch.from_numpy(X)
            assert (
                t.shape == (B, L) and L <= obj.config.train_ctx_len
            ), "context length given to the model"
            q, mean = obj.forecast(context=t, prediction_length=h, batch_size=B)
            lv = list(obj.config.quantiles)
            q = q.float().cpu().numpy()[:, :h, [lv.index(x) for x in LEVELS]]
            return {
                "q": q.transpose(0, 2, 1),
                "p_mean": mean.float().cpu().numpy().reshape(B, h),
            }
        if k == "flowstate":
            # D14: the model transforms at length 2 L, and torch keeps the cuFFT plans of every length it has seen on the
            # GPU (up to 4096 per process). On traces whose windows all differ in length these plans exhausted the GPU
            # (CUFFT_ALLOC_FAILED, 10 December). A few plans cover one forward pass; a cached plan never changes a value.
            if torch.cuda.is_available():
                torch.backends.cuda.cufft_plan_cache.max_size = 8
            t = torch.from_numpy(X)[:, :, None].to(DEVICE)
            assert t.shape == (B, L, 1), "context length given to the model"
            o = obj(
                past_values=t,
                batch_first=True,
                scale_factor=1.0,
                prediction_length=h,
                prediction_type="mean",
            )
            q = o.quantile_outputs.float().cpu().numpy()  # (B, 9, h, 1)
            assert list(obj.config.quantiles) == list(LEVELS)
            return {
                "q": q[..., 0],
                "p_mean": o.prediction_outputs.float().cpu().numpy()[..., 0],
            }
        if k == "timesfm25":
            import timesfm

            ctx = (
                math.ceil(L / obj.model.p) * obj.model.p
            )  # library rounds the context to its 32-step patch (masked)
            if obj._compiled_for != (ctx, h, B):
                obj.compile(
                    timesfm.ForecastConfig(
                        max_context=ctx,
                        max_horizon=h,
                        per_core_batch_size=B,
                        normalize_inputs=True,
                        use_continuous_quantile_head=True,
                        force_flip_invariance=True,
                        infer_is_positive=True,
                        fix_quantile_crossing=True,
                    )
                )
                obj._compiled_for = (ctx, h, B)
            ins = [r.astype(np.float32) for r in X]
            assert all(len(r) == L for r in ins), "context length given to the model"
            _, full = obj.forecast(
                horizon=h, inputs=ins
            )  # (B, h, 10): mean, then 0.1 ... 0.9
            return {"q": full[:, :h, 1:].transpose(0, 2, 1), "p_mean": full[:, :h, 0]}
        if k == "timesfm3":
            ins = [r.astype(np.float32) for r in X]
            assert all(len(r) == L for r in ins), "context length given to the model"
            outs = list(obj.predict_batch(ins, horizon=h, return_quantiles=True))
            assert list(obj.config.quantiles) == list(LEVELS)
            return {
                "q": np.stack([np.asarray(o.quantiles, np.float32).T for o in outs])
            }  # (h, 9) -> (9, h)
        if k == "ttm":
            assert (
                L == obj.config.context_length
            ), f"TTM needs exactly {obj.config.context_length} points, got {L} (no padding, 3.3)"
            t = torch.from_numpy(X)[:, :, None].to(DEVICE)
            out = (
                obj(past_values=t).prediction_outputs.float().cpu().numpy()
            )  # (B, 96, 1)
            return {"p": out[:, :h, 0]}
    raise ValueError(k)


# ----------------------------------------------------------------------------- interface


def predict(handle, spec, series, t_ends, h):
    """3.3/3.5: forecasts of h steps after every t in t_ends, using series[: t + 1] only. Returns p (n, h) (median), q (n, 9, h)
    sorted along the level axis where the model gives quantiles, p_mean where it gives a mean, ctx_len (n,).
    """
    name = spec["model"]
    seed = int(handle["seed"]) if handle else int(spec.get("seed", 42))
    obj = handle["pipeline"] if handle else _load(name)
    cap = max_context(name, h)
    t_ends = np.asarray(t_ends, dtype=np.int64)
    ctxs = [context(series, int(t), cap) for t in t_ends]
    for t, c in zip(t_ends, ctxs):
        assert (
            len(c) == min(cap, len(context(series, int(t), 10**9))) and len(c) > 0
        ), f"context of window {t}"
    n, bs = len(ctxs), MODELS[name]["batch"]
    res = {}
    by_len = {}
    for i, c in enumerate(ctxs):
        by_len.setdefault(len(c), []).append(i)
    for L, ix in sorted(by_len.items()):
        assert 0 < L <= cap, f"context length {L} outside (0, {cap}]"
        for a in range(0, len(ix), bs):
            sel = ix[a : a + bs]
            X = np.stack([ctxs[i] for i in sel]).astype(np.float32)
            # Every call has exactly `bs` rows (the last context repeated, results dropped): bf16 kernels change with the
            # batch size, so a window's forecast must not depend on how many other windows share its call.
            X = np.concatenate([X, np.repeat(X[-1:], bs - len(sel), axis=0)])
            out = _run(name, obj, X, h, seed)
            for key, v in out.items():
                if key not in res:
                    res[key] = np.full((n,) + v.shape[1:], np.nan, np.float32)
                res[key][sel] = v[: len(sel)]
    if "q" in res:
        res["q"] = np.sort(
            res["q"], axis=1
        )  # monotone rearrangement of crossing quantiles (as eqfm2/qfm.Sorted)
        res["p"] = res["q"][:, LEVELS.index(0.5), :].copy()
        assert res["q"].shape == (n, len(LEVELS), h)
    assert res["p"].shape == (n, h)
    for key, v in res.items():
        assert np.isfinite(v).all(), f"{name}: non-finite {key}"
    res["ctx_len"] = np.array([len(c) for c in ctxs], np.int64)
    return res


def fit(spec, series, parts, h, seed):
    """Zero-shot models: None. chronos_ft: LoRA fine-tune on train windows, val-A loss per epoch, best epoch restored (3.4)."""
    name = spec["model"]
    if "unavailable" in MODELS[name]:
        raise NotImplementedError(f"{name}: {MODELS[name]['unavailable']}")
    if not MODELS[name].get("finetune"):
        return None
    return _finetune_t5(spec, series, parts, h, seed)


# ----------------------------------------------------------------------------- Chronos-T5 LoRA (copied from src/models/chronos_model.py)


class _LoRA(torch.nn.Module):
    """y = W x + (alpha / r) B A dropout(x) with W frozen; A, B in float32 (peft's LoRA, written out because peft is missing)."""

    def __init__(self, base, r, alpha, dropout):
        super().__init__()
        self.base = base
        self.A = torch.nn.Parameter(
            torch.empty(r, base.in_features, device=base.weight.device)
        )
        self.B = torch.nn.Parameter(
            torch.zeros(base.out_features, r, device=base.weight.device)
        )
        torch.nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = alpha / r
        self.drop = torch.nn.Dropout(dropout)

    def forward(self, x):
        out = self.base(x)
        return out + ((self.drop(x).float() @ self.A.T @ self.B.T) * self.scale).to(
            out.dtype
        )


def _t5_pairs(series, t_list, h, need, min_need=None):
    """(context, target) pairs with at least `min_need` (default `need`, a full context) gap-free past points and at least
    one observed target. D9: on GEANT min_need is 168 (D6); a shorter context is left-padded with NaN to `need` columns,
    which the Chronos tokenizer masks (attention mask 0, pad token), as the Chronos pipeline does for short contexts.
    """
    min_need = need if min_need is None else int(min_need)
    X, Y = [np.zeros((0, need), np.float32)], [np.zeros((0, h), np.float32)]
    for t in t_list:
        c = context(series, int(t), need)
        if len(c) < min_need:
            continue
        c = np.concatenate([np.full(need - len(c), np.nan), c])
        y = np.asarray(series[t + 1 : t + 1 + h], np.float32)
        if not np.isfinite(y).any():
            continue
        X.append(c[None].astype(np.float32))
        Y.append(y[None])
    return np.concatenate(X), np.concatenate(Y)


def _t5_loss(pipe, ctx, tgt, h, native_h):
    """Cross-entropy of the T5 tokens of the h targets (published loop); missing targets and the padding are masked."""
    tok = pipe.tokenizer
    pad = np.repeat(tgt[:, -1:], native_h - h, axis=1)
    tgt_pad = torch.from_numpy(np.concatenate([tgt, pad], axis=1))
    ids, mask, scale = tok.context_input_transform(torch.from_numpy(ctx))
    labels, _ = tok.label_input_transform(tgt_pad, scale)
    labels[:, h:] = -100
    labels[:, :h][~torch.isfinite(torch.from_numpy(tgt))] = -100
    out = pipe.model.model(
        input_ids=ids.to(DEVICE),
        attention_mask=mask.to(DEVICE),
        labels=labels.to(DEVICE),
    )
    return out.loss, int((labels != -100).sum())


def _finetune_t5(spec, series, parts, h, seed):
    """3.4 for the fine-tuned Chronos-T5: training pairs with targets inside train only (subsample of 512 as published,
    contexts of the model's full 512 gap-free points); val-A pairs with targets inside val-A (inputs may reach into train);
    epochs `finetune_epochs` (published 3), best val-A epoch restored. Raises if val-A yields no window.
    """
    from chronos import ChronosPipeline

    name = spec["model"]
    m = MODELS[name]
    _LOADED.clear()
    torch.cuda.empty_cache()
    _gpu_guard()
    torch.manual_seed(seed)
    pipe = ChronosPipeline.from_pretrained(
        m["repo"], revision=m["rev"], device_map=DEVICE, dtype=_dtype(name)
    )
    r, epochs, lr = (
        int(spec.get("lora_r", 8)),
        int(spec.get("finetune_epochs", 3)),
        float(spec.get("finetune_lr", 1e-4)),
    )
    native_h, need = int(pipe.tokenizer.config.prediction_length), int(
        pipe.tokenizer.config.context_length
    )
    assert h <= native_h
    t5 = pipe.model.model
    for p in t5.parameters():
        p.requires_grad_(False)
    lora = []
    for mod in t5.modules():
        if type(mod).__name__ == "T5Attention":
            for attr in ("q", "v"):
                wrapped = _LoRA(getattr(mod, attr), r, 2 * r, 0.05)
                setattr(mod, attr, wrapped)
                lora += [wrapped.A, wrapped.B]
    tr0, tr1 = parts["train"]
    va0, va1 = parts["vala"]
    min_need = int(
        spec.get("need_context", need)
    )  # D9: stage_common.need_for(trace), 168 on GEANT
    Xtr, Ytr = _t5_pairs(series, range(tr0, tr1 - h), h, need, min_need)
    Xva, Yva = _t5_pairs(series, range(va0 - 1, va1 - h), h, need, min_need)
    if len(Xva) == 0:
        raise RuntimeError(
            "val-A yields no window: no fit without early stopping (3.4)"
        )
    rng = np.random.default_rng(seed)
    sel = rng.choice(len(Xtr), size=min(len(Xtr), 512), replace=False)
    Xtr, Ytr = Xtr[sel], Ytr[sel]
    opt = torch.optim.AdamW(lora, lr=lr)
    best, best_state, losses = np.inf, None, []
    for ep in range(epochs):
        t5.train()
        order = rng.permutation(len(Xtr))
        for a in range(0, len(order), 4):
            b = order[a : a + 4]
            loss, _ = _t5_loss(pipe, Xtr[b], Ytr[b], h, native_h)
            opt.zero_grad()
            loss.backward()
            opt.step()
        t5.eval()
        tot, cnt = 0.0, 0
        with torch.no_grad():
            for a in range(0, len(Xva), 32):
                loss, k = _t5_loss(pipe, Xva[a : a + 32], Yva[a : a + 32], h, native_h)
                tot += float(loss) * k
                cnt += k
        losses.append(tot / cnt)
        if losses[-1] < best:
            best, best_state = losses[-1], [p.detach().clone() for p in lora]
    with torch.no_grad():
        for p, s in zip(lora, best_state):
            p.copy_(s)
    t5.eval()
    return {
        "pipeline": pipe,
        "seed": seed,
        "vala_loss": losses,
        "best_epoch": int(np.argmin(losses)) + 1,
        "n_train": len(Xtr),
        "n_vala": len(Xva),
    }


# ----------------------------------------------------------------------------- CLI: fetch and timing (never reads a test part)


def _pip_freeze():
    return subprocess.run(
        [sys.executable, "-m", "pip", "freeze"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split("\n")


def fetch():
    """Load every available model once through its library at the pinned revision (downloads), hash the weight files,
    compare the three FM2 hashes (stop on a difference), read the context maxima, write env_rev1.json.
    """
    fm2 = json.loads(FM2_FROZEN.read_text())["weights_sha256"]
    env = {
        "registration": "submission/paper_a/contract/REPAIR_PREREG_REV1.md 3.1, 3.3",
        "python": sys.executable,
        "device": torch.cuda.get_device_name(0),
        "models": {},
    }
    for name in AVAILABLE:
        m = MODELS[name]
        obj = _load(name)
        mod = _torch_module(name, obj)
        dt = sorted({str(p.dtype).replace("torch.", "") for p in mod.parameters()})
        shas = {f: sha256_file(_hub_file(name, f)) for f in m["files"]}
        if m.get("fm2") and shas[m["files"][0]] != fm2[m["fm2"]]:
            raise SystemExit(
                f"STOP: {name} weight sha256 {shas[m['files'][0]]} differs from FM2_FROZEN {fm2[m['fm2']]}"
            )
        env["models"][name] = {
            "repo": m["repo"],
            "revision": m["rev"],
            "weights_sha256": shas,
            "context": config_max_context(name),
            "dtype": dt,
            "device": DEVICE,
            "batch": m["batch"],
            "fm2_key_checked": m.get("fm2"),
        }
        print(name, shas, env["models"][name]["context"], dt, flush=True)
    env["not_built"] = {
        n: MODELS[n]["unavailable"] for n in MODELS if n not in AVAILABLE
    }
    env["not_built_pins"] = {
        n: {"repo": MODELS[n]["repo"], "revision": MODELS[n]["rev"]}
        for n in MODELS
        if n not in AVAILABLE
    }
    import importlib.metadata as md

    env["libraries"] = {
        p: md.version(p)
        for p in [
            "torch",
            "numpy",
            "chronos-forecasting",
            "tirex-ts",
            "timesfm",
            "granite-tsfm",
            "transformers",
            "huggingface_hub",
            "safetensors",
        ]
    }
    env["pip_freeze"] = _pip_freeze()
    old = json.loads(ENV_PATH.read_text()) if ENV_PATH.exists() else {}
    env["timing"] = old.get("timing", {})
    ENV_PATH.write_text(json.dumps(env, indent=1) + "\n")
    _LOADED.clear()


def _cesnet_dev():
    """CESNET development trace in scaled units (train mean and SD only) with the parts of 3.2; test is never touched."""
    import pandas as pd

    raw = pd.read_parquet(ROOT / "data/processed/cesnet.parquet")["value"].to_numpy(
        np.float64
    )
    n = len(raw)
    b = np.round(np.cumsum([0.60, 0.10, 0.15]) * n).astype(int)
    parts = {
        "train": (0, int(b[0])),
        "vala": (int(b[0]), int(b[1])),
        "valb": (int(b[1]), int(b[2])),
    }
    tr = raw[: b[0]]
    mu, sd = np.nanmean(tr), np.nanstd(tr)
    x = (raw[: b[2]] - mu) / sd  # truncated before the test part
    return x, parts


def time_all(names=None, h=24, n_win=1000):
    """Seconds per 1,000 windows at h = 24 (windows spread over train/val-A/val-B of CESNET, >= 512 past points), peak GPU MB."""
    x, parts = _cesnet_dev()
    t_ends = np.linspace(600, parts["valb"][1] - h - 1, n_win).astype(int)
    env = _read_env()
    for name in names or AVAILABLE:
        handle = None
        t_fit = 0.0
        if MODELS[name].get("finetune"):
            t0 = time.time()
            handle = fit({"model": name}, x, parts, h, 42)
            t_fit = time.time() - t0
        else:
            _load(name)
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        out = predict(handle, {"model": name}, x, t_ends, h)
        dt = time.time() - t0
        rec = {
            "h": h,
            "windows": n_win,
            "seconds": round(dt, 2),
            "seconds_per_1000": round(dt * 1000 / n_win, 2),
            "peak_gpu_mb": round(torch.cuda.max_memory_allocated() / 2**20),
            "ctx_len_max": int(out["ctx_len"].max()),
            "ctx_len_min": int(out["ctx_len"].min()),
            "q": "q" in out,
            "p_mean": "p_mean" in out,
        }
        if handle:
            rec.update(
                fit_seconds=round(t_fit, 1),
                best_epoch=handle["best_epoch"],
                vala_loss=handle["vala_loss"],
            )
        env["timing"][name] = rec
        print(name, rec, flush=True)
        ENV_PATH.write_text(json.dumps(env, indent=1) + "\n")
        del handle
        _LOADED.clear()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "fetch":
        fetch()
    elif cmd == "time":
        time_all(sys.argv[2:] or None)
    else:
        raise SystemExit(__doc__)
