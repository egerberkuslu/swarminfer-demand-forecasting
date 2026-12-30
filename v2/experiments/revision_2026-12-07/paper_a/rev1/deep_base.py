"""Deep baselines of REV1 (registration REPAIR_PREREG_REV1.md, sections 3.3 and 3.4).

Ten families: LSTM, GRU, TCN, N-BEATS, N-HiTS, TFT, TiDE, TSMixer, DLinear (darts 0.44.1)
and PatchTST (HuggingFace transformers). Interface of BUILD_SPEC.md (addendum):

    fit(spec, series, parts, h, seed) -> handle
    predict(handle, spec, series, t_ends, h) -> {"p": (n, h)[, "q": (n, 9, h)]}

Copies, with their changes, all from Z/src (unchanged there):
  * the darts constructor arguments of Z/src/models/deep_darts.py::_DartsBlockBase._make_kwargs
    and the subclass defaults (LSTM/GRU model name, TFT add_relative_index); changed: darts
    checkpointing of the best val-A epoch is switched on and that checkpoint is loaded after
    training (save_checkpoints=True, then the body of darts' fit(load_best=True) with
    weights_only=False, which torch 2.10 needs); a val-A series without a window raises
    instead of silently turning early stopping off (deep_darts.py lines 196 to 208).
  * the PatchTST network and training loop of Z/src/models/patchtst_hf.py; changed: the best
    epoch is the strictly lowest val-A loss (no 1e-6 margin), the point forecast is read from
    prediction_outputs (identical to generate() for the mse head).
The published hyper-parameters are read from Z/src/training/grid.py (MODEL_CONFIGS) and the
ABASE validation choices at h = 6 (Z/experiments/audit_2026-11-01/paper_a/abase/search/).
"""
from __future__ import annotations

import argparse
import copy
import itertools
import json
import logging
import os
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import pytorch_lightning as pl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

warnings.filterwarnings("ignore")
for _n in ("pytorch_lightning", "lightning", "darts", "lightning.pytorch"):
    logging.getLogger(_n).setLevel(logging.ERROR)

# Registration 3.4, in this order (the family index of the generator seed).
FAMILIES = [
    "lstm",
    "gru",
    "tcn",
    "nbeats",
    "nhits",
    "tft",
    "tide",
    "tsmixer",
    "dlinear",
    "patchtst",
]
# Development traces in the order of the published grid (run_abase.DATASETS).
DEV_TRACES = ["cesnet", "abilene", "geant", "nab_aws_cpu", "nab_twitter"]
BUDGET = {"batch_size": 64, "n_epochs": 30, "patience": 6}  # 3.4
SEARCH_H, SEARCH_SEED, N_CONFIGS = 6, 42, 12  # 3.4
LR_RANGE = (1e-4, 3e-3)
DEPTHS = [1, 2, 3]
DROPOUTS = [0.0, 0.1, 0.2, 0.3]
LOOKBACKS = [168, 512]
NEED_CONTEXT = 512  # 3.3: every scored window has 512 gap-free past points
QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
# width key and values of 3.4
WIDTH = {
    "lstm": ("hidden_dim", [32, 64, 128, 256]),
    "gru": ("hidden_dim", [32, 64, 128, 256]),
    "tcn": ("num_filters", [16, 32, 64]),
    "nbeats": ("layer_widths", [128, 256, 512]),
    "nhits": ("layer_widths", [128, 256, 512]),
    "tft": ("hidden_size", [16, 32, 64]),
    "tide": ("hidden_size", [64, 128, 256]),
    "tsmixer": ("hidden_size", [32, 64, 128]),
    "dlinear": ("kernel_size", [13, 25, 49]),
    "patchtst": ("d_model", [64, 128, 256]),
}
# depth keys ("layers, blocks or stacks" of 3.4); DLinear has no depth parameter
DEPTH = {
    "lstm": ("n_rnn_layers",),
    "gru": ("n_rnn_layers",),
    "tcn": ("num_layers",),
    "nbeats": ("num_blocks",),
    "nhits": ("num_blocks",),
    "tft": ("lstm_layers",),
    "tide": ("num_encoder_layers", "num_decoder_layers"),
    "tsmixer": ("num_blocks",),
    "dlinear": (),
    "patchtst": ("num_hidden_layers",),
}
ABASE_SEARCH = ROOT / "experiments/audit_2026-11-01/paper_a/abase/search"
_TRAIN_KEYS = ("input_chunk_length", "n_epochs", "batch_size", "lr", "patience")


def _device() -> str:
    """cuda when available; REV1_DEEP_DEVICE=cpu forces the CPU (tests)."""
    import torch

    want = os.environ.get("REV1_DEEP_DEVICE", "cuda")
    return "cuda" if want == "cuda" and torch.cuda.is_available() else "cpu"


# ------------------------------------------------------------ context helpers
# one copy, in stat_base.py (rev1_lib underneath)
from stat_base import (
    load_dev,
    scaled_rmse,
    segments,
    targets,
    window_ends,
)  # noqa: E402


def contexts(series: np.ndarray, t_ends, length: int) -> np.ndarray:
    """(n, length) float32 inputs; a window with fewer than `length` gap-free points raises."""
    from stat_base import contexts as _c

    return _c(series, t_ends, length).astype(np.float32)


def chunks(series: np.ndarray, start: int, end: int, min_len: int) -> list:
    """Gap-free pieces of series[start:end] of at least min_len points (stat_base.segments):
    every window of length min_len inside a piece has its inputs in [start, end) and its
    targets in [start + L, end), with inputs equal to rev1_lib.context at its origin."""
    return [v.astype(np.float32) for _, v in segments(series, start, end, min_len)]


# ------------------------------------------------------------ configurations
def published(family: str, trace_index: int) -> dict:
    """Configuration 1 of 3.4: the architecture of grid.MODEL_CONFIGS for the family, with
    the ABASE validation choice of that trace at h = 6 for the six families ABASE tuned,
    learning rate 1e-3 and lookback 168 (DEEP_DEFAULTS); the training budget is that of 3.4.
    """
    from src.training.grid import DEEP_DEFAULTS, MODEL_CONFIGS

    (base,) = [b for reg, var, b, _ in MODEL_CONFIGS if reg == family and var == family]
    base = copy.deepcopy(base)
    f = ABASE_SEARCH / f"{DEV_TRACES[trace_index]}_{family}_h{SEARCH_H}.json"
    if f.exists():
        base.update(json.loads(f.read_text())["chosen"])
    spec = {k: v for k, v in base.items() if k not in _TRAIN_KEYS}
    spec["lr"] = float(base.get("lr", DEEP_DEFAULTS["lr"]))
    spec["input_chunk_length"] = int(base.get("input_chunk_length", 168))
    return {"model": family, **spec}


def sample_configs(family: str, trace_index: int) -> list:
    """The twelve configurations of 3.4. Configuration 1 is published(); 2 to 12 come from
    numpy.random.default_rng(20261207 + family index): first a permutation of the discrete
    grid width x depth x dropout x lookback (without replacement; when the grid has fewer than
    11 points, DLinear with 6, further permutations are appended), the first 11 taken, then 11
    learning rates log-uniform on [1e-4, 3e-3]. The other hyper-parameters stay published.
    """
    fi = FAMILIES.index(family)
    rng = np.random.default_rng(20261207 + fi)
    wkey, widths = WIDTH[family]
    dkeys = DEPTH[family]
    drops = DROPOUTS if family != "dlinear" else [None]
    grid = list(
        itertools.product(widths, DEPTHS if dkeys else [None], drops, LOOKBACKS)
    )
    n = N_CONFIGS - 1
    order = rng.permutation(len(grid))
    while order.size < n:
        order = np.concatenate([order, rng.permutation(len(grid))])
    lrs = np.exp(rng.uniform(np.log(LR_RANGE[0]), np.log(LR_RANGE[1]), size=n))
    first = published(family, trace_index)
    out = [first]
    for k, gi in enumerate(order[:n]):
        w, d, dr, L = grid[gi]
        spec = dict(first)
        spec[wkey] = int(w)
        for dk in dkeys:
            spec[dk] = int(d)
        if dr is not None:
            spec["dropout"] = float(dr)
        spec["input_chunk_length"] = int(L)
        spec["lr"] = float(lrs[k])
        out.append(spec)
    return out


# ------------------------------------------------------------ darts families
def _darts_class(family: str):
    from darts.models import (
        BlockRNNModel,
        DLinearModel,
        NBEATSModel,
        NHiTSModel,
        TCNModel,
        TFTModel,
        TiDEModel,
        TSMixerModel,
    )

    return {
        "lstm": (BlockRNNModel, {"model": "LSTM"}),
        "gru": (BlockRNNModel, {"model": "GRU"}),
        "tcn": (TCNModel, {}),
        "nbeats": (NBEATSModel, {}),
        "nhits": (NHiTSModel, {}),
        "tft": (TFTModel, {"add_relative_index": True}),
        "tide": (TiDEModel, {}),
        "tsmixer": (TSMixerModel, {}),
        "dlinear": (DLinearModel, {}),
    }[family]


def _budget(spec: dict) -> dict:
    """3.4 budget; a spec may override it only for the unit tests."""
    return {k: int(spec.get(k, v)) for k, v in BUDGET.items()}


class ValLog(pl.Callback):
    """Records val_loss after each validation epoch (not the sanity check)."""

    def __init__(self):
        self.losses = []

    def on_validation_end(self, trainer, pl_module):
        if not trainer.sanity_checking and "val_loss" in trainer.callback_metrics:
            self.losses.append(float(trainer.callback_metrics["val_loss"]))


def _fit_darts(spec, train_ch, val_ch, h, seed, work_dir):
    from darts import TimeSeries
    from pytorch_lightning.callbacks.early_stopping import EarlyStopping

    fam = spec["model"]
    cls, fixed = _darts_class(fam)
    bud = _budget(spec)
    kw = {
        k: v
        for k, v in spec.items()
        if k not in ("model", "lr", "input_chunk_length") and k not in BUDGET
    }
    vlog = ValLog()
    dev = _device()
    model = cls(
        input_chunk_length=int(spec["input_chunk_length"]),
        output_chunk_length=int(h),
        batch_size=bud["batch_size"],
        n_epochs=bud["n_epochs"],
        optimizer_kwargs={"lr": float(spec["lr"])},
        random_state=int(seed),
        save_checkpoints=True,
        model_name="m",
        work_dir=work_dir,
        force_reset=True,
        pl_trainer_kwargs={
            "accelerator": "gpu" if dev == "cuda" else "cpu",
            "devices": 1,
            "enable_progress_bar": False,
            "enable_model_summary": False,
            "logger": False,
            "callbacks": [
                EarlyStopping(monitor="val_loss", patience=bud["patience"], mode="min"),
                vlog,
            ],
        },
        **fixed,
        **kw,
    )
    tr = [TimeSeries.from_values(c) for c in train_ch]
    va = [TimeSeries.from_values(c) for c in val_ch]
    model.fit(series=tr, val_series=va, verbose=False)
    ck = model.trainer.checkpoint_callback
    assert ck is not None and ck.best_model_path, "no best checkpoint"
    # what fit(load_best=True) does in darts 0.44.1 (TorchForecastingModel._train), with
    # weights_only=False because torch 2.10 refuses darts' own checkpoint otherwise; the file
    # is the one this fit just wrote
    model.model = model._load_from_checkpoint(ck.best_model_path, weights_only=False)
    return model, vlog.losses, os.path.basename(ck.best_model_path)


def _predict_darts(model, spec, X, h):
    from darts import TimeSeries

    ts = [TimeSeries.from_values(x) for x in X]
    if (
        spec["model"] == "tft"
    ):  # quantile head: median as the point forecast (3.5 style)
        pr = model.predict(
            n=h,
            series=ts,
            predict_likelihood_parameters=True,
            batch_size=512,
            verbose=False,
        )
        qs = list(model.likelihood.quantiles)
        idx = [qs.index(q) for q in QUANTILES]
        Q = np.stack([np.asarray(s.values(), dtype=np.float64)[:, idx].T for s in pr])
        return {"p": Q[:, QUANTILES.index(0.5), :], "q": Q}
    pr = model.predict(n=h, series=ts, batch_size=512, verbose=False)
    return {"p": np.stack([np.asarray(s.values(), dtype=np.float64)[:, 0] for s in pr])}


# ------------------------------------------------------------ PatchTST
def _windows(ch: list, L: int, h: int):
    X, Y = [], []
    for c in ch:
        w = np.lib.stride_tricks.sliding_window_view(c, L + h)
        X.append(w[:, :L])
        Y.append(w[:, L:])
    return np.concatenate(X).astype(np.float32), np.concatenate(Y).astype(np.float32)


def _fit_patchtst(spec, train_ch, val_ch, h, seed):
    """Copy of patchtst_hf.PatchTSTForecaster._build/_fit_arrays (see module docstring)."""
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from transformers import PatchTSTConfig, PatchTSTForPrediction

    L = int(spec["input_chunk_length"])
    bud = _budget(spec)
    dev = torch.device(_device())
    d_model = int(spec.get("d_model", 64))
    dropout = float(spec.get("dropout", 0.1))
    torch.manual_seed(int(seed))
    cfg = PatchTSTConfig(
        num_input_channels=1,
        context_length=L,
        prediction_length=int(h),
        patch_length=int(spec.get("patch_length", 16)),
        patch_stride=int(spec.get("patch_stride", 8)),
        d_model=d_model,
        num_attention_heads=int(spec.get("num_attention_heads", 4)),
        num_hidden_layers=int(spec.get("num_hidden_layers", 3)),
        ffn_dim=int(spec.get("ffn_dim", max(64, d_model * 4))),
        dropout=dropout,
        attention_dropout=dropout,
        num_targets=1,
        scaling="std",
        loss="mse",
    )
    model = PatchTSTForPrediction(cfg).to(dev)
    Xt, Yt = _windows(train_ch, L, h)
    Xv, Yv = _windows(val_ch, L, h)
    t3 = lambda a: torch.from_numpy(a).unsqueeze(-1)  # noqa: E731
    tl = DataLoader(
        TensorDataset(t3(Xt), t3(Yt)), batch_size=bud["batch_size"], shuffle=True
    )
    vl = DataLoader(TensorDataset(t3(Xv), t3(Yv)), batch_size=bud["batch_size"])
    opt = torch.optim.AdamW(model.parameters(), lr=float(spec["lr"]), weight_decay=1e-5)
    best, best_state, wait, losses = float("inf"), None, bud["patience"], []
    for _ in range(bud["n_epochs"]):
        model.train()
        for xb, yb in tl:
            opt.zero_grad()
            out = model(past_values=xb.to(dev), future_values=yb.to(dev))
            out.loss.backward()
            opt.step()
        model.eval()
        s, n = 0.0, 0
        with torch.no_grad():
            for xb, yb in vl:
                out = model(past_values=xb.to(dev), future_values=yb.to(dev))
                s += float(out.loss.item()) * xb.size(0)
                n += xb.size(0)
        losses.append(s / n)
        if losses[-1] < best:
            best, wait = losses[-1], bud["patience"]
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
        else:
            wait -= 1
            if wait <= 0:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, losses


def _predict_patchtst(model, X, h):
    import torch

    dev = next(model.parameters()).device
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 512):
            xb = torch.from_numpy(X[i : i + 512]).unsqueeze(-1).to(dev)
            out.append(model(past_values=xb).prediction_outputs[..., 0].cpu().numpy())
    return {"p": np.concatenate(out).astype(np.float64)}


# ------------------------------------------------------------ interface
def fit(spec: dict, series: np.ndarray, parts: dict, h: int, seed: int) -> dict:
    """Train on train, early-stop and restore the best epoch on val-A preceded by the last
    L points of train (3.4). Raises if val-A yields no window (3.4)."""
    fam, L = spec["model"], int(spec["input_chunk_length"])
    assert fam in FAMILIES and np.asarray(series).ndim == 1
    tr0, tr1 = parts["train"]
    va0, va1 = parts["vala"]
    train_ch = chunks(series, tr0, tr1, L + h)
    val_ch = chunks(series, va0 - L, va1, L + h)
    if not train_ch:
        raise RuntimeError(f"{fam}: train yields no window of {L}+{h} points")
    if not val_ch:
        raise RuntimeError(f"{fam}: val-A yields no window of {L}+{h} points")
    t0 = time.perf_counter()
    if fam == "patchtst":
        model, losses = _fit_patchtst(spec, train_ch, val_ch, h, seed)
        ckpt = None
    else:
        with tempfile.TemporaryDirectory(prefix="rev1_deep_") as wd:
            model, losses, ckpt = _fit_darts(spec, train_ch, val_ch, h, seed, wd)
    assert losses and np.all(np.isfinite(losses)), f"{fam}: no finite val-A loss"
    return {
        "model": model,
        "val_losses": [float(v) for v in losses],
        "best_epoch": int(np.argmin(losses)),
        "epochs_run": len(losses),
        "best_checkpoint": ckpt,
        "fit_seconds": time.perf_counter() - t0,
        "n_val_windows": int(sum(len(c) - L - h + 1 for c in val_ch)),
    }


def predict(handle: dict, spec: dict, series: np.ndarray, t_ends, h: int) -> dict:
    """Forecasts of the windows ending at t_ends from rev1_lib.context(series, t, L)."""
    L = int(spec["input_chunk_length"])
    X = contexts(series, t_ends, L)
    if spec["model"] == "patchtst":
        out = _predict_patchtst(handle["model"], X, h)
    else:
        out = _predict_darts(handle["model"], spec, X, h)
    assert out["p"].shape == (len(t_ends), h) and np.all(np.isfinite(out["p"]))
    return out


def fit_predict(spec, series, parts, h, seed, t_ends) -> dict:
    """One picklable job for parallel.py: fit, then predict; returns arrays and metadata."""
    hd = fit(spec, series, parts, h, seed)
    t0 = time.perf_counter()
    out = predict(hd, spec, series, t_ends, h)
    meta = {k: v for k, v in hd.items() if k != "model"}
    meta["predict_seconds"] = time.perf_counter() - t0
    return {**out, "meta": meta}


def search(family: str, trace_index: int, series, parts, h=SEARCH_H, seed=SEARCH_SEED):
    """3.4: the twelve configurations at h = 6 and seed 42, scored by scaled RMSE on the
    val-A windows with 512 gap-free past points (3.3); ties go to the earlier draw. A
    configuration whose fit raises is recorded and not chosen."""
    cfgs = sample_configs(family, trace_index)
    tv = window_ends(series, parts, "vala", h, NEED_CONTEXT)
    if tv.size == 0:
        raise RuntimeError("val-A has no scored window")
    y = targets(series, tv, h)
    rows = []
    for i, spec in enumerate(cfgs):
        try:
            r = fit_predict(spec, series, parts, h, seed, tv)
            rows.append(
                {
                    "config": i + 1,
                    "spec": spec,
                    "vala_rmse": scaled_rmse(y, r["p"]),
                    **r["meta"],
                }
            )
        except Exception as e:  # noqa: BLE001
            rows.append(
                {
                    "config": i + 1,
                    "spec": spec,
                    "vala_rmse": float("inf"),
                    "error": repr(e),
                }
            )
    ok = [r for r in rows if np.isfinite(r["vala_rmse"])]
    if not ok:
        raise RuntimeError(f"{family}: every configuration failed")
    best = min(ok, key=lambda r: r["vala_rmse"])  # min keeps the first of equal values
    return {
        "family": family,
        "trace_index": trace_index,
        "h": h,
        "seed": seed,
        "n_vala_windows": int(tv.size),
        "chosen": best["spec"],
        "chosen_config": best["config"],
        "rows": rows,
    }


def seeds() -> list:
    """The published list of five seeds (grid.seeds_for on config/config.yaml)."""
    import yaml
    from src.training.grid import seeds_for

    cfg = yaml.safe_load((ROOT / "config/config.yaml").read_text())
    return seeds_for(True, [int(s) for s in cfg["seeds"]])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["configs", "search"])
    ap.add_argument("--family", required=True, choices=FAMILIES)
    ap.add_argument("--trace", default="cesnet", choices=DEV_TRACES)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    ti = DEV_TRACES.index(a.trace)
    if a.cmd == "configs":
        res = sample_configs(a.family, ti)
        for i, c in enumerate(res, 1):
            print(i, json.dumps(c, sort_keys=True))
    else:
        if os.environ.get("REV1_STAGE") == "test":
            raise SystemExit("search reads train and val-A only")
        series, parts = load_dev(a.trace)
        res = search(a.family, ti, series, parts)
        print(
            json.dumps(
                {k: res[k] for k in ("family", "chosen_config", "chosen")},
                sort_keys=True,
            )
        )
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
