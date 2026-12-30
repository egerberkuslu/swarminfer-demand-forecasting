"""Learned-weight mixture rules CHA-L and CHA-LR under protocol v3.

Clarification C31 of DEVIATIONS_REV1.md: the two learned-weight variants of
the benchmark are rerun as further mixture rules on the saved forecasts of the
two experts. The gate keeps the published inputs, architecture and training
settings, is trained on the first 80 per cent of the val-B rows (time order),
stopped on the last 20 per cent with the best epoch restored, and applied to
the test rows. Targets missing in the raw data are masked in the loss (3.2).

    CHA-L   = Z/src/models/cha_hybrid_v4.py      (grid.py "cha_hybrid_v4")
    CHA-LR  = Z/src/models/cha_hybrid_v4_fix.py  (grid.py "cha_hybrid_v4_fix")

Both mix as  alpha(x) * dec + (1 - alpha(x)) * fm  with alpha(x) = sigmoid(MLP(phi(x))),
phi the 8 published features of the 168-point scaled lookback window, so the
weight lies in [0, 1]. Training is full batch on CPU with Adam.

Difference from the published code, all imposed by C31 or 3.2:
* CHA-L was trained on the whole validation set and stopped on its own
  training loss (cha_hybrid_v4.py lines 158-176); here it is trained on the
  first 80 % and stopped on the last 20 % of the val-B rows, with the loop of
  cha_hybrid_v4_fix.py (held-out MSE after each step, improvement > 1e-6).
* The fit rows are val-B windows (published: the validation split, which also
  stopped the residual LSTM) and the lookback is the causally filled context
  of rev1_lib (published: the time-interpolated series).
* The squared error is averaged over observed targets only (published: all
  targets, none of them missing after interpolation).
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

PERIOD = 24
CUT_FRAC = 0.8  # published val_holdout_frac 0.2 (cha_hybrid_v4_fix.py line 63)
MIN_DELTA = 1e-6  # published improvement threshold (v4 line 167, v4_fix line 113)

# published settings, grid.py MODEL_CONFIGS entries "cha_hybrid_v4" and
# "cha_hybrid_v4_fix" ("alpha_mlp" blocks), with the classes' defaults
SETTINGS = {
    "cha_l": {
        "hidden": 16,
        "epochs": 300,
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "patience": 30,
    },
    "cha_lr": {
        "hidden": 8,
        "epochs": 500,
        "lr": 1e-3,
        "weight_decay": 5e-3,
        "patience": 30,
    },
}

# internal test flag: switches the best-epoch restore off
_RESTORE_BEST = True


# COPY of Z/src/models/cha_hybrid_v4.py::_context_features (line 48), unchanged.
def _context_features(X: np.ndarray, stl_period: int = 24) -> np.ndarray:
    """Map a batch of lookbacks (N, L) to features (N, F).

    All features are normalisation-invariant w.r.t. the StandardScaler
    used at preprocessing (mean ≈ 0, std ≈ 1 globally), so the MLP can
    transfer across datasets without re-training.
    """
    X = np.asarray(X, dtype=np.float64)
    N, L = X.shape
    out = np.zeros((N, 8), dtype=np.float32)
    out[:, 0] = X.mean(axis=1)
    out[:, 1] = X.std(axis=1)
    t = np.arange(L, dtype=np.float64)
    t_mean = t.mean()
    t_var = ((t - t_mean) ** 2).sum() + 1e-12
    out[:, 2] = ((X - X.mean(axis=1, keepdims=True)) * (t - t_mean)).sum(axis=1) / t_var
    last_n = min(stl_period, L)
    out[:, 3] = X[:, -1] - X[:, -last_n:].mean(axis=1)
    pred_line = X.mean(axis=1, keepdims=True) + (t - t_mean) * out[:, 2:3]
    out[:, 4] = (X - pred_line).var(axis=1)
    out[:, 5] = float((L - 1) % stl_period) / float(max(stl_period - 1, 1))
    out[:, 6] = X[:, -last_n:].max(axis=1) - X[:, -last_n:].min(axis=1)
    if L > stl_period + 4:
        a = X[:, stl_period:]
        b = X[:, :-stl_period]
        am = a.mean(axis=1, keepdims=True)
        bm = b.mean(axis=1, keepdims=True)
        num = ((a - am) * (b - bm)).mean(axis=1)
        den = a.std(axis=1) * b.std(axis=1) + 1e-12
        out[:, 7] = num / den
    return out


# COPY of Z/src/models/cha_hybrid_v4.py::_AlphaMLP (line 87), unchanged: CHA-L.
class _AlphaMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


# COPY of Z/src/models/cha_hybrid_v4_fix.py::_AlphaMLPSmall (line 34), unchanged: CHA-LR.
class _AlphaMLPSmall(nn.Module):
    """Single hidden layer, 8 units."""

    def __init__(self, in_dim: int, hidden: int = 8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def _masked_mse(a, dec, fm, y, m):
    mix = a.unsqueeze(-1) * dec + (1.0 - a.unsqueeze(-1)) * fm
    return (((mix - y) ** 2) * m).sum() / m.sum()


def fit_gate(kind, feat, dec, fm, y, seed):
    """Train one gate (C31): first 80 % of the fit rows for the optimiser, last
    20 % for early stopping, best epoch restored. Loop of cha_hybrid_v4_fix.py
    lines 97-124 with the masked loss. Returns (model, info)."""
    cfg = SETTINGS[kind]
    n = len(feat)
    cut = max(
        int(n * CUT_FRAC), 8
    )  # published: chronological split, max(int(n*0.8), 8)
    m = np.isfinite(y)
    if cut >= n or not m[:cut].any() or not m[cut:].any():
        raise ValueError(
            f"learned_gate: {n} fit rows give no observed target on one side of the 80/20 cut"
        )

    def t(a):
        return torch.as_tensor(np.asarray(a, np.float32))

    yz = np.where(m, y, 0.0)
    tr = [t(x[:cut]) for x in (feat, dec, fm, yz, m)]
    ho = [t(x[cut:]) for x in (feat, dec, fm, yz, m)]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        cls = _AlphaMLP if kind == "cha_l" else _AlphaMLPSmall
        mlp = cls(feat.shape[1], cfg["hidden"])
    opt = torch.optim.Adam(
        mlp.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    best, best_state, best_ep, n_bad, curve = float("inf"), None, -1, 0, []
    for ep in range(cfg["epochs"]):
        mlp.train()
        opt.zero_grad()
        loss = _masked_mse(mlp(tr[0]), *tr[1:])
        loss.backward()
        opt.step()
        mlp.eval()
        with torch.no_grad():
            ho_mse = float(_masked_mse(mlp(ho[0]), *ho[1:]))
        curve.append(ho_mse)
        if ho_mse < best - MIN_DELTA:
            best, best_ep, n_bad = ho_mse, ep, 0
            best_state = {k: v.detach().clone() for k, v in mlp.state_dict().items()}
        else:
            n_bad += 1
            if n_bad >= cfg["patience"]:
                break
    if _RESTORE_BEST and best_state is not None:
        mlp.load_state_dict(best_state)
    mlp.eval()
    return mlp, {
        "cut": cut,
        "best_epoch": best_ep,
        "epochs_run": len(curve),
        "holdout_curve": curve,
    }


def apply_gate(mlp, feat) -> np.ndarray:
    with torch.no_grad():
        a = mlp(torch.as_tensor(feat, dtype=torch.float32)).numpy().astype(np.float64)
    assert np.all((a >= 0.0) & (a <= 1.0))
    return a


def _check(y, dec, fm, ctx, h, what):
    n = len(dec)
    assert dec.shape == fm.shape == (n, h) and ctx.ndim == 2 and len(ctx) == n, what
    assert y is None or y.shape == (n, h), what
    assert (
        np.isfinite(dec).all() and np.isfinite(fm).all() and np.isfinite(ctx).all()
    ), what


def gate_arms(
    y_fit, dec_fit, fm_fit, ctx_fit, y_eval, dec_eval, fm_eval, ctx_eval, h, seed
) -> dict:
    """CHA-L and CHA-LR forecasts and weights on the evaluation rows (C31).

    The gates are fitted on the fit rows (val-B: targets, the two expert
    forecasts, the 168-point lookback of each row); the evaluation rows (test)
    enter only through the features of their lookback and the two forecasts,
    never the fit. ``y_eval`` is accepted for a uniform signature and not read.
    Returns {"cha_l": (n, h), "cha_lr": (n, h), "w_cha_l": (n,), "w_cha_lr": (n,)}.
    """
    y_fit, dec_fit, fm_fit, ctx_fit = (
        np.asarray(a, np.float64) for a in (y_fit, dec_fit, fm_fit, ctx_fit)
    )
    dec_eval, fm_eval, ctx_eval = (
        np.asarray(a, np.float64) for a in (dec_eval, fm_eval, ctx_eval)
    )
    _check(y_fit, dec_fit, fm_fit, ctx_fit, h, "fit rows")
    _check(None, dec_eval, fm_eval, ctx_eval, h, "eval rows")
    f_fit = _context_features(ctx_fit, PERIOD)
    f_eval = _context_features(ctx_eval, PERIOD)
    out = {}
    for kind in ("cha_l", "cha_lr"):
        mlp, _ = fit_gate(kind, f_fit, dec_fit, fm_fit, y_fit, seed)
        a = apply_gate(mlp, f_eval)
        out[kind] = fm_eval + a[:, None] * (dec_eval - fm_eval)  # = a*dec + (1-a)*fm
        out["w_" + kind] = a
        assert out[kind].shape == (len(dec_eval), h) and np.isfinite(out[kind]).all()
    return out
