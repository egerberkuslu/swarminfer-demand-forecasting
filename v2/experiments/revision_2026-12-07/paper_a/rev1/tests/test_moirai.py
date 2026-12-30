"""Tests of fm_moirai.py (REPAIR_PREREG_REV1.md 3.1, 3.3, 3.5), run only with the MOIRAI environment:
  env -u PYTHONPATH PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 Z/.moirai-venv/bin/python -m pytest tests/test_moirai.py -q
Data: CESNET development trace, train/val-A/val-B only, scaled by the train mean and SD (fm_infer._cesnet_dev).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("uni2ts")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fm_moirai as M  # noqa: E402

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the GPU")
H = 24


@pytest.fixture(scope="module")
def dev():
    return M.F._cesnet_dev()


def _hist(x, t):
    return len(M.F.context(x, t, 10**9))


def test_check_weights():
    """3.1: MOIRAI and every other weight file hash as recorded; the default list includes MOIRAI in this environment."""
    seen = M.check_weights()
    assert "moirai_zs/model.safetensors" in seen
    assert M._read_env()["model"]["revision"] == M.M["rev"]


def test_max_context_recorded():
    assert M.max_context(H) == 512


@gpu
@pytest.mark.parametrize("patch", M.PATCHES)
def test_moirai(patch, dev):
    x, parts = dev
    spec = {"model": "moirai_zs", "patch_size": patch}
    assert M.fit(spec, x, parts, H, 42) is None
    va = np.array([parts["vala"][0] + 10, parts["vala"][1] - H - 1])
    t_ends = np.r_[4999, 599, 299, va]
    assert _hist(x, 4999) >= 4999 and _hist(x, 599) == 600 and _hist(x, 299) == 300
    a = M.predict(None, spec, x, t_ends, H)
    b = M.predict(None, spec, x, t_ends, H)
    for k in a:  # same window list twice: identical output
        assert np.array_equal(a[k], b[k]), k
    # 3.3 context: min(512, gap-free history), nothing added by us
    assert list(a["ctx_len"][:3]) == [512, 512, 300]
    # no value after t is read, and a window's forecast does not depend on the other windows of the call
    for i, t in enumerate(t_ends[:3]):
        y = x.copy()
        y[t + 1 :] = np.nan
        c = M.predict(None, spec, y, [t], H)
        for k in a:
            assert np.array_equal(c[k][0], a[k][i]), f"{k} at t={t}"
    assert a["q"].shape == (len(t_ends), 9, H) and np.isfinite(a["q"]).all()
    assert np.all(np.diff(a["q"], axis=1) >= 0)
    assert np.array_equal(a["p"], a["q"][:, 4])
    # another sampling seed gives other samples (the seed reaches the sampler)
    d = M.predict(None, {**spec, "seed": 7}, x, t_ends[:1], H)
    assert not np.array_equal(d["q"][0], a["q"][0])


@gpu
def test_tensor_length(dev, monkeypatch):
    """The tensor given to the model has the 3.3 length (5,000, 600 and 300 past points)."""
    x, _ = dev
    seen = []
    real = M._run

    def spy(c, h, patch, ns, seed):
        seen.append(len(c))
        return real(c, h, patch, ns, seed)

    monkeypatch.setattr(M, "_run", spy)
    M.predict(None, {"model": "moirai_zs", "patch_size": 32}, x, [4999, 599, 299], H)
    assert seen == [512, 512, 300]
