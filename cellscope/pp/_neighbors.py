from __future__ import annotations

from .._core import modality
from .._device import run_scanpy


def neighbors(data, *, mod="gex", device=None, **kwargs):
    run_scanpy(modality(data, mod), "pp", "neighbors", device=device, **kwargs)
    return data
