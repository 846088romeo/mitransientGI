"""Differentiable optical path state and beam-splitter transport."""

from __future__ import annotations

from typing import Tuple

from .beam_splitter import BeamSplitter
from .path import OpticalPath


def interact_with_beam_splitter(
    path: OpticalPath,
    splitter: BeamSplitter,
    refractive_index: float = 1.0,
) -> Tuple[OpticalPath, OpticalPath]:
    """Backward-compatible wrapper around :meth:`BeamSplitter.interact`."""
    result = splitter.interact(path, refractive_index)
    return result.reflected_path, result.transmitted_path
