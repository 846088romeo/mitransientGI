"""Standalone classical optical simulator components."""

from .beam_splitter import BeamSplitter, BeamSplitterResult
from .correlation import coincidence_histogram
from .detectors import DetectorEvent, PlanarDetector
from .d_mirror import DMirrorResult, DShapedMirror
from .filters import (
    BandPassFilter,
    FilterResult,
    LongPassFilter,
    ShortPassFilter,
    SpectralFilter,
)
from .experimental_setup import (
    EXPERIMENT_SETUP,
    FilterSpec,
    GhostImagingSetup,
    LensSpec,
)
from .lenses import ThinLens, ThinLensResult
from .mirrors import MirrorResult, PlanarMirror
from .path import OpticalPath
from .qwp import QWPResult, QuarterWavePlate
from .scene import SurfaceBounce, scatter_once
from .source import BBOCrystal, PhotonPair, PumpLaser, SPDCPairSource
from .target import RectangularTransmissionMask, TargetResult
from .transport import interact_with_beam_splitter

__all__ = [
    "BeamSplitter",
    "BeamSplitterResult",
    "BBOCrystal",
    "BandPassFilter",
    "coincidence_histogram",
    "DetectorEvent",
    "DMirrorResult",
    "DShapedMirror",
    "FilterResult",
    "FilterSpec",
    "EXPERIMENT_SETUP",
    "GhostImagingSetup",
    "LongPassFilter",
    "LensSpec",
    "MirrorResult",
    "OpticalPath",
    "PlanarDetector",
    "PlanarMirror",
    "PhotonPair",
    "PumpLaser",
    "QWPResult",
    "QuarterWavePlate",
    "RectangularTransmissionMask",
    "SPDCPairSource",
    "ShortPassFilter",
    "SpectralFilter",
    "SurfaceBounce",
    "TargetResult",
    "ThinLens",
    "ThinLensResult",
    "interact_with_beam_splitter",
    "scatter_once",
]
