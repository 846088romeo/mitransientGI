"""Parameter inventory for the supplied optical ghost-imaging experiment.

This is a schematic specification, not a fully positioned optical bench. It
records known component types and focal/filter values while leaving unknown
spacings, apertures, and measured transmission curves unset.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass(frozen=True)
class LensSpec:
    name: str
    arm: str
    focal_length_mm: float
    aperture_diameter_mm: Optional[float] = None
    distance_to_next_mm: Optional[float] = None


@dataclass(frozen=True)
class FilterSpec:
    name: str
    arm: str
    kind: str
    cutoff_nm: Optional[float] = None
    center_nm: Optional[float] = None
    bandwidth_nm: Optional[float] = None


@dataclass(frozen=True)
class GhostImagingSetup:
    pump_wavelength_nm: Optional[float]
    spdc_phase_matching: str
    lenses: Tuple[LensSpec, ...]
    filters: Tuple[FilterSpec, ...]
    shared_components: Tuple[str, ...]
    signal_components: Tuple[str, ...]
    idler_components: Tuple[str, ...]


EXPERIMENT_SETUP = GhostImagingSetup(
    pump_wavelength_nm=None,
    spdc_phase_matching="type_i",
    lenses=(
        LensSpec("L0", "shared", 50.0),
        LensSpec("L1", "signal", 50.0),
        LensSpec("L2", "signal", 75.0),
        LensSpec("L3", "idler", 45.0),
        LensSpec("L4", "idler", 60.0),
        LensSpec("L5", "idler", 100.0),
        LensSpec("L6", "idler", 15.0),
    ),
    filters=(
        FilterSpec("SP", "pump", "short_pass", cutoff_nm=450.0),
        FilterSpec("LP", "shared", "long_pass", cutoff_nm=650.0),
        FilterSpec("BP_signal", "signal", "band_pass", center_nm=800.0),
        FilterSpec("BP_idler", "idler", "band_pass", center_nm=800.0),
    ),
    shared_components=("pump_laser", "BBO_type_I", "QWP", "DM"),
    signal_components=("M", "L1", "L2", "BP_signal", "CASPER_SPAD_array"),
    idler_components=(
        "L3",
        "L4",
        "target",
        "L5",
        "BP_idler",
        "L6",
        "MMF",
        "bucket_detector",
    ),
)
