"""Smooth wavelength-dependent filter transmission models."""

from __future__ import annotations

from typing import NamedTuple, Optional

import drjit as dr
import mitsuba as mi

from .path import OpticalPath


class FilterResult(NamedTuple):
    path: OpticalPath
    transmission: mi.Float


class SpectralFilter:
    """Filter with optional lower/upper wavelength edges.

    Edge transitions use logistic curves so filter transmission remains
    differentiable with respect to wavelength. ``edge_width_nm`` approximates
    an edge transition and is not a substitute for a measured transmission
    curve.
    """

    def __init__(
        self,
        lower_cutoff_nm: Optional[float] = None,
        upper_cutoff_nm: Optional[float] = None,
        edge_width_nm: float = 1.0,
    ):
        if lower_cutoff_nm is None and upper_cutoff_nm is None:
            raise ValueError("at least one cutoff must be specified")
        if (
            lower_cutoff_nm is not None
            and upper_cutoff_nm is not None
            and lower_cutoff_nm >= upper_cutoff_nm
        ):
            raise ValueError("lower cutoff must be below upper cutoff")
        if edge_width_nm <= 0.0:
            raise ValueError("edge_width_nm must be positive")

        self.lower_cutoff_nm = lower_cutoff_nm
        self.upper_cutoff_nm = upper_cutoff_nm
        self.edge_width_nm = edge_width_nm

    def transmission(self, wavelength_nm: mi.Float) -> mi.Float:
        """Evaluate smooth filter transmission in [0, 1]."""
        wavelength = mi.Float(wavelength_nm)
        transmission = mi.Float(1.0)
        if self.lower_cutoff_nm is not None:
            transmission *= 1.0 / (
                1.0
                + dr.exp(
                    -(wavelength - self.lower_cutoff_nm)
                    / self.edge_width_nm
                )
            )
        if self.upper_cutoff_nm is not None:
            transmission *= 1.0 / (
                1.0
                + dr.exp(
                    (wavelength - self.upper_cutoff_nm)
                    / self.edge_width_nm
                )
            )
        return transmission

    def apply(self, path: OpticalPath) -> FilterResult:
        """Apply the spectral transmission to a path's expected weight."""
        transmission = self.transmission(path.wavelength_nm)
        output_path = OpticalPath(
            ray=path.ray,
            weight=path.weight * transmission,
            opl=path.opl,
            emission_time_s=path.emission_time_s,
            wavelength_nm=path.wavelength_nm,
            stokes=path.stokes,
            polarization_reference=path.polarization_reference,
        )
        return FilterResult(output_path, transmission)


class ShortPassFilter(SpectralFilter):
    def __init__(self, cutoff_nm: float, edge_width_nm: float = 1.0):
        super().__init__(upper_cutoff_nm=cutoff_nm, edge_width_nm=edge_width_nm)


class LongPassFilter(SpectralFilter):
    def __init__(self, cutoff_nm: float, edge_width_nm: float = 1.0):
        super().__init__(lower_cutoff_nm=cutoff_nm, edge_width_nm=edge_width_nm)


class BandPassFilter(SpectralFilter):
    def __init__(
        self,
        center_nm: float,
        bandwidth_nm: float,
        edge_width_nm: float = 1.0,
    ):
        if center_nm <= 0.0:
            raise ValueError("center_nm must be positive")
        if bandwidth_nm <= 0.0:
            raise ValueError("bandwidth_nm must be positive")
        super().__init__(
            lower_cutoff_nm=center_nm - 0.5 * bandwidth_nm,
            upper_cutoff_nm=center_nm + 0.5 * bandwidth_nm,
            edge_width_nm=edge_width_nm,
        )
