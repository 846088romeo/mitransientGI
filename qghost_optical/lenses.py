"""Ideal paraxial thin-lens components."""

from __future__ import annotations

from typing import NamedTuple

import drjit as dr
import mitsuba as mi

from ._geometry import intersect_plane
from .path import OpticalPath, transport_polarization_reference


class ThinLensResult(NamedTuple):
    path: OpticalPath
    distance: mi.Float
    aperture_weight: mi.Float


class ThinLens:
    """Thin lens with a finite circular aperture and paraxial ray deflection.

    The lens focal length is a fixed configuration value. This approximation
    does not model glass thickness, dispersion, chromatic focal shift, or
    aberrations.
    """

    def __init__(
        self,
        center: mi.Point3f,
        axis: mi.Vector3f,
        right: mi.Vector3f,
        focal_length_mm: float,
        aperture_diameter_mm: float,
        edge_softness_mm: float = 0.1,
    ):
        if focal_length_mm == 0.0:
            raise ValueError("focal_length_mm must be non-zero")
        if aperture_diameter_mm <= 0.0:
            raise ValueError("aperture_diameter_mm must be positive")
        if edge_softness_mm <= 0.0:
            raise ValueError("edge_softness_mm must be positive")

        self.center = mi.Point3f(center)
        self.axis = dr.normalize(mi.Vector3f(axis))
        right = mi.Vector3f(right)
        self.right = dr.normalize(
            right - dr.dot(right, self.axis) * self.axis
        )
        self.up = dr.normalize(dr.cross(self.axis, self.right))
        self.focal_length_m = focal_length_mm * 1e-3
        self.aperture_radius_m = aperture_diameter_mm * 0.5e-3
        self.edge_softness_m = edge_softness_mm * 1e-3

    def interact(
        self,
        path: OpticalPath,
        refractive_index: float = 1.0,
    ) -> ThinLensResult:
        """Propagate a ray through the lens plane and apply the thin-lens law."""
        if refractive_index <= 0.0:
            raise ValueError("refractive_index must be positive")

        hit = intersect_plane(
            path.ray,
            self.center,
            self.axis,
            self.right,
            self.up,
            self.edge_softness_m,
        )
        radial_distance = dr.safe_sqrt(
            hit.local_x * hit.local_x + hit.local_y * hit.local_y
        )
        aperture_weight = hit.forward_weight / (
            1.0
            + dr.exp(
                (radial_distance - self.aperture_radius_m)
                / self.edge_softness_m
            )
        )
        
        axial_direction = dr.dot(path.ray.d, self.axis)
        safe_axial_direction = dr.select(
            dr.abs(axial_direction) < 1e-8,
            dr.select(axial_direction >= 0.0, 1e-8, -1e-8),
            axial_direction,
        )
        slope_right = dr.dot(path.ray.d, self.right) / safe_axial_direction
        slope_up = dr.dot(path.ray.d, self.up) / safe_axial_direction
        slope_right -= hit.local_x / self.focal_length_m
        slope_up -= hit.local_y / self.focal_length_m
        outgoing_direction = dr.normalize(
            self.axis + slope_right * self.right + slope_up * self.up
        )

        output_path = OpticalPath(
            ray=mi.Ray3f(hit.position, outgoing_direction),
            weight=path.weight * aperture_weight,
            opl=path.opl + hit.distance * refractive_index,
            emission_time_s=path.emission_time_s,
            wavelength_nm=path.wavelength_nm,
            stokes=path.stokes,
            polarization_reference=transport_polarization_reference(
                path.polarization_reference,
                path.ray.d,
                outgoing_direction,
            ),
        )
        return ThinLensResult(
            path=output_path,
            distance=hit.distance,
            aperture_weight=aperture_weight,
        )
