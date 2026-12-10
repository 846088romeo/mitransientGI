"""Spatially splitting D-shaped mirror for correlated photon pairs."""

from __future__ import annotations

from typing import NamedTuple

import drjit as dr
import mitsuba as mi

from ._geometry import intersect_soft_rectangle
from .path import OpticalPath, transport_polarization_reference


class DMirrorResult(NamedTuple):
    reflected_path: OpticalPath
    transmitted_path: OpticalPath
    distance: mi.Float
    reflective_fraction: mi.Float


class DShapedMirror:
    """Half-aperture mirror with a soft edge for differentiable alignment.

    The side selected by ``reflecting_side`` reflects, while the other side is
    an open aperture that transmits. ``edge_axis`` is perpendicular to the
    straight mirror edge, in the mirror plane.
    """

    def __init__(
        self,
        center: mi.Point3f,
        normal: mi.Vector3f,
        right: mi.Vector3f,
        edge_axis: mi.Vector3f,
        width: float,
        height: float,
        reflecting_side: int = 1,
        reflectance: float = 1.0,
        edge_position: float = 0.0,
        edge_softness: float = 1e-4,
    ):
        if width <= 0.0 or height <= 0.0:
            raise ValueError("width and height must be positive")
        if reflecting_side not in (-1, 1):
            raise ValueError("reflecting_side must be -1 or 1")
        if not 0.0 <= reflectance <= 1.0:
            raise ValueError("reflectance must be in [0, 1]")
        if edge_softness <= 0.0:
            raise ValueError("edge_softness must be positive")

        self.center = mi.Point3f(center)
        self.normal = dr.normalize(mi.Vector3f(normal))
        right = mi.Vector3f(right)
        self.right = dr.normalize(
            right - dr.dot(right, self.normal) * self.normal
        )
        self.up = dr.normalize(dr.cross(self.normal, self.right))
        edge_axis = mi.Vector3f(edge_axis)
        self.edge_axis = dr.normalize(
            edge_axis - dr.dot(edge_axis, self.normal) * self.normal
        )
        self.width = width
        self.height = height
        self.reflecting_side = reflecting_side
        self.reflectance = reflectance
        self.edge_position = edge_position
        self.edge_softness = edge_softness

    def interact(self, path: OpticalPath) -> DMirrorResult:
        """Return weighted reflected and transmitted paths at the D mirror."""
        hit = intersect_soft_rectangle(
            path.ray,
            self.center,
            self.normal,
            self.right,
            self.up,
            self.width,
            self.height,
            self.edge_softness,
        )
        mirror_coordinate = dr.dot(
            hit.position - self.center, self.edge_axis
        )
        signed_distance = self.reflecting_side * (
            mirror_coordinate - self.edge_position
        )
        half_aperture = 1.0 / (
            1.0 + dr.exp(-signed_distance / self.edge_softness)
        )
        reflective_fraction = hit.aperture_weight * half_aperture
        reflected_weight = self.reflectance * reflective_fraction
        transmitted_weight = 1.0 - reflective_fraction

        reflected_direction = dr.normalize(
            path.ray.d
            - 2.0 * dr.dot(path.ray.d, self.normal) * self.normal
        )
        opl = path.opl + hit.distance

        reflected_path = OpticalPath(
            ray=mi.Ray3f(hit.position, reflected_direction),
            weight=path.weight * reflected_weight,
            opl=opl,
            emission_time_s=path.emission_time_s,
            wavelength_nm=path.wavelength_nm,
            stokes=path.stokes,
            polarization_reference=transport_polarization_reference(
                path.polarization_reference,
                path.ray.d,
                reflected_direction,
            ),
        )
        transmitted_path = OpticalPath(
            ray=mi.Ray3f(hit.position, path.ray.d),
            weight=path.weight * transmitted_weight,
            opl=opl,
            emission_time_s=path.emission_time_s,
            wavelength_nm=path.wavelength_nm,
            stokes=path.stokes,
            polarization_reference=path.polarization_reference,
        )
        return DMirrorResult(
            reflected_path,
            transmitted_path,
            hit.distance,
            reflective_fraction,
        )
