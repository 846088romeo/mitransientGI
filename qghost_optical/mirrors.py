"""Specular planar mirrors."""

from __future__ import annotations

from typing import NamedTuple

import drjit as dr
import mitsuba as mi

from ._geometry import intersect_plane
from .path import OpticalPath, transport_polarization_reference


class MirrorResult(NamedTuple):
    path: OpticalPath
    distance: mi.Float
    aperture_weight: mi.Float


class PlanarMirror:
    """Finite planar mirror with a soft rectangular clear aperture."""

    def __init__(
        self,
        center: mi.Point3f,
        normal: mi.Vector3f,
        right: mi.Vector3f,
        width: float,
        height: float,
        reflectance: float = 1.0,
        edge_softness: float = 1e-3,
    ):
        if width <= 0.0 or height <= 0.0:
            raise ValueError("width and height must be positive")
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
        self.width = width
        self.height = height
        self.reflectance = reflectance
        self.edge_softness = edge_softness

    def interact(
        self,
        path: OpticalPath,
        refractive_index: float = 1.0,
    ) -> MirrorResult:
        """Reflect an incoming ray and accumulate its optical path length."""
        if refractive_index <= 0.0:
            raise ValueError("refractive_index must be positive")

        denominator = dr.dot(path.ray.d, self.normal)
        parallel = dr.abs(denominator) < 1e-8
        safe_denominator = dr.select(
            parallel,
            dr.select(denominator >= 0.0, 1e-8, -1e-8),
            denominator,
        )
        plane_distance = dr.dot(
            self.center - path.ray.o, self.normal
        ) / safe_denominator
        distance = dr.select(
            parallel, mi.Float(0.0), dr.maximum(plane_distance, 0.0)
        )
        position = path.ray.o + distance * path.ray.d
        relative = position - self.center
        local_x = dr.dot(relative, self.right)
        local_y = dr.dot(relative, self.up)
        softness = self.edge_softness
        forward_weight = 1.0 / (
            1.0 + dr.exp(-plane_distance / softness)
        )
        aperture_weight = (
            forward_weight
            / (1.0 + dr.exp(-(0.5 * self.width - dr.abs(local_x)) / softness))
            / (1.0 + dr.exp(-(0.5 * self.height - dr.abs(local_y)) / softness))
        )
        aperture_weight = dr.select(
            parallel, mi.Float(0.0), aperture_weight
        )
        reflected_direction = dr.normalize(
            path.ray.d
            - 2.0 * dr.dot(path.ray.d, self.normal) * self.normal
        )
        output_path = OpticalPath(
            ray=mi.Ray3f(position, reflected_direction),
            weight=path.weight * self.reflectance * aperture_weight,
            opl=path.opl + distance * refractive_index,
            emission_time_s=path.emission_time_s,
            wavelength_nm=path.wavelength_nm,
            stokes=path.stokes,
            polarization_reference=transport_polarization_reference(
                path.polarization_reference,
                path.ray.d,
                reflected_direction,
            ),
        )
        return MirrorResult(output_path, distance, aperture_weight)
