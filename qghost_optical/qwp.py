"""Idealized, finite-aperture quarter-wave plate."""

from __future__ import annotations

import math
from typing import NamedTuple

import drjit as dr
import mitsuba as mi

from ._geometry import intersect_soft_rectangle
from .path import OpticalPath, polarization_reference_for_direction


class QWPResult(NamedTuple):
    """Updated optical path and geometric interaction details."""

    path: OpticalPath
    distance: mi.Float
    aperture_weight: mi.Float


class QuarterWavePlate:
    """Zero-thickness retarder with a rectangular clear aperture.

    ``fast_axis`` is a direction in the plate plane. ``right`` and ``up``
    define the aperture coordinates. The initial polarization model assumes
    near-normal incidence and does not model material dispersion or loss.
    ``retardance_rad`` is the slow-axis phase minus the fast-axis phase.
    """

    def __init__(
        self,
        center: mi.Point3f,
        normal: mi.Vector3f,
        right: mi.Vector3f,
        fast_axis: mi.Vector3f,
        width: float,
        height: float,
        retardance_rad: float = math.pi / 2.0,
        edge_softness: float = 1e-4,
    ):
        if width <= 0.0 or height <= 0.0:
            raise ValueError("width and height must be positive")
        if not math.isfinite(retardance_rad) or retardance_rad < 0.0:
            raise ValueError("retardance_rad must be non-negative")
        if edge_softness <= 0.0:
            raise ValueError("edge_softness must be positive")

        self.center = mi.Point3f(center)
        normal = mi.Vector3f(normal)
        if bool(dr.all(dr.dot(normal, normal) <= 1e-16)):
            raise ValueError("normal must be non-zero")
        self.normal = dr.normalize(normal)
        right = mi.Vector3f(right)
        projected_right = right - dr.dot(right, self.normal) * self.normal
        if bool(dr.all(dr.dot(projected_right, projected_right) <= 1e-16)):
            raise ValueError("right must not be parallel to normal")
        self.right = dr.normalize(projected_right)
        self.up = dr.normalize(dr.cross(self.normal, self.right))

        fast_axis = mi.Vector3f(fast_axis)
        projected_fast_axis = (
            fast_axis - dr.dot(fast_axis, self.normal) * self.normal
        )
        if bool(
            dr.all(dr.dot(projected_fast_axis, projected_fast_axis) <= 1e-16)
        ):
            raise ValueError("fast_axis must not be parallel to normal")
        self.fast_axis = dr.normalize(projected_fast_axis)
        self.slow_axis = dr.normalize(
            dr.cross(self.normal, self.fast_axis)
        )
        self.width = width
        self.height = height
        self.retardance_rad = retardance_rad
        self.edge_softness = edge_softness

    def interact(
        self,
        path: OpticalPath,
        refractive_index: float = 1.0,
    ) -> QWPResult:
        """Intersect the plate and return the path with transformed Stokes."""
        if refractive_index <= 0.0:
            raise ValueError("refractive_index must be positive")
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
        new_stokes = self._transform_stokes(
            path.stokes, path.ray.d, path.polarization_reference
        )
        new_path = OpticalPath(
            ray=mi.Ray3f(hit.position, path.ray.d),
            weight=path.weight * hit.aperture_weight,
            opl=path.opl + hit.distance * refractive_index,
            emission_time_s=path.emission_time_s,
            wavelength_nm=path.wavelength_nm,
            stokes=new_stokes,
            polarization_reference=path.polarization_reference,
        )
        return QWPResult(new_path, hit.distance, hit.aperture_weight)

    def _transform_stokes(
        self,
        stokes: mi.Vector4f,
        ray_direction: mi.Vector3f,
        polarization_reference: mi.Vector3f,
    ) -> mi.Vector4f:
        """Apply the retardance relative to the incoming Stokes reference.

        Compute the fast-axis angle from the plate axis and the supplied
        transverse polarization basis, then return a new ``[I, Q, U, V]``.
        """
        e1 = polarization_reference_for_direction(
            polarization_reference, ray_direction
        )
        ray_direction = dr.normalize(ray_direction)
        e2 = dr.normalize(dr.cross(ray_direction, e1))
        axis = polarization_reference_for_direction(self.fast_axis, ray_direction)

        cos_theta = dr.dot(axis, e1)
        sin_theta = dr.dot(axis, e2)
        cos_2theta = cos_theta * cos_theta - sin_theta * sin_theta
        sin_2theta = 2.0 * cos_theta * sin_theta

        Qf = stokes[1] * cos_2theta + stokes[2] * sin_2theta
        Uf = -stokes[1] * sin_2theta + stokes[2] * cos_2theta

        cos_retardance = dr.cos(self.retardance_rad)
        sin_retardance = dr.sin(self.retardance_rad)
        Uf2 = Uf * cos_retardance + stokes[3] * sin_retardance
        V2 = -Uf * sin_retardance + stokes[3] * cos_retardance

        Q2 = Qf * cos_2theta - Uf2 * sin_2theta
        U2 = Qf * sin_2theta + Uf2 * cos_2theta
        I2 = stokes[0]

        return mi.Vector4f(I2, Q2, U2, V2)
