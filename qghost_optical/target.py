"""Transmissive masks and targets."""

from __future__ import annotations

from typing import NamedTuple, Sequence, Tuple

import drjit as dr
import mitsuba as mi

from ._geometry import intersect_plane
from .path import OpticalPath


class TargetResult(NamedTuple):
    path: OpticalPath
    distance: mi.Float
    transmission: mi.Float
    local_position: mi.Point2f


class RectangularTransmissionMask:
    """Opaque rectangular target with one or more rectangular openings.

    Opening tuples are ``(center_x, center_y, width, height)`` in metres,
    expressed in the target plane's local ``right``/``up`` coordinates.
    """

    def __init__(
        self,
        center: mi.Point3f,
        normal: mi.Vector3f,
        right: mi.Vector3f,
        width: float,
        height: float,
        openings: Sequence[Tuple[float, float, float, float]],
        edge_softness: float = 1e-4,
        open_transmission: float = 1.0,
    ):
        if width <= 0.0 or height <= 0.0:
            raise ValueError("target width and height must be positive")
        if not openings:
            raise ValueError("at least one transmitting opening is required")
        if edge_softness <= 0.0:
            raise ValueError("edge_softness must be positive")
        if not 0.0 <= open_transmission <= 1.0:
            raise ValueError("open_transmission must be in [0, 1]")
        for _, _, opening_width, opening_height in openings:
            if opening_width <= 0.0 or opening_height <= 0.0:
                raise ValueError("opening dimensions must be positive")

        self.center = mi.Point3f(center)
        self.normal = dr.normalize(mi.Vector3f(normal))
        right = mi.Vector3f(right)
        self.right = dr.normalize(
            right - dr.dot(right, self.normal) * self.normal
        )
        self.up = dr.normalize(dr.cross(self.normal, self.right))
        self.width = width
        self.height = height
        self.openings = tuple(openings)
        self.edge_softness = edge_softness
        self.open_transmission = open_transmission

    def interact(
        self,
        path: OpticalPath,
        refractive_index: float = 1.0,
    ) -> TargetResult:
        """Transmit only rays crossing an opening in the target plane."""
        if refractive_index <= 0.0:
            raise ValueError("refractive_index must be positive")

        hit = intersect_plane(
            path.ray,
            self.center,
            self.normal,
            self.right,
            self.up,
            self.edge_softness,
        )
        softness = self.edge_softness
        inside_target = (
            1.0
            / (1.0 + dr.exp(-(0.5 * self.width - dr.abs(hit.local_x)) / softness))
            / (1.0 + dr.exp(-(0.5 * self.height - dr.abs(hit.local_y)) / softness))
        )
        opening_complement = mi.Float(1.0)
        for center_x, center_y, width, height in self.openings:
            opening_x = 1.0 / (
                1.0
                + dr.exp(
                    -(0.5 * width - dr.abs(hit.local_x - center_x))
                    / softness
                )
            )
            opening_y = 1.0 / (
                1.0
                + dr.exp(
                    -(0.5 * height - dr.abs(hit.local_y - center_y))
                    / softness
                )
            )
            opening_complement *= 1.0 - opening_x * opening_y

        opening_weight = 1.0 - opening_complement
        transmission = (
            hit.forward_weight
            * inside_target
            * opening_weight
            * self.open_transmission
        )
        output_path = OpticalPath(
            ray=mi.Ray3f(hit.position, path.ray.d),
            weight=path.weight * transmission,
            opl=path.opl + hit.distance * refractive_index,
            emission_time_s=path.emission_time_s,
            wavelength_nm=path.wavelength_nm,
            stokes=path.stokes,
            polarization_reference=path.polarization_reference,
        )
        return TargetResult(
            output_path,
            hit.distance,
            transmission,
            mi.Point2f(hit.local_x, hit.local_y),
        )
