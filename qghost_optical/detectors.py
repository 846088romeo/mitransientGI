"""Idealized planar detector apertures for optical path tracing."""

from __future__ import annotations

from typing import NamedTuple

import drjit as dr
import mitsuba as mi

from ._geometry import intersect_soft_rectangle
from .path import OpticalPath


SPEED_OF_LIGHT_M_S = 299792458.0


class DetectorEvent(NamedTuple):
    position: mi.Point3f
    weight: mi.Float
    opl: mi.Float
    arrival_time_s: mi.Float
    distance: mi.Float
    aperture_weight: mi.Float
    timing_jitter_sigma_s: float


class PlanarDetector:
    """Rectangular detector with smooth aperture and constant efficiency.

    ``weight`` is the expected detection contribution, not a sampled click.
    PDE, jitter, dark counts, and dead time are intentionally separate stages.
    """

    def __init__(
        self,
        center: mi.Point3f,
        normal: mi.Vector3f,
        right: mi.Vector3f,
        width: float,
        height: float,
        efficiency: float = 1.0,
        edge_softness: float = 1e-3,
        jitter_sigma_ps: float = 0.0,
    ):
        if width <= 0.0 or height <= 0.0:
            raise ValueError("width and height must be positive")
        if not 0.0 <= efficiency <= 1.0:
            raise ValueError("efficiency must be in [0, 1]")
        if edge_softness <= 0.0:
            raise ValueError("edge_softness must be positive")
        if jitter_sigma_ps < 0.0:
            raise ValueError("jitter_sigma_ps must be non-negative")

        self.center = mi.Point3f(center)
        self.normal = dr.normalize(mi.Vector3f(normal))
        right = mi.Vector3f(right)
        self.right = dr.normalize(
            right - dr.dot(right, self.normal) * self.normal
        )
        self.up = dr.normalize(dr.cross(self.normal, self.right))
        self.width = width
        self.height = height
        self.efficiency = efficiency
        self.edge_softness = edge_softness
        self.jitter_sigma_ps = jitter_sigma_ps

    def detect(
        self,
        path: OpticalPath,
        refractive_index: float = 1.0,
    ) -> DetectorEvent:
        """Return the weighted detector event and its absolute arrival time."""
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
        event_opl = path.opl + hit.distance * refractive_index
        arrival_time = (
            path.emission_time_s + event_opl / SPEED_OF_LIGHT_M_S
        )

        return DetectorEvent(
            position=hit.position,
            weight=path.weight * self.efficiency * hit.aperture_weight,
            opl=event_opl,
            arrival_time_s=arrival_time,
            distance=hit.distance,
            aperture_weight=hit.aperture_weight,
            timing_jitter_sigma_s=self.jitter_sigma_ps * 1e-12,
        )
