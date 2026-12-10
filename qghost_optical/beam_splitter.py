"""Ray-based, differentiable beam-splitter interactions.

This component belongs to the standalone classical optical simulator and does
not depend on the ideal QGI integrator or film.
"""

from __future__ import annotations

from typing import NamedTuple

import drjit as dr
import mitsuba as mi

from ._geometry import intersect_soft_rectangle
from .path import (
    OpticalPath,
    polarization_reference_for_direction,
    transport_polarization_reference,
)


class BeamSplitterResult(NamedTuple):
    """Outgoing paths and geometric details of a splitter interaction."""

    reflected_path: OpticalPath
    transmitted_path: OpticalPath
    distance: mi.Float
    aperture_weight: mi.Float


class BeamSplitter:
    """Finite planar splitter with smooth aperture edges.

    ``kind="non_polarizing"`` applies scalar reflection/transmission
    coefficients. ``kind="polarizing"`` models an idealized PBS using the
    normalized Stokes Q component along ``polarization_axis``: +1 is
    reflected and -1 is transmitted. The axis defaults to ``right``.
    This intensity model does not track polarization phase.

    Keep the supplied position/orientation values as DrJit variables (rather
    than converting them to Python floats) to differentiate geometry.
    Aperture dimensions and optical coefficients are fixed configuration
    values in this first version.
    """

    def __init__(
        self,
        center: mi.Point3f,
        normal: mi.Vector3f,
        right: mi.Vector3f,
        width: float,
        height: float,
        reflectance: float = 0.5,
        transmittance: float = 0.5,
        kind: str = "non_polarizing",
        edge_softness: float = 1e-3,
        polarization_axis: mi.Vector3f | None = None,
    ):
        if kind not in ("non_polarizing", "polarizing"):
            raise ValueError(
                "kind must be 'non_polarizing' or 'polarizing'"
            )
        if width <= 0.0 or height <= 0.0:
            raise ValueError("width and height must be positive")
        if not 0.0 <= reflectance <= 1.0:
            raise ValueError("reflectance must be in [0, 1]")
        if not 0.0 <= transmittance <= 1.0:
            raise ValueError("transmittance must be in [0, 1]")
        if (
            kind == "non_polarizing"
            and reflectance + transmittance > 1.0 + 1e-7
        ):
            raise ValueError(
                "non-polarizing reflectance + transmittance must not exceed 1"
            )
        if edge_softness <= 0.0:
            raise ValueError("edge_softness must be positive")

        self.center = mi.Point3f(center)
        self.normal = dr.normalize(mi.Vector3f(normal))
        right = mi.Vector3f(right)
        self.right = dr.normalize(
            right - dr.dot(right, self.normal) * self.normal
        )
        self.up = dr.normalize(dr.cross(self.normal, self.right))
        if polarization_axis is None:
            polarization_axis = self.right
        polarization_axis = mi.Vector3f(polarization_axis)
        self.polarization_axis = dr.normalize(
            polarization_axis
            - dr.dot(polarization_axis, self.normal) * self.normal
        )
        self.width = width
        self.height = height
        self.reflectance = reflectance
        self.transmittance = transmittance
        self.kind = kind
        self.edge_softness = edge_softness

    def interact(
        self,
        path: OpticalPath,
        refractive_index: float = 1.0,
    ) -> BeamSplitterResult:
        """Split an optical path into reflected and transmitted paths.

        Both branches are evaluated deterministically, avoiding a discrete
        random routing decision during gradient-based optimization. The
        soft aperture approximates finite edges; validate final alignments
        against a hard-aperture detector model.
        """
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
        aperture_weight = hit.aperture_weight
        reflected_direction = dr.normalize(
            path.ray.d - 2.0 * dr.dot(path.ray.d, self.normal) * self.normal
        )

        if self.kind == "polarizing":
            input_reference = polarization_reference_for_direction(
                path.polarization_reference, path.ray.d
            )
            input_second_axis = dr.normalize(
                dr.cross(path.ray.d, input_reference)
            )
            splitter_axis = polarization_reference_for_direction(
                self.polarization_axis, path.ray.d
            )
            axis_cosine = dr.dot(splitter_axis, input_reference)
            axis_sine = dr.dot(splitter_axis, input_second_axis)
            q = (
                path.stokes[1]
                * (axis_cosine * axis_cosine - axis_sine * axis_sine)
                + path.stokes[2] * (2.0 * axis_cosine * axis_sine)
            )
            reflect_fraction = 0.5 * (1.0 + q)
            transmit_fraction = 0.5 * (1.0 - q)
            reflected_stokes = mi.Vector4f(1.0, 1.0, 0.0, 0.0)
            transmitted_stokes = mi.Vector4f(1.0, -1.0, 0.0, 0.0)
            reflected_reference = polarization_reference_for_direction(
                self.polarization_axis, reflected_direction
            )
            transmitted_reference = polarization_reference_for_direction(
                self.polarization_axis, path.ray.d
            )
        else:
            reflect_fraction = mi.Float(1.0)
            transmit_fraction = mi.Float(1.0)
            reflected_stokes = path.stokes
            transmitted_stokes = path.stokes
            reflected_reference = transport_polarization_reference(
                path.polarization_reference,
                path.ray.d,
                reflected_direction,
            )
            transmitted_reference = path.polarization_reference

        reflected_at_surface = (
            self.reflectance * reflect_fraction * aperture_weight
        )
        transmitted_at_surface = (
            self.transmittance * transmit_fraction * aperture_weight
        )
        reflected_weight = reflected_at_surface
        transmitted_weight = (
            1.0 - aperture_weight + transmitted_at_surface
        )

        return BeamSplitterResult(
            reflected_path=OpticalPath(
                ray=mi.Ray3f(hit.position, reflected_direction),
                weight=path.weight * reflected_weight,
                opl=path.opl + hit.distance * refractive_index,
                emission_time_s=path.emission_time_s,
                wavelength_nm=path.wavelength_nm,
                stokes=reflected_stokes,
                polarization_reference=reflected_reference,
            ),
            transmitted_path=OpticalPath(
                ray=mi.Ray3f(hit.position, path.ray.d),
                weight=path.weight * transmitted_weight,
                opl=path.opl + hit.distance * refractive_index,
                emission_time_s=path.emission_time_s,
                wavelength_nm=path.wavelength_nm,
                stokes=transmitted_stokes,
                polarization_reference=transmitted_reference,
            ),
            distance=hit.distance,
            aperture_weight=aperture_weight,
        )