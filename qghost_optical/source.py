"""Parameterized pump and approximate BBO SPDC pair source."""

from __future__ import annotations

import math
from typing import NamedTuple, Optional

import drjit as dr
import mitsuba as mi

from .path import OpticalPath, polarization_reference_for_direction


class PumpLaser:
    """Pump-laser configuration.

    ``power_w`` is descriptive in this initial model: pair-generation
    efficiency and absolute SPDC rate are not inferred from it yet.
    """

    def __init__(
        self,
        wavelength_nm: float,
        direction: mi.Vector3f,
        power_w: float = 1.0,
    ):
        if wavelength_nm <= 0.0:
            raise ValueError("wavelength_nm must be positive")
        if power_w <= 0.0:
            raise ValueError("power_w must be positive")

        self.wavelength_nm = wavelength_nm
        self.direction = dr.normalize(mi.Vector3f(direction))
        self.power_w = power_w
        

class BBOCrystal:
    """Geometric BBO placeholder for a collinear or near-collinear source.

    The crystal length and sampled interaction point are modeled, but this
    class does not yet calculate birefringence, Sellmeier dispersion, or
    phase-matching conditions.
    """

    def __init__(
        self,
        center: mi.Point3f,
        length_mm: float,
        phase_matching: str = "type_ii",
        cone_half_angle_deg: float = 0.0,
    ):
        if length_mm <= 0.0:
            raise ValueError("length_mm must be positive")
        if phase_matching not in ("type_i", "type_ii"):
            raise ValueError("phase_matching must be 'type_i' or 'type_ii'")
        if not 0.0 <= cone_half_angle_deg < 90.0:
            raise ValueError("cone_half_angle_deg must be in [0, 90)")

        self.center = mi.Point3f(center)
        self.length_mm = length_mm
        self.phase_matching = phase_matching
        self.cone_half_angle_deg = cone_half_angle_deg


class PhotonPair(NamedTuple):
    signal: OpticalPath
    idler: OpticalPath


class SPDCPairSource:
    """Sample a correlated pair from a pump and a geometric BBO model.

    With no daughter wavelengths specified, the source assumes degenerate
    SPDC: both photons have twice the pump wavelength. For a non-degenerate
    pair, provide one or both daughter wavelengths satisfying energy
    conservation ``1/lambda_p = 1/lambda_s + 1/lambda_i``.

    ``sample`` and ``crystal_depth_sample`` are uniform values in [0, 1].
    The angular distribution is a simple transverse-momentum disk, not a
    physical BBO phase-matching distribution.
    """

    def __init__(
        self,
        pump: PumpLaser,
        crystal: BBOCrystal,
        signal_wavelength_nm: Optional[float] = None,
        idler_wavelength_nm: Optional[float] = None,
    ):
        pump_wavelength = pump.wavelength_nm
        if signal_wavelength_nm is None and idler_wavelength_nm is None:
            signal_wavelength_nm = 2.0 * pump_wavelength
            idler_wavelength_nm = 2.0 * pump_wavelength
        elif signal_wavelength_nm is None:
            if idler_wavelength_nm is None:
                raise RuntimeError("idler wavelength resolution failed")
            signal_wavelength_nm = self._derive_daughter_wavelength(
                pump_wavelength, idler_wavelength_nm
            )
        elif idler_wavelength_nm is None:
            idler_wavelength_nm = self._derive_daughter_wavelength(
                pump_wavelength, signal_wavelength_nm
            )

        if signal_wavelength_nm is None or idler_wavelength_nm is None:
            raise RuntimeError("daughter wavelength resolution failed")
        if signal_wavelength_nm <= 0.0 or idler_wavelength_nm <= 0.0:
            raise ValueError("daughter wavelengths must be positive")

        inverse_wavelength_sum = (
            1.0 / signal_wavelength_nm + 1.0 / idler_wavelength_nm
        )
        inverse_pump_wavelength = 1.0 / pump_wavelength
        if not math.isclose(
            inverse_wavelength_sum,
            inverse_pump_wavelength,
            rel_tol=1e-8,
            abs_tol=0.0,
        ):
            raise ValueError(
                "daughter wavelengths must satisfy SPDC energy conservation"
            )

        self.pump = pump
        self.crystal = crystal
        self.signal_wavelength_nm = signal_wavelength_nm
        self.idler_wavelength_nm = idler_wavelength_nm

    @staticmethod
    def _derive_daughter_wavelength(
        pump_wavelength_nm: float,
        known_daughter_wavelength_nm: float,
    ) -> float:
        if known_daughter_wavelength_nm <= 0.0:
            raise ValueError("daughter wavelengths must be positive")
        remaining_inverse_wavelength = (
            1.0 / pump_wavelength_nm
            - 1.0 / known_daughter_wavelength_nm
        )
        if remaining_inverse_wavelength <= 0.0:
            raise ValueError(
                "known daughter wavelength must be longer than the pump"
            )
        return 1.0 / remaining_inverse_wavelength

    def sample_pair(
        self,
        sample: mi.Point2f,
        crystal_depth_sample: mi.Float,
        emission_time_s: mi.Float = 0.0,
    ) -> PhotonPair:
        """Generate one pair while preserving its common emission time."""
        axis = self.pump.direction
        helper = dr.select(
            dr.abs(axis.y) > 0.95,
            mi.Vector3f(1.0, 0.0, 0.0),
            mi.Vector3f(0.0, 1.0, 0.0),
        )
        right = dr.normalize(dr.cross(axis, helper))
        up = dr.normalize(dr.cross(right, axis))

        half_angle = dr.deg2rad(
            mi.Float(self.crystal.cone_half_angle_deg)
        )
        max_transverse_frequency = (
            min(
                1.0 / self.signal_wavelength_nm,
                1.0 / self.idler_wavelength_nm,
            )
            * dr.sin(half_angle)
        )
        transverse_frequency = (
            max_transverse_frequency * dr.safe_sqrt(mi.Float(sample.x))
        )
        phi = 2.0 * dr.pi * mi.Float(sample.y)
        transverse = dr.cos(phi) * right + dr.sin(phi) * up

        signal_sin = transverse_frequency * self.signal_wavelength_nm
        idler_sin = transverse_frequency * self.idler_wavelength_nm
        signal_direction = dr.normalize(
            dr.safe_sqrt(dr.maximum(0.0, 1.0 - signal_sin * signal_sin)) * axis
            + signal_sin * transverse
        )
        idler_direction = dr.normalize(
            dr.safe_sqrt(dr.maximum(0.0, 1.0 - idler_sin * idler_sin)) * axis
            - idler_sin * transverse
        )

        crystal_offset = (
            (mi.Float(crystal_depth_sample) - 0.5)
            * self.crystal.length_mm
            * 1e-3
        )
        emission_position = self.crystal.center + crystal_offset * axis
        emission_time = mi.Float(emission_time_s)

        if self.crystal.phase_matching == "type_ii":
            signal_q, idler_q = mi.Float(1.0), mi.Float(-1.0)
        else:
            signal_q = idler_q = mi.Float(1.0)
        signal_polarization_reference = polarization_reference_for_direction(
            right, signal_direction
        )
        idler_polarization_reference = polarization_reference_for_direction(
            right, idler_direction
        )

        return PhotonPair(
            signal=OpticalPath(
                ray=mi.Ray3f(emission_position, signal_direction),
                weight=mi.Float(1.0),
                opl=mi.Float(0.0),
                emission_time_s=emission_time,
                wavelength_nm=mi.Float(self.signal_wavelength_nm),
                stokes=mi.Vector4f(1.0, signal_q, 0.0, 0.0),
                polarization_reference=signal_polarization_reference,
            ),
            idler=OpticalPath(
                ray=mi.Ray3f(emission_position, idler_direction),
                weight=mi.Float(1.0),
                opl=mi.Float(0.0),
                emission_time_s=emission_time,
                wavelength_nm=mi.Float(self.idler_wavelength_nm),
                stokes=mi.Vector4f(1.0, idler_q, 0.0, 0.0),
                polarization_reference=idler_polarization_reference,
            ),
        )
