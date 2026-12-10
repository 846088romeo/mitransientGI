"""Shared state carried by a ray through the optical system."""

from __future__ import annotations

from typing import NamedTuple

import drjit as dr
import mitsuba as mi


class OpticalPath(NamedTuple):
    """Ray and scalar optical state with a local polarization reference.

    ``polarization_reference`` defines the +Q axis and is perpendicular to
    ``ray.d``. The second Stokes axis is ``cross(ray.d, polarization_reference)``.
    The vector order is ``[I, Q, U, V]`` with
    ``V = 2 Im(E_1 E_2*)`` in these local axes.
    """

    ray: mi.Ray3f
    weight: mi.Float
    opl: mi.Float
    emission_time_s: mi.Float
    wavelength_nm: mi.Float
    stokes: mi.Vector4f
    polarization_reference: mi.Vector3f


def polarization_reference_for_direction(
    reference: mi.Vector3f,
    direction: mi.Vector3f,
) -> mi.Vector3f:
    """Project a preferred +Q axis into the plane transverse to ``direction``."""
    direction = dr.normalize(mi.Vector3f(direction))
    reference = mi.Vector3f(reference)
    projected = reference - dr.dot(reference, direction) * direction
    projected_length_squared = dr.dot(projected, projected)

    helper = dr.select(
        dr.abs(direction.x) < 0.9,
        mi.Vector3f(1.0, 0.0, 0.0),
        mi.Vector3f(0.0, 1.0, 0.0),
    )
    fallback = dr.normalize(dr.cross(direction, helper))
    projected = dr.select(
        projected_length_squared > 1e-16,
        projected,
        fallback,
    )
    return dr.normalize(projected)


def transport_polarization_reference(
    reference: mi.Vector3f,
    incoming_direction: mi.Vector3f,
    outgoing_direction: mi.Vector3f,
) -> mi.Vector3f:
    """Parallel-transport a transverse reference along the shortest rotation.

    Optical surfaces in this simulator do not yet apply Fresnel polarization
    phase shifts; this only keeps the Stokes coordinate frame transverse.
    """
    incoming = dr.normalize(mi.Vector3f(incoming_direction))
    outgoing = dr.normalize(mi.Vector3f(outgoing_direction))
    reference = polarization_reference_for_direction(reference, incoming)

    rotation_axis = dr.cross(incoming, outgoing)
    cosine = dr.clip(dr.dot(incoming, outgoing), -1.0, 1.0)
    denominator = dr.maximum(1.0 + cosine, 1e-8)
    first_cross = dr.cross(rotation_axis, reference)
    rotated = (
        reference
        + first_cross
        + dr.cross(rotation_axis, first_cross) / denominator
    )
    rotated = dr.select(cosine < -1.0 + 1e-7, reference, rotated)
    return polarization_reference_for_direction(rotated, outgoing)
