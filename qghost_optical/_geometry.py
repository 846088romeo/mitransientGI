"""Shared differentiable geometry helpers for planar optical components."""

from __future__ import annotations

from typing import NamedTuple

import drjit as dr
import mitsuba as mi


class PlaneHit(NamedTuple):
    position: mi.Point3f
    distance: mi.Float
    local_x: mi.Float
    local_y: mi.Float
    forward_weight: mi.Float
    aperture_weight: mi.Float


def intersect_plane(
    ray: mi.Ray3f,
    center: mi.Point3f,
    normal: mi.Vector3f,
    right: mi.Vector3f,
    up: mi.Vector3f,
    edge_softness: float,
) -> PlaneHit:
    """Intersect a ray with a plane and compute smooth forward validity."""
    denominator = dr.dot(ray.d, normal)
    parallel = dr.abs(denominator) < 1e-8
    safe_denominator = dr.select(
        parallel,
        dr.select(denominator >= 0.0, 1e-8, -1e-8),
        denominator,
    )
    plane_distance = dr.dot(center - ray.o, normal) / safe_denominator
    distance = dr.select(
        parallel, mi.Float(0.0), dr.maximum(plane_distance, 0.0)
    )
    position = ray.o + distance * ray.d
    relative_position = position - center
    local_x = dr.dot(relative_position, right)
    local_y = dr.dot(relative_position, up)
    softness = edge_softness
    forward_weight = 1.0 / (
        1.0 + dr.exp(-plane_distance / softness)
    )
    forward_weight = dr.select(parallel, mi.Float(0.0), forward_weight)

    return PlaneHit(
        position,
        distance,
        local_x,
        local_y,
        forward_weight,
        forward_weight,
    )


def intersect_soft_rectangle(
    ray: mi.Ray3f,
    center: mi.Point3f,
    normal: mi.Vector3f,
    right: mi.Vector3f,
    up: mi.Vector3f,
    width: float,
    height: float,
    edge_softness: float,
) -> PlaneHit:
    """Intersect a ray with a rectangular plane using a smooth aperture."""
    hit = intersect_plane(ray, center, normal, right, up, edge_softness)
    softness = edge_softness
    edge_x = 1.0 / (
        1.0 + dr.exp(-(0.5 * width - dr.abs(hit.local_x)) / softness)
    )
    edge_y = 1.0 / (
        1.0 + dr.exp(-(0.5 * height - dr.abs(hit.local_y)) / softness)
    )
    aperture_weight = hit.forward_weight * edge_x * edge_y
    return PlaneHit(
        hit.position,
        hit.distance,
        hit.local_x,
        hit.local_y,
        hit.forward_weight,
        aperture_weight,
    )
