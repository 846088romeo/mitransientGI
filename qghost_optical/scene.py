"""Single-surface scene interactions using Mitsuba BSDFs."""

from __future__ import annotations

from typing import NamedTuple

import drjit as dr
import mitsuba as mi

from .path import OpticalPath, transport_polarization_reference


class SurfaceBounce(NamedTuple):
    path: OpticalPath
    hit: mi.Bool
    position: mi.Point3f
    normal: mi.Vector3f
    distance: mi.Float


def scatter_once(
    path: OpticalPath,
    scene: mi.Scene,
    sample_direction: mi.Point2f,
    sample_component: mi.Float = 0.5,
    refractive_index: float = 1.0,
) -> SurfaceBounce:
    """Trace to the first surface and sample one reflected BSDF direction.

    The BSDF's RGB weight is reduced to luminance for the scalar photon
    throughput used by this simulator. Misses and surfaces without a sampled
    reflection return a path with zero weight. This is a one-bounce estimator,
    not a full scene path tracer.
    """
    if refractive_index <= 0.0:
        raise ValueError("refractive_index must be positive")

    with dr.resume_grad():
        si = scene.ray_intersect(path.ray)

    hit = si.is_valid()
    segment_distance = dr.select(hit, si.t, mi.Float(0.0))
    accumulated_opl = path.opl + segment_distance * refractive_index

    bsdf = si.bsdf(path.ray)
    context = mi.BSDFContext()
    context.type_mask = mi.BSDFFlags.Reflection
    bsdf_sample, bsdf_weight = bsdf.sample(
        context,
        si,
        mi.Float(sample_component),
        mi.Point2f(sample_direction),
        hit,
    )
    reflected = hit & (bsdf_sample.pdf > 0.0)
    scalar_bsdf_weight = mi.luminance(
        mi.unpolarized_spectrum(bsdf_weight)
    )
    output_weight = path.weight * dr.select(
        reflected, scalar_bsdf_weight, mi.Float(0.0)
    )

    spawned_ray = si.spawn_ray(si.to_world(bsdf_sample.wo))
    output_ray = mi.Ray3f(
        dr.select(reflected, spawned_ray.o, path.ray.o),
        dr.select(reflected, spawned_ray.d, path.ray.d),
    )
    position = dr.select(hit, si.p, path.ray.o)
    normal = dr.select(hit, si.sh_frame.n, mi.Vector3f(0.0))

    output_path = OpticalPath(
        ray=output_ray,
        weight=output_weight,
        opl=accumulated_opl,
        emission_time_s=path.emission_time_s,
        wavelength_nm=path.wavelength_nm,
        stokes=path.stokes,
        polarization_reference=transport_polarization_reference(
            path.polarization_reference,
            path.ray.d,
            output_ray.d,
        ),
    )
    return SurfaceBounce(
        path=output_path,
        hit=hit,
        position=position,
        normal=normal,
        distance=segment_distance,
    )
