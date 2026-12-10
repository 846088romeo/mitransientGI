import os

import numpy as np
import pytest


def _scene_modules():
    dr = pytest.importorskip("drjit")
    mi = pytest.importorskip("mitsuba")

    if mi.variant() is None:
        mi.set_variant(os.environ.get("MITRANSIENT_VARIANT", "llvm_ad_rgb"))
    if mi.variant().startswith("scalar"):
        pytest.skip("scene transport requires a non-scalar Mitsuba variant")

    from qghost_optical import OpticalPath, scatter_once

    return dr, mi, OpticalPath, scatter_once


def test_scene_interaction_traces_and_samples_one_reflection():
    dr, mi, OpticalPath, scatter_once = _scene_modules()
    scene = mi.load_dict({
        "type": "scene",
        "shape": {
            "type": "sphere",
            "to_world": mi.ScalarTransform4f.translate([0.0, 0.0, 2.0]),
            "bsdf": {
                "type": "diffuse",
                "reflectance": 0.8,
            },
        },
    })
    path = OpticalPath(
        ray=mi.Ray3f(
            mi.Point3f(0.0),
            mi.Vector3f(0.0, 0.0, 1.0),
        ),
        weight=mi.Float(0.7),
        opl=mi.Float(0.2),
        emission_time_s=mi.Float(1e-9),
        wavelength_nm=mi.Float(810.0),
        stokes=mi.Vector4f(1.0, 0.0, 0.0, 0.0),
        polarization_reference=mi.Vector3f(1.0, 0.0, 0.0),
    )

    bounce = scatter_once(
        path,
        scene,
        sample_direction=mi.Point2f(0.5),
        sample_component=0.5,
    )
    dr.eval(bounce)

    assert bool(np.asarray(bounce.hit).item())
    assert np.isclose(np.asarray(bounce.distance).item(), 1.0)
    assert np.isclose(np.asarray(bounce.path.opl).item(), 1.2)
    assert np.isclose(np.asarray(bounce.path.weight).item(), 0.56)
    assert np.asarray(bounce.path.ray.d.z).item() < 0.0
    assert np.isclose(
        np.asarray(bounce.path.wavelength_nm).item(), 810.0
    )


def test_miss_returns_zero_weight_without_invalidating_path():
    dr, mi, OpticalPath, scatter_once = _scene_modules()
    scene = mi.load_dict({
        "type": "scene",
        "shape": {
            "type": "sphere",
            "to_world": mi.ScalarTransform4f.translate([0.0, 0.0, 2.0]),
            "bsdf": {
                "type": "diffuse",
                "reflectance": 0.8,
            },
        },
    })
    path = OpticalPath(
        ray=mi.Ray3f(
            mi.Point3f(3.0, 0.0, 0.0),
            mi.Vector3f(0.0, 0.0, 1.0),
        ),
        weight=mi.Float(1.0),
        opl=mi.Float(0.0),
        emission_time_s=mi.Float(0.0),
        wavelength_nm=mi.Float(810.0),
        stokes=mi.Vector4f(1.0, 0.0, 0.0, 0.0),
        polarization_reference=mi.Vector3f(1.0, 0.0, 0.0),
    )

    bounce = scatter_once(
        path,
        scene,
        sample_direction=mi.Point2f(0.5),
    )
    dr.eval(bounce)

    assert not bool(np.asarray(bounce.hit).item())
    assert np.isclose(np.asarray(bounce.path.weight).item(), 0.0)
    assert np.all(np.isfinite(np.asarray(bounce.path.ray.o)))


def test_type_ii_pair_reaches_bucket_and_spad_with_a_coincidence_peak():
    dr = pytest.importorskip("drjit")
    mi = pytest.importorskip("mitsuba")

    if mi.variant() is None:
        mi.set_variant(os.environ.get("MITRANSIENT_VARIANT", "llvm_ad_rgb"))
    if mi.variant().startswith("scalar"):
        pytest.skip("scene transport requires a non-scalar Mitsuba variant")

    from qghost_optical import (
        BBOCrystal,
        BeamSplitter,
        PlanarDetector,
        PumpLaser,
        SPDCPairSource,
        coincidence_histogram,
        scatter_once,
    )

    pair = SPDCPairSource(
        PumpLaser(405.0, mi.Vector3f(0.0, 0.0, 1.0)),
        BBOCrystal(mi.Point3f(0.0), length_mm=3.0),
    ).sample_pair(
        mi.Point2f(0.5, 0.5),
        crystal_depth_sample=0.5,
        emission_time_s=3e-9,
    )
    splitter = BeamSplitter(
        center=mi.Point3f(0.0, 0.0, 1.0),
        normal=mi.Vector3f(0.0, 0.0, -1.0),
        right=mi.Vector3f(1.0, 0.0, 0.0),
        width=1.0,
        height=1.0,
        reflectance=1.0,
        transmittance=1.0,
        kind="polarizing",
        edge_softness=0.01,
    )
    signal_reflected = splitter.interact(pair.signal).reflected_path
    idler_transmitted = splitter.interact(pair.idler).transmitted_path
    object_scene = mi.load_dict({
        "type": "scene",
        "shape": {
            "type": "sphere",
            "to_world": mi.ScalarTransform4f.translate([0.0, 0.0, -2.0]),
            "bsdf": {
                "type": "diffuse",
                "reflectance": 0.8,
            },
        },
    })
    reflected_from_object = scatter_once(
        signal_reflected,
        object_scene,
        sample_direction=mi.Point2f(0.5),
        sample_component=0.5,
    ).path
    bucket = PlanarDetector(
        center=mi.Point3f(0.0, 0.0, 0.0),
        normal=mi.Vector3f(0.0, 0.0, -1.0),
        right=mi.Vector3f(1.0, 0.0, 0.0),
        width=2.0,
        height=2.0,
        efficiency=0.5,
        jitter_sigma_ps=25.0,
    ).detect(reflected_from_object)
    spad = PlanarDetector(
        center=mi.Point3f(0.0, 0.0, 2.0),
        normal=mi.Vector3f(0.0, 0.0, 1.0),
        right=mi.Vector3f(1.0, 0.0, 0.0),
        width=2.0,
        height=2.0,
        efficiency=0.4,
        jitter_sigma_ps=25.0,
    ).detect(idler_transmitted)

    expected_delay = 2.0 / 299792458.0
    histogram = coincidence_histogram(
        spad,
        bucket,
        bin_count=101,
        start_time_s=expected_delay - 500e-12,
        bin_width_s=10e-12,
    )
    dr.eval(bucket, spad, histogram)

    assert np.asarray(bucket.weight).item() > 0.0
    assert np.asarray(spad.weight).item() > 0.0
    assert np.argmax(np.asarray(histogram)) in (49, 50, 51)
