import os

import numpy as np
import pytest


def _optical_modules():
    dr = pytest.importorskip("drjit")
    mi = pytest.importorskip("mitsuba")

    if mi.variant() is None:
        mi.set_variant(os.environ.get("MITRANSIENT_VARIANT", "llvm_ad_rgb"))
    if mi.variant().startswith("scalar"):
        pytest.skip("optical transport requires a non-scalar Mitsuba variant")

    from qghost_optical import (
        BeamSplitter,
        OpticalPath,
        PlanarDetector,
    )

    return dr, mi, BeamSplitter, OpticalPath, PlanarDetector


def test_splitter_branches_accumulate_optical_length_and_detector_time():
    dr, mi, BeamSplitter, OpticalPath, PlanarDetector = (
        _optical_modules()
    )
    splitter = BeamSplitter(
        center=mi.Point3f(0.0, 0.0, 2.0),
        normal=mi.Vector3f(0.0, 0.0, -1.0),
        right=mi.Vector3f(1.0, 0.0, 0.0),
        width=1.0,
        height=1.0,
        reflectance=0.25,
        transmittance=0.75,
        edge_softness=0.01,
    )
    source_path = OpticalPath(
        ray=mi.Ray3f(
            mi.Point3f(0.0, 0.0, 0.0),
            mi.Vector3f(0.0, 0.0, 1.0),
        ),
        weight=mi.Float(0.8),
        opl=mi.Float(0.25),
        emission_time_s=mi.Float(2e-9),
        wavelength_nm=mi.Float(810.0),
        stokes=mi.Vector4f(1.0, 0.0, 0.0, 0.0),
        polarization_reference=mi.Vector3f(1.0, 0.0, 0.0),
    )

    result = splitter.interact(source_path)
    reflected = result.reflected_path
    transmitted = result.transmitted_path
    reflected_detector = PlanarDetector(
        center=mi.Point3f(0.0, 0.0, 1.0),
        normal=mi.Vector3f(0.0, 0.0, 1.0),
        right=mi.Vector3f(1.0, 0.0, 0.0),
        width=1.0,
        height=1.0,
        edge_softness=0.01,
    )
    transmitted_detector = PlanarDetector(
        center=mi.Point3f(0.0, 0.0, 3.0),
        normal=mi.Vector3f(0.0, 0.0, 1.0),
        right=mi.Vector3f(1.0, 0.0, 0.0),
        width=1.0,
        height=1.0,
        edge_softness=0.01,
    )
    reflected_event = reflected_detector.detect(reflected)
    transmitted_event = transmitted_detector.detect(transmitted)
    dr.eval(reflected_event, transmitted_event)

    assert np.isclose(np.asarray(reflected_event.weight).item(), 0.2)
    assert np.isclose(np.asarray(transmitted_event.weight).item(), 0.6)
    assert np.isclose(np.asarray(reflected_event.opl).item(), 3.25)
    assert np.isclose(np.asarray(transmitted_event.opl).item(), 3.25)
    expected_time = 2e-9 + 3.25 / 299792458.0
    assert np.isclose(
        np.asarray(reflected_event.arrival_time_s).item(), expected_time
    )
    assert np.isclose(
        np.asarray(transmitted_event.arrival_time_s).item(), expected_time
    )


def test_arrival_time_gradient_flows_through_the_optical_path():
    dr, mi, BeamSplitter, OpticalPath, PlanarDetector = (
        _optical_modules()
    )
    splitter_z = mi.Float(2.0)
    dr.enable_grad(splitter_z)
    splitter = BeamSplitter(
        center=mi.Point3f(0.0, 0.0, splitter_z),
        normal=mi.Vector3f(0.0, 0.0, -1.0),
        right=mi.Vector3f(1.0, 0.0, 0.0),
        width=1.0,
        height=1.0,
        reflectance=1.0,
        transmittance=0.0,
        edge_softness=0.01,
    )
    source_path = OpticalPath(
        ray=mi.Ray3f(
            mi.Point3f(0.0, 0.0, 0.0),
            mi.Vector3f(0.0, 0.0, 1.0),
        ),
        weight=mi.Float(1.0),
        opl=mi.Float(0.0),
        emission_time_s=mi.Float(0.0),
        wavelength_nm=mi.Float(810.0),
        stokes=mi.Vector4f(1.0, 0.0, 0.0, 0.0),
        polarization_reference=mi.Vector3f(1.0, 0.0, 0.0),
    )
    reflected = splitter.interact(source_path).reflected_path
    detector = PlanarDetector(
        center=mi.Point3f(0.0, 0.0, 1.0),
        normal=mi.Vector3f(0.0, 0.0, 1.0),
        right=mi.Vector3f(1.0, 0.0, 0.0),
        width=1.0,
        height=1.0,
        edge_softness=0.01,
    )
    arrival_time = detector.detect(reflected).arrival_time_s
    dr.backward(arrival_time)

    gradient = np.asarray(dr.grad(splitter_z)).item()
    assert np.isclose(gradient, 2.0 / 299792458.0, rtol=1e-5)
