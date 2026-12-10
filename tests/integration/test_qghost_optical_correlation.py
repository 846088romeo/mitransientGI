import os

import numpy as np
import pytest


def _correlation_modules():
    dr = pytest.importorskip("drjit")
    mi = pytest.importorskip("mitsuba")

    if mi.variant() is None:
        mi.set_variant(os.environ.get("MITRANSIENT_VARIANT", "llvm_ad_rgb"))
    if mi.variant().startswith("scalar"):
        pytest.skip("coincidence histogram requires a non-scalar Mitsuba variant")

    from qghost_optical import DetectorEvent, coincidence_histogram

    return dr, mi, DetectorEvent, coincidence_histogram


def _event(DetectorEvent, mi, times, weights, jitter_sigma_s=0.0):
    return DetectorEvent(
        position=mi.Point3f(0.0),
        weight=mi.Float(weights),
        opl=mi.Float(0.0),
        arrival_time_s=mi.Float(times),
        distance=mi.Float(0.0),
        aperture_weight=mi.Float(1.0),
        timing_jitter_sigma_s=jitter_sigma_s,
    )


def test_paired_event_histogram_accumulates_weighted_time_differences():
    dr, mi, DetectorEvent, coincidence_histogram = _correlation_modules()
    signal = _event(DetectorEvent, mi, [0.0, 0.0], [1.0, 1.0])
    bucket = _event(DetectorEvent, mi, [0.1, 0.3], [0.5, 0.25])

    histogram = coincidence_histogram(
        signal,
        bucket,
        bin_count=5,
        start_time_s=0.0,
        bin_width_s=0.1,
    )
    dr.eval(histogram)
    values = np.asarray(histogram)

    assert np.isclose(values.sum(), 0.75)
    assert np.isclose(values[1], 0.5)
    assert np.isclose(values[3], 0.25)


def test_jitter_spreads_coincidence_probability_across_time_bins():
    dr, mi, DetectorEvent, coincidence_histogram = _correlation_modules()
    signal = _event(
        DetectorEvent,
        mi,
        [0.0],
        [1.0],
        jitter_sigma_s=50e-12,
    )
    bucket = _event(
        DetectorEvent,
        mi,
        [0.0],
        [1.0],
        jitter_sigma_s=50e-12,
    )

    histogram = coincidence_histogram(
        signal,
        bucket,
        bin_count=21,
        start_time_s=-500e-12,
        bin_width_s=50e-12,
    )
    dr.eval(histogram)
    values = np.asarray(histogram)

    assert values[10] == np.max(values)
    assert 0.99 < values.sum() <= 1.0


def test_soft_histogram_has_a_nonzero_time_gradient():
    dr, mi, DetectorEvent, coincidence_histogram = _correlation_modules()
    bucket_time = mi.Float(1.5)
    dr.enable_grad(bucket_time)
    signal = _event(DetectorEvent, mi, [0.0], [1.0])
    bucket = _event(DetectorEvent, mi, bucket_time, [1.0])

    histogram = coincidence_histogram(
        signal,
        bucket,
        bin_count=4,
        start_time_s=0.0,
        bin_width_s=1.0,
    )
    bin_coordinates = mi.Float([0.0, 1.0, 2.0, 3.0])
    loss = dr.sum(histogram * bin_coordinates)
    dr.backward(loss)

    assert np.isclose(
        np.asarray(dr.grad(bucket_time)).item(),
        1.0,
        rtol=1e-5,
    )


def test_planar_detector_applies_efficiency_and_reports_jitter_width():
    dr, mi, _, _ = _correlation_modules()
    from qghost_optical import OpticalPath, PlanarDetector

    path = OpticalPath(
        ray=mi.Ray3f(
            mi.Point3f(0.0),
            mi.Vector3f(0.0, 0.0, 1.0),
        ),
        weight=mi.Float(0.8),
        opl=mi.Float(0.0),
        emission_time_s=mi.Float(0.0),
        wavelength_nm=mi.Float(810.0),
        stokes=mi.Vector4f(1.0, 0.0, 0.0, 0.0),
        polarization_reference=mi.Vector3f(1.0, 0.0, 0.0),
    )
    detector = PlanarDetector(
        center=mi.Point3f(0.0, 0.0, 1.0),
        normal=mi.Vector3f(0.0, 0.0, 1.0),
        right=mi.Vector3f(1.0, 0.0, 0.0),
        width=1.0,
        height=1.0,
        efficiency=0.25,
        jitter_sigma_ps=40.0,
    )

    event = detector.detect(path)
    dr.eval(event)

    assert np.isclose(np.asarray(event.weight).item(), 0.2)
    assert event.timing_jitter_sigma_s == 40e-12
