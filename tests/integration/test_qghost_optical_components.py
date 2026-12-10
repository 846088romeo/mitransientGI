import os

import numpy as np
import pytest


def _component_modules():
    dr = pytest.importorskip("drjit")
    mi = pytest.importorskip("mitsuba")

    if mi.variant() is None:
        mi.set_variant(os.environ.get("MITRANSIENT_VARIANT", "llvm_ad_rgb"))
    if mi.variant().startswith("scalar"):
        pytest.skip("optical components require a non-scalar Mitsuba variant")

    from qghost_optical import (
        BandPassFilter,
        DShapedMirror,
        LongPassFilter,
        OpticalPath,
        ShortPassFilter,
        ThinLens,
    )

    return (
        dr,
        mi,
        BandPassFilter,
        DShapedMirror,
        LongPassFilter,
        OpticalPath,
        ShortPassFilter,
        ThinLens,
    )


def _path(mi, origin, direction, wavelength_nm=800.0):
    from qghost_optical import OpticalPath

    return OpticalPath(
        ray=mi.Ray3f(mi.Point3f(*origin), mi.Vector3f(*direction)),
        weight=mi.Float(1.0),
        opl=mi.Float(0.0),
        emission_time_s=mi.Float(0.0),
        wavelength_nm=mi.Float(wavelength_nm),
        stokes=mi.Vector4f(1.0, 1.0, 0.0, 0.0),
        polarization_reference=mi.Vector3f(1.0, 0.0, 0.0),
    )


def test_thin_lens_focuses_a_parallel_off_axis_ray():
    dr, mi, _, _, _, _, _, ThinLens = _component_modules()
    lens = ThinLens(
        center=mi.Point3f(0.0),
        axis=mi.Vector3f(0.0, 0.0, 1.0),
        right=mi.Vector3f(1.0, 0.0, 0.0),
        focal_length_mm=50.0,
        aperture_diameter_mm=20.0,
    )
    path = _path(mi, (0.005, 0.0, -0.1), (0.0, 0.0, 1.0))

    result = lens.interact(path)
    dr.eval(result)
    focal_plane_x = (
        np.asarray(result.path.ray.o.x).item()
        + 0.05
        * np.asarray(result.path.ray.d.x).item()
        / np.asarray(result.path.ray.d.z).item()
    )

    assert np.isclose(np.asarray(result.path.weight).item(), 1.0)
    assert np.isclose(np.asarray(result.path.opl).item(), 0.1)
    assert abs(focal_plane_x) < 1e-8


def test_d_mirror_separates_opposite_sides_of_the_pair():
    dr, mi, _, DShapedMirror, _, _, _, _ = _component_modules()
    d_mirror = DShapedMirror(
        center=mi.Point3f(0.0, 0.0, 1.0),
        normal=mi.Vector3f(0.0, -1.0, 1.0),
        right=mi.Vector3f(1.0, 0.0, 0.0),
        edge_axis=mi.Vector3f(1.0, 0.0, 0.0),
        width=1.0,
        height=1.0,
        reflecting_side=1,
        edge_softness=0.005,
    )
    signal = d_mirror.interact(
        _path(mi, (0.2, 0.0, 0.0), (0.0, 0.0, 1.0))
    )
    idler = d_mirror.interact(
        _path(mi, (-0.2, 0.0, 0.0), (0.0, 0.0, 1.0))
    )
    dr.eval(signal, idler)

    assert np.asarray(signal.reflected_path.weight).item() > 0.99
    assert np.asarray(signal.transmitted_path.weight).item() < 0.01
    assert np.asarray(idler.reflected_path.weight).item() < 0.01
    assert np.asarray(idler.transmitted_path.weight).item() > 0.99
    assert np.allclose(
        np.asarray(signal.reflected_path.ray.d).reshape(3),
        [0.0, 1.0, 0.0],
        atol=1e-6,
    )
    assert np.allclose(
        np.asarray(idler.transmitted_path.ray.d).reshape(3),
        [0.0, 0.0, 1.0],
        atol=1e-6,
    )


@pytest.mark.parametrize(
    ("filter_type", "wavelength", "expected_transmission"),
    [
        ("short", 405.0, 1.0),
        ("short", 810.0, 0.0),
        ("long", 405.0, 0.0),
        ("long", 810.0, 1.0),
        ("band", 800.0, 1.0),
    ],
)
def test_setup_filters_apply_smooth_spectral_weights(
    filter_type, wavelength, expected_transmission
):
    dr, mi, BandPassFilter, _, LongPassFilter, _, ShortPassFilter, _ = (
        _component_modules()
    )
    if filter_type == "short":
        spectral_filter = ShortPassFilter(450.0, edge_width_nm=1.0)
    elif filter_type == "long":
        spectral_filter = LongPassFilter(650.0, edge_width_nm=1.0)
    else:
        spectral_filter = BandPassFilter(
            center_nm=800.0,
            bandwidth_nm=40.0,
            edge_width_nm=1.0,
        )

    result = spectral_filter.apply(
        _path(mi, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), wavelength)
    )
    dr.eval(result)

    assert np.isclose(
        np.asarray(result.transmission).item(),
        expected_transmission,
        atol=1e-6,
    )


def test_experiment_spec_records_known_values_and_unknown_distances():
    from qghost_optical import EXPERIMENT_SETUP

    lenses = {lens.name: lens for lens in EXPERIMENT_SETUP.lenses}
    filters = {item.name: item for item in EXPERIMENT_SETUP.filters}

    assert EXPERIMENT_SETUP.pump_wavelength_nm is None
    assert EXPERIMENT_SETUP.spdc_phase_matching == "type_i"
    assert lenses["L2"].focal_length_mm == 75.0
    assert lenses["L2"].distance_to_next_mm is None
    assert filters["SP"].cutoff_nm == 450.0
    assert filters["BP_signal"].center_nm == 800.0
    assert filters["BP_signal"].bandwidth_nm is None
    assert "DM" in EXPERIMENT_SETUP.shared_components
    assert EXPERIMENT_SETUP.idler_components[-1] == "bucket_detector"
