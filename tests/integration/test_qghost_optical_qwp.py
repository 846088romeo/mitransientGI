import os

import numpy as np
import pytest


def _qwp_modules():
    dr = pytest.importorskip("drjit")
    mi = pytest.importorskip("mitsuba")

    if mi.variant() is None:
        mi.set_variant(os.environ.get("MITRANSIENT_VARIANT", "llvm_ad_rgb"))
    if mi.variant().startswith("scalar"):
        pytest.skip("optical QWP requires a non-scalar Mitsuba variant")

    from qghost_optical import OpticalPath, QWPResult, QuarterWavePlate

    return dr, mi, OpticalPath, QWPResult, QuarterWavePlate


def _plate(mi, fast_axis=None, retardance_rad=np.pi / 2.0, **kwargs):
    from qghost_optical import QuarterWavePlate

    if fast_axis is None:
        fast_axis = mi.Vector3f(1.0, 0.0, 0.0)
    options = {
        "center": mi.Point3f(0.0, 0.0, 1.0),
        "normal": mi.Vector3f(0.0, 0.0, 1.0),
        "right": mi.Vector3f(1.0, 0.0, 0.0),
        "fast_axis": fast_axis,
        "width": 0.02,
        "height": 0.02,
        "retardance_rad": retardance_rad,
        "edge_softness": 1e-4,
    }
    options.update(kwargs)
    return QuarterWavePlate(**options)


def _stokes_values(dr, stokes):
    dr.eval(stokes)
    return np.asarray(stokes).reshape(4)


def test_zero_retardance_leaves_any_stokes_state_unchanged():
    dr, mi, _, _, _ = _qwp_modules()
    plate = _plate(mi, retardance_rad=0.0)
    stokes = mi.Vector4f(1.0, 0.2, -0.3, 0.4)

    output = plate._transform_stokes(
        stokes,
        mi.Vector3f(0.0, 0.0, 1.0),
        mi.Vector3f(1.0, 0.0, 0.0),
    )

    assert np.allclose(_stokes_values(dr, output), [1.0, 0.2, -0.3, 0.4])


def test_qwp_aligned_with_reference_converts_45_degree_linear_to_circular():
    dr, mi, _, _, _ = _qwp_modules()
    plate = _plate(mi)

    output = plate._transform_stokes(
        mi.Vector4f(1.0, 0.0, 1.0, 0.0),
        mi.Vector3f(0.0, 0.0, 1.0),
        mi.Vector3f(1.0, 0.0, 0.0),
    )

    assert np.allclose(
        _stokes_values(dr, output),
        [1.0, 0.0, 0.0, -1.0],
        atol=1e-6,
    )


def test_rotated_qwp_converts_aligned_linear_state_to_opposite_circular_sign():
    dr, mi, _, _, _ = _qwp_modules()
    diagonal = mi.Float(np.sqrt(0.5))
    plate = _plate(mi, fast_axis=mi.Vector3f(diagonal, diagonal, 0.0))

    output = plate._transform_stokes(
        mi.Vector4f(1.0, 1.0, 0.0, 0.0),
        mi.Vector3f(0.0, 0.0, 1.0),
        mi.Vector3f(1.0, 0.0, 0.0),
    )

    assert np.allclose(
        _stokes_values(dr, output),
        [1.0, 0.0, 0.0, 1.0],
        atol=1e-6,
    )


def test_lossless_retarder_preserves_intensity_and_polarization_degree():
    dr, mi, _, _, _ = _qwp_modules()
    plate = _plate(mi, retardance_rad=0.73)
    input_stokes = mi.Vector4f(1.0, 0.2, -0.3, 0.4)

    output = _stokes_values(
        dr,
        plate._transform_stokes(
            input_stokes,
            mi.Vector3f(0.0, 0.0, 1.0),
            mi.Vector3f(1.0, 0.0, 0.0),
        ),
    )
    input_values = np.asarray(input_stokes).reshape(4)

    assert np.isclose(output[0], input_values[0])
    assert np.isclose(
        np.linalg.norm(output[1:]),
        np.linalg.norm(input_values[1:]),
        atol=1e-6,
    )


def test_interaction_updates_ray_opl_throughput_and_stokes():
    dr, mi, OpticalPath, QWPResult, _ = _qwp_modules()
    plate = _plate(mi)
    path = OpticalPath(
        ray=mi.Ray3f(
            mi.Point3f(0.0),
            mi.Vector3f(0.0, 0.0, 1.0),
        ),
        weight=mi.Float(0.8),
        opl=mi.Float(0.2),
        emission_time_s=mi.Float(2e-9),
        wavelength_nm=mi.Float(810.0),
        stokes=mi.Vector4f(1.0, 0.0, 1.0, 0.0),
        polarization_reference=mi.Vector3f(1.0, 0.0, 0.0),
    )

    result = plate.interact(path, refractive_index=1.5)
    dr.eval(result)

    assert isinstance(result, QWPResult)
    assert np.allclose(
        np.asarray(result.path.ray.o).reshape(3), [0.0, 0.0, 1.0]
    )
    assert np.allclose(
        np.asarray(result.path.ray.d).reshape(3), [0.0, 0.0, 1.0]
    )
    assert np.isclose(np.asarray(result.path.weight).item(), 0.8)
    assert np.isclose(np.asarray(result.path.opl).item(), 1.7)
    assert np.isclose(
        np.asarray(result.path.emission_time_s).item(), 2e-9
    )
    assert np.isclose(
        np.asarray(result.path.wavelength_nm).item(), 810.0
    )
    assert np.allclose(
        np.asarray(result.path.stokes).reshape(4),
        [1.0, 0.0, 0.0, -1.0],
        atol=1e-6,
    )
    assert np.allclose(
        np.asarray(result.path.polarization_reference).reshape(3),
        [1.0, 0.0, 0.0],
    )


@pytest.mark.parametrize(
    ("normal", "right", "fast_axis", "message"),
    [
        (
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            "normal must be non-zero",
        ),
        (
            (0.0, 0.0, 1.0),
            (0.0, 0.0, 2.0),
            (1.0, 0.0, 0.0),
            "right must not be parallel to normal",
        ),
        (
            (0.0, 0.0, 1.0),
            (1.0, 0.0, 0.0),
            (0.0, 0.0, 2.0),
            "fast_axis must not be parallel to normal",
        ),
    ],
)
def test_constructor_rejects_degenerate_orientation(
    normal, right, fast_axis, message
):
    _, mi, _, _, QuarterWavePlate = _qwp_modules()

    with pytest.raises(ValueError, match=message):
        QuarterWavePlate(
            center=mi.Point3f(0.0),
            normal=mi.Vector3f(*normal),
            right=mi.Vector3f(*right),
            fast_axis=mi.Vector3f(*fast_axis),
            width=0.02,
            height=0.02,
        )


def test_interaction_requires_positive_refractive_index():
    _, mi, OpticalPath, _, _ = _qwp_modules()
    plate = _plate(mi)
    path = OpticalPath(
        ray=mi.Ray3f(
            mi.Point3f(0.0),
            mi.Vector3f(0.0, 0.0, 1.0),
        ),
        weight=mi.Float(1.0),
        opl=mi.Float(0.0),
        emission_time_s=mi.Float(0.0),
        wavelength_nm=mi.Float(800.0),
        stokes=mi.Vector4f(1.0, 0.0, 0.0, 0.0),
        polarization_reference=mi.Vector3f(1.0, 0.0, 0.0),
    )

    with pytest.raises(ValueError, match="refractive_index"):
        plate.interact(path, refractive_index=0.0)
