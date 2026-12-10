import os

import numpy as np
import pytest


def _optics_modules():
    dr = pytest.importorskip("drjit")
    mi = pytest.importorskip("mitsuba")

    if mi.variant() is None:
        mi.set_variant(os.environ.get("MITRANSIENT_VARIANT", "llvm_ad_rgb"))
    if mi.variant().startswith("scalar"):
        pytest.skip("differentiable optics require a non-scalar Mitsuba variant")

    from qghost_optical import BeamSplitter, OpticalPath

    return dr, mi, BeamSplitter, OpticalPath


def _splitter(BeamSplitter, **kwargs):
    import mitsuba as mi

    options = {
        "center": mi.Point3f(0.0, 0.0, 2.0),
        "normal": mi.Vector3f(0.0, 0.0, -1.0),
        "right": mi.Vector3f(1.0, 0.0, 0.0),
        "width": 1.0,
        "height": 1.0,
        "edge_softness": 0.01,
    }
    options.update(kwargs)
    return BeamSplitter(**options)


def test_non_polarizing_splitter_returns_weighted_branches():
    dr, mi, BeamSplitter, OpticalPath = _optics_modules()
    splitter = _splitter(
        BeamSplitter, reflectance=0.3, transmittance=0.6
    )
    path = OpticalPath(
        ray=mi.Ray3f(
            mi.Point3f(0.0, 0.0, 0.0),
            mi.Vector3f(0.0, 0.0, 1.0),
        ),
        weight=mi.Float(1.0),
        opl=mi.Float(0.0),
        emission_time_s=mi.Float(0.0),
        wavelength_nm=mi.Float(800.0),
        stokes=mi.Vector4f(1.0, 0.0, 0.0, 0.0),
        polarization_reference=mi.Vector3f(1.0, 0.0, 0.0),
    )

    result = splitter.interact(path)
    dr.eval(result)

    assert np.isclose(np.asarray(result.distance).item(), 2.0)
    assert np.isclose(np.asarray(result.reflected_path.weight).item(), 0.3)
    assert np.isclose(np.asarray(result.transmitted_path.weight).item(), 0.6)
    assert np.allclose(
        np.asarray(result.reflected_path.stokes).reshape(4),
        [1.0, 0.0, 0.0, 0.0],
    )
    assert np.allclose(
        np.asarray(result.transmitted_path.stokes).reshape(4),
        [1.0, 0.0, 0.0, 0.0],
    )
    assert np.allclose(
        np.asarray(result.reflected_path.ray.d).reshape(3), [0.0, 0.0, -1.0]
    )
    assert np.allclose(
        np.asarray(result.transmitted_path.ray.d).reshape(3), [0.0, 0.0, 1.0]
    )


@pytest.mark.parametrize(
    ("q_component", "expected_reflected", "expected_transmitted"),
    [
        (1.0, 1.0, 0.0),
        (-1.0, 0.0, 1.0),
    ],
)
def test_polarizing_splitter_routes_eigenpolarizations(
    q_component, expected_reflected, expected_transmitted
):
    dr, mi, BeamSplitter, OpticalPath = _optics_modules()
    splitter = _splitter(
        BeamSplitter,
        kind="polarizing",
        reflectance=1.0,
        transmittance=1.0,
    )
    path = OpticalPath(
        ray=mi.Ray3f(
            mi.Point3f(0.0, 0.0, 0.0),
            mi.Vector3f(0.0, 0.0, 1.0),
        ),
        weight=mi.Float(1.0),
        opl=mi.Float(0.0),
        emission_time_s=mi.Float(0.0),
        wavelength_nm=mi.Float(800.0),
        stokes=mi.Vector4f(1.0, q_component, 0.0, 0.0),
        polarization_reference=mi.Vector3f(1.0, 0.0, 0.0),
    )

    result = splitter.interact(path)
    dr.eval(result)

    assert np.isclose(
        np.asarray(result.reflected_path.weight).item(), expected_reflected
    )
    assert np.isclose(
        np.asarray(result.transmitted_path.weight).item(), expected_transmitted
    )
    assert np.allclose(
        np.asarray(result.reflected_path.stokes).reshape(4),
        [1.0, 1.0, 0.0, 0.0],
    )
    assert np.allclose(
        np.asarray(result.transmitted_path.stokes).reshape(4),
        [1.0, -1.0, 0.0, 0.0],
    )


def test_splitter_weight_gradient_with_respect_to_position():
    dr, mi, BeamSplitter, OpticalPath = _optics_modules()
    center_x = mi.Float(0.0)
    dr.enable_grad(center_x)
    splitter = _splitter(
        BeamSplitter,
        center=mi.Point3f(center_x, 0.0, 2.0),
        reflectance=1.0,
        transmittance=0.0,
        edge_softness=0.1,
    )
    path = OpticalPath(
        ray=mi.Ray3f(
            mi.Point3f(0.48, 0.0, 0.0),
            mi.Vector3f(0.0, 0.0, 1.0),
        ),
        weight=mi.Float(1.0),
        opl=mi.Float(0.0),
        emission_time_s=mi.Float(0.0),
        wavelength_nm=mi.Float(800.0),
        stokes=mi.Vector4f(1.0, 0.0, 0.0, 0.0),
        polarization_reference=mi.Vector3f(1.0, 0.0, 0.0),
    )

    reflected_weight = splitter.interact(path).reflected_path.weight
    dr.backward(reflected_weight)

    gradient = np.asarray(dr.grad(center_x)).item()
    assert np.isfinite(gradient)
    assert abs(gradient) > 0.0