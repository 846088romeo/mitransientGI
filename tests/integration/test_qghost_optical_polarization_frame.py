import os

import numpy as np
import pytest


def _polarization_modules():
    dr = pytest.importorskip("drjit")
    mi = pytest.importorskip("mitsuba")

    if mi.variant() is None:
        mi.set_variant(os.environ.get("MITRANSIENT_VARIANT", "llvm_ad_rgb"))
    if mi.variant().startswith("scalar"):
        pytest.skip("optical polarization requires a non-scalar Mitsuba variant")

    from qghost_optical import BeamSplitter, OpticalPath
    from qghost_optical.path import transport_polarization_reference

    return dr, mi, BeamSplitter, OpticalPath, transport_polarization_reference


def test_polarization_reference_stays_transverse_when_ray_turns():
    dr, mi, _, _, transport_reference = _polarization_modules()
    incoming = mi.Vector3f(0.0, 0.0, 1.0)
    outgoing = mi.Vector3f(0.3, 0.0, mi.Float(np.sqrt(0.91)))

    reference = transport_reference(
        mi.Vector3f(1.0, 0.0, 0.0),
        incoming,
        outgoing,
    )
    dr.eval(reference)

    reference_value = np.asarray(reference).reshape(3)
    outgoing_value = np.asarray(outgoing).reshape(3)
    assert np.isclose(np.linalg.norm(reference_value), 1.0)
    assert np.isclose(np.dot(reference_value, outgoing_value), 0.0, atol=1e-6)


@pytest.mark.parametrize(
    ("q_component", "u_component", "expected_reflected"),
    [(1.0, 0.0, 0.5), (0.0, 1.0, 1.0)],
)
def test_pbs_projects_stokes_onto_its_rotated_eigenaxis(
    q_component, u_component, expected_reflected
):
    dr, mi, BeamSplitter, OpticalPath, _ = _polarization_modules()
    diagonal = mi.Float(np.sqrt(0.5))
    axis = mi.Vector3f(diagonal, diagonal, 0.0)
    splitter = BeamSplitter(
        center=mi.Point3f(0.0, 0.0, 1.0),
        normal=mi.Vector3f(0.0, 0.0, -1.0),
        right=mi.Vector3f(1.0, 0.0, 0.0),
        polarization_axis=axis,
        width=1.0,
        height=1.0,
        reflectance=1.0,
        transmittance=1.0,
        kind="polarizing",
        edge_softness=0.01,
    )
    path = OpticalPath(
        ray=mi.Ray3f(
            mi.Point3f(0.0),
            mi.Vector3f(0.0, 0.0, 1.0),
        ),
        weight=mi.Float(1.0),
        opl=mi.Float(0.0),
        emission_time_s=mi.Float(0.0),
        wavelength_nm=mi.Float(800.0),
        stokes=mi.Vector4f(1.0, q_component, u_component, 0.0),
        polarization_reference=mi.Vector3f(1.0, 0.0, 0.0),
    )

    result = splitter.interact(path)
    dr.eval(result)

    assert np.isclose(
        np.asarray(result.reflected_path.weight).item(),
        expected_reflected,
        atol=1e-6,
    )
    assert np.isclose(
        np.asarray(result.transmitted_path.weight).item(),
        1.0 - expected_reflected,
        atol=1e-6,
    )
    assert np.allclose(
        np.asarray(result.reflected_path.polarization_reference).reshape(3),
        np.asarray(axis).reshape(3),
        atol=1e-6,
    )
