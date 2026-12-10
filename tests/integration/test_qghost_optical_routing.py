import os

import numpy as np
import pytest


def _routing_modules():
    dr = pytest.importorskip("drjit")
    mi = pytest.importorskip("mitsuba")

    if mi.variant() is None:
        mi.set_variant(os.environ.get("MITRANSIENT_VARIANT", "llvm_ad_rgb"))
    if mi.variant().startswith("scalar"):
        pytest.skip("optical routing requires a non-scalar Mitsuba variant")

    from qghost_optical import (
        OpticalPath,
        PlanarMirror,
        RectangularTransmissionMask,
    )

    return dr, mi, OpticalPath, PlanarMirror, RectangularTransmissionMask


def _path(mi, x=0.0):
    _, _, OpticalPath, _, _ = _routing_modules()
    return OpticalPath(
        ray=mi.Ray3f(
            mi.Point3f(x, 0.0, 0.0),
            mi.Vector3f(0.0, 0.0, 1.0),
        ),
        weight=mi.Float(1.0),
        opl=mi.Float(0.0),
        emission_time_s=mi.Float(0.0),
        wavelength_nm=mi.Float(800.0),
        stokes=mi.Vector4f(1.0, 1.0, 0.0, 0.0),
        polarization_reference=mi.Vector3f(1.0, 0.0, 0.0),
    )


def test_planar_mirror_redirects_ray_and_adds_path_length():
    dr, mi, _, PlanarMirror, _ = _routing_modules()
    mirror = PlanarMirror(
        center=mi.Point3f(0.0, 0.0, 1.0),
        normal=mi.Vector3f(0.0, -1.0, 1.0),
        right=mi.Vector3f(1.0, 0.0, 0.0),
        width=1.0,
        height=1.0,
    )

    result = mirror.interact(_path(mi))
    dr.eval(result)

    assert np.allclose(
        np.asarray(result.path.ray.d).reshape(3),
        [0.0, 1.0, 0.0],
        atol=1e-6,
    )
    assert np.isclose(np.asarray(result.path.opl).item(), 1.0)
    assert np.isclose(np.asarray(result.path.weight).item(), 1.0)


def test_transmission_mask_passes_opening_and_blocks_opaque_area():
    dr, mi, _, _, RectangularTransmissionMask = _routing_modules()
    mask = RectangularTransmissionMask(
        center=mi.Point3f(0.0, 0.0, 1.0),
        normal=mi.Vector3f(0.0, 0.0, 1.0),
        right=mi.Vector3f(1.0, 0.0, 0.0),
        width=0.04,
        height=0.04,
        openings=((0.0, 0.0, 0.01, 0.01),),
        edge_softness=1e-4,
    )

    transmitted = mask.interact(_path(mi, x=0.0))
    blocked = mask.interact(_path(mi, x=0.015))
    dr.eval(transmitted, blocked)

    assert np.asarray(transmitted.path.weight).item() > 0.99
    assert np.asarray(blocked.path.weight).item() < 0.01
    assert np.isclose(np.asarray(transmitted.path.opl).item(), 1.0)
