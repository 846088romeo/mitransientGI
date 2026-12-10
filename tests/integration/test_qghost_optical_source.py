import os

import numpy as np
import pytest


def _source_modules():
    dr = pytest.importorskip("drjit")
    mi = pytest.importorskip("mitsuba")

    if mi.variant() is None:
        mi.set_variant(os.environ.get("MITRANSIENT_VARIANT", "llvm_ad_rgb"))
    if mi.variant().startswith("scalar"):
        pytest.skip("SPDC source requires a non-scalar Mitsuba variant")

    from qghost_optical import (
        BBOCrystal,
        BeamSplitter,
        PumpLaser,
        SPDCPairSource,
    )

    return dr, mi, BBOCrystal, BeamSplitter, PumpLaser, SPDCPairSource


def test_type_ii_bbo_source_generates_degenerate_collinear_pair():
    dr, mi, BBOCrystal, _, PumpLaser, SPDCPairSource = _source_modules()
    pump = PumpLaser(
        wavelength_nm=405.0,
        direction=mi.Vector3f(0.0, 0.0, 1.0),
    )
    crystal = BBOCrystal(
        center=mi.Point3f(0.0, 0.0, 0.0),
        length_mm=3.0,
        phase_matching="type_ii",
    )
    source = SPDCPairSource(pump, crystal)

    pair = source.sample_pair(
        sample=mi.Point2f(0.25, 0.5),
        crystal_depth_sample=0.5,
        emission_time_s=2e-9,
    )
    dr.eval(pair)

    assert np.isclose(np.asarray(pair.signal.wavelength_nm).item(), 810.0)
    assert np.isclose(np.asarray(pair.idler.wavelength_nm).item(), 810.0)
    assert np.allclose(
        np.asarray(pair.signal.ray.d).reshape(3), [0.0, 0.0, 1.0]
    )
    assert np.allclose(
        np.asarray(pair.idler.ray.d).reshape(3), [0.0, 0.0, 1.0]
    )
    assert np.isclose(
        np.asarray(pair.signal.emission_time_s).item(),
        np.asarray(pair.idler.emission_time_s).item(),
    )
    assert np.asarray(pair.signal.stokes[1]).item() == 1.0
    assert np.asarray(pair.idler.stokes[1]).item() == -1.0


def test_type_ii_pair_is_separated_by_ideal_polarizing_splitter():
    dr, mi, BBOCrystal, BeamSplitter, PumpLaser, SPDCPairSource = (
        _source_modules()
    )
    source = SPDCPairSource(
        PumpLaser(405.0, mi.Vector3f(0.0, 0.0, 1.0)),
        BBOCrystal(
            center=mi.Point3f(0.0, 0.0, 0.0),
            length_mm=3.0,
            phase_matching="type_ii",
        ),
    )
    pair = source.sample_pair(mi.Point2f(0.5, 0.25), 0.5)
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

    signal_result = splitter.interact(pair.signal)
    idler_result = splitter.interact(pair.idler)
    signal_reflected = signal_result.reflected_path
    signal_transmitted = signal_result.transmitted_path
    idler_reflected = idler_result.reflected_path
    idler_transmitted = idler_result.transmitted_path
    dr.eval(
        signal_reflected,
        signal_transmitted,
        idler_reflected,
        idler_transmitted,
    )

    assert np.isclose(np.asarray(signal_reflected.weight).item(), 1.0)
    assert np.isclose(np.asarray(signal_transmitted.weight).item(), 0.0)
    assert np.isclose(np.asarray(idler_reflected.weight).item(), 0.0)
    assert np.isclose(np.asarray(idler_transmitted.weight).item(), 1.0)
    assert np.allclose(
        np.asarray(signal_reflected.stokes).reshape(4),
        [1.0, 1.0, 0.0, 0.0],
    )
    assert np.allclose(
        np.asarray(idler_transmitted.stokes).reshape(4),
        [1.0, -1.0, 0.0, 0.0],
    )
    assert np.allclose(
        np.asarray(signal_reflected.ray.d).reshape(3), [0.0, 0.0, -1.0]
    )
    assert np.allclose(
        np.asarray(idler_transmitted.ray.d).reshape(3), [0.0, 0.0, 1.0]
    )


def test_spdc_source_enforces_energy_conservation():
    _, mi, BBOCrystal, _, PumpLaser, SPDCPairSource = _source_modules()
    pump = PumpLaser(405.0, mi.Vector3f(0.0, 0.0, 1.0))
    crystal = BBOCrystal(mi.Point3f(0.0), 3.0)

    source = SPDCPairSource(
        pump,
        crystal,
        signal_wavelength_nm=700.0,
    )
    assert np.isclose(
        source.signal_wavelength_nm,
        700.0,
    )
    assert np.isclose(
        1.0 / source.signal_wavelength_nm
        + 1.0 / source.idler_wavelength_nm,
        1.0 / pump.wavelength_nm,
    )

    with pytest.raises(ValueError, match="energy conservation"):
        SPDCPairSource(
            pump,
            crystal,
            signal_wavelength_nm=700.0,
            idler_wavelength_nm=800.0,
        )
