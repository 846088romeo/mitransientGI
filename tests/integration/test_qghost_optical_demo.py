import argparse

import numpy as np
import pytest


def test_lens_free_demo_routes_pairs_to_both_detectors():
    pytest.importorskip("drjit")
    pytest.importorskip("mitsuba")
    from examples.run_qghost_optical_demo import _simulate

    args = argparse.Namespace(
        pairs=8,
        pump_nm=400.0,
        cone_angle_deg=2.0,
        no_lenses=True,
        variant="llvm_ad_rgb",
    )
    histogram, signal_weights, bucket_weights, _ = _simulate(args)

    assert np.all(signal_weights > 0.9)
    assert np.all(bucket_weights > 0.9)
    assert histogram.sum() > 7.0
