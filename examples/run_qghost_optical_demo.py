#!/usr/bin/env python3
"""Run an illustrative, Python-configured qghost_optical bench."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mitsuba as mi


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a simplified optical ghost-imaging demonstration. "
            "Its geometry is illustrative, not the measured experiment."
        )
    )
    parser.add_argument("--pairs", type=int, default=128)
    parser.add_argument("--pump-nm", type=float, default=400.0)
    parser.add_argument("--cone-angle-deg", type=float, default=2.0)
    parser.add_argument(
        "--no-lenses",
        action="store_true",
        help="Skip L0-L6 and propagate rays directly between components.",
    )
    parser.add_argument("--variant", default="llvm_ad_rgb")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output/qghost_optical_demo.npz"),
    )
    return parser.parse_args()


def _replace_weight(path, weight):
    return path._replace(weight=path.weight * weight)


def _simulate(args: argparse.Namespace):
    if args.pairs <= 0:
        raise ValueError("--pairs must be positive")
    if args.pump_nm <= 0.0:
        raise ValueError("--pump-nm must be positive")
    if not 0.0 <= args.cone_angle_deg < 90.0:
        raise ValueError("--cone-angle-deg must be in [0, 90)")

    mi.set_variant(args.variant)
    import drjit as dr
    from qghost_optical import (
        BandPassFilter,
        BBOCrystal,
        DShapedMirror,
        LongPassFilter,
        OpticalPath,
        PlanarDetector,
        PlanarMirror,
        PumpLaser,
        RectangularTransmissionMask,
        SPDCPairSource,
        ShortPassFilter,
        ThinLens,
        coincidence_histogram,
    )

    pump = PumpLaser(
        wavelength_nm=args.pump_nm,
        direction=mi.Vector3f(0.0, 0.0, 1.0),
    )
    crystal = BBOCrystal(
        center=mi.Point3f(0.0),
        length_mm=3.0,
        phase_matching="type_i",
        cone_half_angle_deg=args.cone_angle_deg,
    )
    source = SPDCPairSource(pump, crystal)

    pump_filter = ShortPassFilter(cutoff_nm=450.0)
    long_pass = LongPassFilter(cutoff_nm=650.0)
    signal_band_pass = BandPassFilter(
        center_nm=800.0, bandwidth_nm=40.0
    )
    idler_band_pass = BandPassFilter(
        center_nm=800.0, bandwidth_nm=40.0
    )
    pump_transmission = pump_filter.transmission(
        mi.Float(pump.wavelength_nm)
    )

    lens_l0 = ThinLens(
        center=mi.Point3f(0.0, 0.0, 0.05),
        axis=mi.Vector3f(0.0, 0.0, 1.0),
        right=mi.Vector3f(1.0, 0.0, 0.0),
        focal_length_mm=50.0,
        aperture_diameter_mm=30.0,
    )
    d_mirror = DShapedMirror(
        center=mi.Point3f(0.0, 0.0, 0.15),
        normal=mi.Vector3f(0.0, -1.0, 1.0),
        right=mi.Vector3f(1.0, 0.0, 0.0),
        edge_axis=mi.Vector3f(1.0, 0.0, 0.0),
        width=0.03,
        height=0.05,
        reflecting_side=1,
        edge_softness=1e-4,
    )

    mirror_m = PlanarMirror(
        center=mi.Point3f(0.0, 0.20, 0.15),
        normal=mi.Vector3f(1.0, -1.0, 0.0),
        right=mi.Vector3f(0.0, 0.0, 1.0),
        width=0.05,
        height=0.05,
    )
    lens_l1 = ThinLens(
        center=mi.Point3f(0.30, 0.20, 0.15),
        axis=mi.Vector3f(1.0, 0.0, 0.0),
        right=mi.Vector3f(0.0, 1.0, 0.0),
        focal_length_mm=50.0,
        aperture_diameter_mm=40.0,
    )
    lens_l2 = ThinLens(
        center=mi.Point3f(0.45, 0.20, 0.15),
        axis=mi.Vector3f(1.0, 0.0, 0.0),
        right=mi.Vector3f(0.0, 1.0, 0.0),
        focal_length_mm=75.0,
        aperture_diameter_mm=40.0,
    )
    signal_detector = PlanarDetector(
        center=mi.Point3f(0.70, 0.20, 0.15),
        normal=mi.Vector3f(1.0, 0.0, 0.0),
        right=mi.Vector3f(0.0, 1.0, 0.0),
        width=0.20,
        height=0.20,
        efficiency=1.0,
    )

    lens_l3 = ThinLens(
        center=mi.Point3f(0.0, 0.0, 0.25),
        axis=mi.Vector3f(0.0, 0.0, 1.0),
        right=mi.Vector3f(1.0, 0.0, 0.0),
        focal_length_mm=45.0,
        aperture_diameter_mm=40.0,
    )
    lens_l4 = ThinLens(
        center=mi.Point3f(0.0, 0.0, 0.35),
        axis=mi.Vector3f(0.0, 0.0, 1.0),
        right=mi.Vector3f(1.0, 0.0, 0.0),
        focal_length_mm=60.0,
        aperture_diameter_mm=40.0,
    )
    target = RectangularTransmissionMask(
        center=mi.Point3f(0.0, 0.0, 0.45),
        normal=mi.Vector3f(0.0, 0.0, 1.0),
        right=mi.Vector3f(1.0, 0.0, 0.0),
        width=0.10,
        height=0.10,
        openings=((0.0, 0.0, 0.08, 0.08),),
        edge_softness=1e-3,
    )
    lens_l5 = ThinLens(
        center=mi.Point3f(0.0, 0.0, 0.55),
        axis=mi.Vector3f(0.0, 0.0, 1.0),
        right=mi.Vector3f(1.0, 0.0, 0.0),
        focal_length_mm=100.0,
        aperture_diameter_mm=40.0,
    )
    lens_l6 = ThinLens(
        center=mi.Point3f(0.0, 0.0, 0.65),
        axis=mi.Vector3f(0.0, 0.0, 1.0),
        right=mi.Vector3f(1.0, 0.0, 0.0),
        focal_length_mm=15.0,
        aperture_diameter_mm=40.0,
    )
    bucket_detector = PlanarDetector(
        center=mi.Point3f(0.0, 0.0, 0.75),
        normal=mi.Vector3f(0.0, 0.0, 1.0),
        right=mi.Vector3f(1.0, 0.0, 0.0),
        width=0.10,
        height=0.10,
        efficiency=1.0,
    )

    signal_times = []
    signal_weights = []
    bucket_times = []
    bucket_weights = []
    rng = np.random.default_rng(2026)
    lens_chain_idler = () if args.no_lenses else (lens_l3, lens_l4)
    lens_chain_signal = () if args.no_lenses else (lens_l1, lens_l2)

    for pair_index in range(args.pairs):
        radius_sample = float(rng.random())
        depth_sample = float(rng.random())
        pair = source.sample_pair(
            # The signal then enters the D-mirror's configured reflecting half.
            sample=mi.Point2f(radius_sample, 0.5),
            crystal_depth_sample=depth_sample,
            emission_time_s=pair_index * 1e-8,
        )
        signal_path = _replace_weight(pair.signal, pump_transmission)
        idler_path = _replace_weight(pair.idler, pump_transmission)

        signal_path = long_pass.apply(signal_path).path
        idler_path = long_pass.apply(idler_path).path
        if not args.no_lenses:
            signal_path = lens_l0.interact(signal_path).path
            idler_path = lens_l0.interact(idler_path).path

        signal_split = d_mirror.interact(signal_path)
        idler_split = d_mirror.interact(idler_path)
        signal_path = mirror_m.interact(
            signal_split.reflected_path
        ).path
        for lens in lens_chain_signal:
            signal_path = lens.interact(signal_path).path
        signal_path = signal_band_pass.apply(signal_path).path
        signal_event = signal_detector.detect(signal_path)

        idler_path = idler_split.transmitted_path
        for lens in lens_chain_idler:
            idler_path = lens.interact(idler_path).path
        idler_path = target.interact(idler_path).path
        if not args.no_lenses:
            idler_path = lens_l5.interact(idler_path).path
        idler_path = idler_band_pass.apply(idler_path).path
        if not args.no_lenses:
            idler_path = lens_l6.interact(idler_path).path
        bucket_event = bucket_detector.detect(idler_path)

        dr.eval(signal_event, bucket_event)
        signal_times.append(
            np.asarray(signal_event.arrival_time_s).item()
        )
        signal_weights.append(np.asarray(signal_event.weight).item())
        bucket_times.append(
            np.asarray(bucket_event.arrival_time_s).item()
        )
        bucket_weights.append(np.asarray(bucket_event.weight).item())

    def event_from_samples(times, weights):
        from qghost_optical import DetectorEvent

        return DetectorEvent(
            position=mi.Point3f(0.0),
            weight=mi.Float(np.asarray(weights)),
            opl=mi.Float(0.0),
            arrival_time_s=mi.Float(np.asarray(times)),
            distance=mi.Float(0.0),
            aperture_weight=mi.Float(1.0),
            timing_jitter_sigma_s=0.0,
        )

    signal_events = event_from_samples(signal_times, signal_weights)
    bucket_events = event_from_samples(bucket_times, bucket_weights)
    bin_width_s = 10e-12
    start_time_s = -5e-9
    bin_count = 1001
    histogram = coincidence_histogram(
        signal_events,
        bucket_events,
        bin_count=bin_count,
        start_time_s=start_time_s,
        bin_width_s=bin_width_s,
    )
    dr.eval(histogram)

    return (
        np.asarray(histogram),
        np.asarray(signal_weights),
        np.asarray(bucket_weights),
        start_time_s
        + np.arange(bin_count, dtype=np.float64) * bin_width_s,
    )


def main() -> None:
    args = parse_args()
    histogram, signal_weights, bucket_weights, delay_axis = _simulate(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.output,
        histogram=histogram,
        delay_s=delay_axis,
        signal_weights=signal_weights,
        bucket_weights=bucket_weights,
    )
    print(f"Saved demonstration histogram to {args.output}")
    print(f"Pairs simulated: {args.pairs}")
    print(f"Lenses: {'disabled' if args.no_lenses else 'enabled'}")
    print(f"Signal detections with non-zero weight: {(signal_weights > 0).sum()}")
    print(f"Bucket detections with non-zero weight: {(bucket_weights > 0).sum()}")
    print(
        "Note: component positions, apertures, cone angle, and filter bandwidth "
        "are illustrative placeholders, not calibrated experimental values."
    )


if __name__ == "__main__":
    main()
