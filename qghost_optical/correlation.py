"""Differentiable temporal cross-correlation for paired detections."""

from __future__ import annotations

import math

import drjit as dr
import mitsuba as mi

from .detectors import DetectorEvent


def coincidence_histogram(
    signal_event: DetectorEvent,
    bucket_event: DetectorEvent,
    bin_count: int,
    start_time_s: float,
    bin_width_s: float,
) -> mi.Float:
    """Build a weighted histogram of paired ``bucket - signal`` delays.

    Event arrays must correspond lane-by-lane to photons from the same
    generated pairs. ``start_time_s`` is the center of the first bin. With no
    timing jitter, each pair is linearly splatted to adjacent bins; with
    jitter, a Gaussian timing response is integrated over every bin.

    This models true-pair coincidences. Independent dark-count streams and
    accidental coincidences are separate effects not included here.
    """
    if bin_count <= 0:
        raise ValueError("bin_count must be positive")
    if bin_width_s <= 0.0:
        raise ValueError("bin_width_s must be positive")
    if dr.width(signal_event.arrival_time_s) != dr.width(
        bucket_event.arrival_time_s
    ):
        raise ValueError("signal and bucket events must be pair-aligned")

    delta_time = (
        bucket_event.arrival_time_s - signal_event.arrival_time_s
    )
    pair_weight = signal_event.weight * bucket_event.weight
    jitter_sigma = math.hypot(
        signal_event.timing_jitter_sigma_s,
        bucket_event.timing_jitter_sigma_s,
    )
    histogram = dr.zeros(mi.Float, bin_count)

    if jitter_sigma == 0.0:
        coordinate = (delta_time - start_time_s) / bin_width_s
        lower = mi.Int32(dr.floor(coordinate))
        fraction = coordinate - lower
        lower_valid = (lower >= 0) & (lower < bin_count)
        upper = lower + 1
        upper_valid = (upper >= 0) & (upper < bin_count)
        lower_index = mi.UInt32(dr.clip(lower, 0, bin_count - 1))
        upper_index = mi.UInt32(dr.clip(upper, 0, bin_count - 1))

        dr.scatter_reduce(
            dr.ReduceOp.Add,
            histogram,
            pair_weight * (1.0 - fraction),
            lower_index,
            lower_valid,
        )
        dr.scatter_reduce(
            dr.ReduceOp.Add,
            histogram,
            pair_weight * fraction,
            upper_index,
            upper_valid,
        )
    else:
        scale = math.sqrt(2.0) * jitter_sigma
        for bin_index in range(bin_count):
            center = start_time_s + bin_index * bin_width_s
            lower_edge = center - 0.5 * bin_width_s
            upper_edge = center + 0.5 * bin_width_s
            probability = 0.5 * (
                dr.erf((upper_edge - delta_time) / scale)
                - dr.erf((lower_edge - delta_time) / scale)
            )
            bin_weight = dr.sum(pair_weight * probability)
            dr.scatter_reduce(
                dr.ReduceOp.Add,
                histogram,
                bin_weight,
                mi.UInt32(bin_index),
            )

    dr.eval(histogram)
    return histogram
