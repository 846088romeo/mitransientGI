#!/usr/bin/env python3
"""Render a Mitsuba XML scene with the statistical ghost integrator."""

from __future__ import annotations

import argparse
import sys
import numpy as np
from scipy.ndimage import gaussian_filter, label
from pathlib import Path

C = 299792458.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render an XML scene with qghost"
    )
    parser.add_argument(
        "scene",
        type=Path,
        help="Mitsuba XML scene, for example scenes/mighost_T_small_qghost.xml",
    )
    parser.add_argument(
        "--spp",
        "--pairs",
        dest="spp",
        type=int,
        default=256,
        help="total emitted photon pairs (default: 256)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output/ghost_output"),
        help="directory for NumPy outputs (default: output/ghost_output)",
    )
    parser.add_argument(
        "--variant",
        default="llvm_ad_rgb",
        help="Mitsuba variant (default: llvm_ad_rgb)",
    )
    parser.add_argument(
        "--grid-size",
        type=int,
        default=4,
        help="histogram grid size (default: 4x4)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="print stage counts and save signal/scene/bucket debug maps",
    )
    parser.add_argument(
        "--no-auto-window",
        action="store_true",
        help="keep the OPL windows written in the XML",
    )
    parser.add_argument(
        "--ray-noise-sigma",
        type=float,
        default=0.002,
        help="standard deviation of Gaussian noise added to ray directions (default: 0.002)",
    )
    return parser.parse_args()

def crop_ROI(data: np.ndarray, margin_px: int = 4, quantile: float = 80.0):
    """Detect the region of interest (ROI) in a 3D histogram and crop it with a margin.
    
    Args:
        data: 3D NumPy array representing the histogram (height x width x temporal bins).
        margin_px: Number of pixels to add as a margin around the detected ROI (default: 4).
        quantile: Quantile value to determine the threshold for active pixels (default: 80.0).
    
    Returns:
        tuple: (y_min, y_max, x_min, x_max)
    """
    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    height, width = data.shape[:2]

    # Compute the signal map by taking the maximum along the temporal axis and subtracting the median
    signal_map = np.max(data, axis=2) - np.median(data, axis=2)

    # Apply Gaussian smoothing to the signal map
    smoothed = gaussian_filter(signal_map, sigma=1.2)

    positive_vals = smoothed[smoothed > 0]
    if positive_vals.size == 0:
        return 0, height - 1, 0, width - 1
    
    threshold = np.percentile(positive_vals, quantile)
    binary_mask = smoothed > threshold

    labeled, num_features = label(binary_mask)
    if num_features == 0:
        return 0, height - 1, 0, width - 1

    sizes = [np.sum(labeled == i) for i in range(1, num_features + 1)]
    largest_label = np.argmax(sizes) + 1

    ys, xs = np.where(labeled == largest_label)
    if ys.size == 0 or xs.size == 0:
        return 0, height - 1, 0, width - 1

    y_min = max(0, int(np.min(ys)) - margin_px)
    y_max = min(height - 1, int(np.max(ys)) + margin_px)
    x_min = max(0, int(np.min(xs)) - margin_px)
    x_max = min(width - 1, int(np.max(xs)) + margin_px)

    return y_min, y_max, x_min, x_max

def save_visualizations(output, histogram, film, spad_z, grid_size):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; skipping PNG visualizations")
        return

    import numpy as np

    data = histogram[..., 0]
    intensity = data.sum(axis=2)
    temporal_bins = data.shape[2]
    start_opl = float(np.asarray(film.start_opl).item())
    bin_width_opl = float(np.asarray(film.bin_width_opl).item())
    delta_opl = start_opl + (np.arange(temporal_bins) + 0.5) * bin_width_opl

    peak_indices = np.argmax(data, axis=2)
    spad_offset = abs(float(np.asarray(spad_z).item()))
    depth = 0.5 * (delta_opl[peak_indices] + spad_offset)
    depth[data.max(axis=2) <= 0] = np.nan

    def save_image(path, image, title, colorbar_label):
        fig, ax = plt.subplots(figsize=(6, 5))
        image_plot = ax.imshow(image, origin="lower")
        ax.set_title(title)
        fig.colorbar(image_plot, ax=ax, label=colorbar_label)
        fig.tight_layout()
        fig.savefig(output / path, dpi=150)
        plt.close(fig)

    save_image(
        "integrated_intensity.png",
        intensity,
        "Integrated ghost image",
        "Correlation counts",
    )
    save_image("depth_map.png", depth, "Peak-time depth map", "Distance [m]")

    centers_ns = delta_opl / 299792458.0 * 1e9
    center_curve = data[data.shape[0] // 2, data.shape[1] // 2]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(centers_ns, center_curve)
    ax.set_xlabel("Delta t [ns]")
    ax.set_ylabel("Correlation")
    ax.set_title("Temporal histogram at center pixel")
    fig.tight_layout()
    fig.savefig(output / "center_histogram.png", dpi=150)
    plt.close(fig)

    n = max(1, int(grid_size))
    y_min, y_max, x_min, x_max = crop_ROI(data)

    print(f"Histogram grid region: x=[{x_min}, {x_max}], y=[{y_min}, {y_max}]")
    y_samples = np.linspace(y_min, y_max, n).astype(int)
    x_samples = np.linspace(x_min, x_max, n).astype(int)

    fig, axes = plt.subplots(n, n, figsize=(3.0 * n, 2.2 * n),
                             sharex=True, sharey=True, squeeze=False)
    for iy, y in enumerate(y_samples):
        for ix, x in enumerate(x_samples):
            ax = axes[iy, ix]
            ax.plot(centers_ns, data[y, x])
            ax.set_title(f"x={x}, y={y}", fontsize=8)
            ax.grid(alpha=0.2)
            if iy == n - 1:
                ax.set_xlabel("Delta t [ns]")
            if ix == 0:
                ax.set_ylabel("Counts")
    fig.suptitle(f"Temporal histograms ({n}x{n})")
    fig.tight_layout()
    fig.savefig(output / "histograms_grid.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

def main() -> int:
    args = parse_args()
    if args.spp <= 0:
        raise ValueError("--spp must be greater than zero")
    if not args.scene.is_file():
        raise FileNotFoundError(f"Scene not found: {args.scene}")

    repo_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo_root))

    import drjit as dr
    import mitsuba as mi

    mi.set_variant(args.variant)
    import mitransient  # noqa: F401  # registers custom plugins
    import numpy as np

    scene = mi.load_file(str(args.scene))
    integrator = scene.integrator()

    if args.no_auto_window:
        integrator.auto_temporal_window = mi.Bool(False)
    if args.debug:
        params = mi.traverse(scene.integrator())
        params["debug"] = mi.Bool(True)
    params.update()
    steady, transient = integrator.render(scene, spp=args.spp)

    dr.eval(steady, transient)
    print("Rendering complete, saving outputs...")

    args.output.mkdir(parents=True, exist_ok=True)

    transient_array = np.asarray(transient)
    steady_array = np.asarray(steady)
    np.save(args.output / "histogram.npy", transient_array)
    np.save(args.output / "steady.npy", steady_array)
    save_visualizations(
        args.output,
        transient_array,
        scene.sensors()[0].film(),
        scene.integrator().spad_z,
        args.grid_size,
    )

    if args.debug:
        film = scene.sensors()[0].film()
        debug_stats = getattr(film, "debug_stats", {})
        print(f"Debug stats: {debug_stats}")
        np.save(args.output / "debug_signal_hits.npy",
            np.asarray(film.debug_signal_storage))
        np.save(args.output / "debug_scene_hits.npy",
            np.asarray(film.debug_scene_storage))
        np.save(args.output / "debug_bucket_hits.npy",
            np.asarray(film.debug_bucket_storage))

    print(f"Scene: {args.scene}")
    print(f"Variant: {mi.variant()}")
    print(f"Steady shape: {steady_array.shape}")
    print(f"Transient shape: {transient_array.shape}")
    film = scene.sensors()[0].film()
    temporal_start = float(np.asarray(film.start_opl).item())
    temporal_width = float(np.asarray(film.bin_width_opl).item())
    temporal_bins = int(np.asarray(film.temporal_bins).item())
    print(
        "Temporal window: "
        f"[{temporal_start:.6f}, "
        f"{temporal_start + temporal_bins * temporal_width:.6f}] m OPL "
        f"({temporal_bins} bins, width={temporal_width:.6f} m)"
    )
    print(f"Finite: {bool(np.all(np.isfinite(transient_array)))}")
    print(f"Positive samples: {bool(np.any(transient_array > 0))}")
    print(f"Total correlation: {float(transient_array.sum())}")
    print(f"Saved: {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())