#!/usr/bin/env python3
"""plot_npy_difference_3d.py

3D visualization of the difference between two .npy files.

Supports:
- 2D arrays (H, W)
- 3D arrays (H, W, C) e.g. RGB/3-channel spectra

It can plot:
- signed difference (file1 - file2)
- absolute difference
- per-channel or aggregated (mean over channels)

It can also export the 3D surface data (X,Y,Z) to disk:
- .npz: stores X, Y, Z (recommended)
- .ply: exports a point cloud (x,y,z) in ASCII PLY

Examples:
  python plot_npy_difference_3d.py a.npy b.npy --mode abs --aggregate mean --output diff3d.png
  python plot_npy_difference_3d.py a.npy b.npy --channel 0 --mode signed --zlim -0.2 0.2
  python plot_npy_difference_3d.py a.npy b.npy --export3d diff_surface.npz

Thresholds:
  --threshold        hides points with value < threshold
  --threshold-high   hides points with value > threshold-high
  (you can use both to display only a band of values)
"""

from __future__ import annotations

import argparse
import os
from typing import Optional, Tuple

import numpy as np

import matplotlib

# If we're in a headless environment, force a non-interactive backend early.
# (On a normal desktop this won't trigger and you'll get an interactive window.)
_HEADLESS = os.environ.get("DISPLAY", "") == ""
if _HEADLESS:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import cm


def _load_npy(path: str) -> np.ndarray:
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")
    arr = np.load(path)
    if not isinstance(arr, np.ndarray):
        raise ValueError(f"{path} did not contain a numpy array")
    return arr


def _prepare_diff(
    a: np.ndarray,
    b: np.ndarray,
    *,
    channel: Optional[int],
    aggregate: str,
    mode: str,
) -> np.ndarray:
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")

    # force ndarray type (helps PyCharm type inference)
    diff: np.ndarray = np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32)

    if diff.ndim not in (2, 3):
        raise ValueError(f"Unsupported array dimensions: {diff.ndim}. Expected 2D or 3D.")

    # Select/aggregate channels if needed
    if diff.ndim == 3:
        h, w, c = diff.shape
        _ = (h, w)  # unused, kept for clarity
        if channel is not None:
            if channel < 0 or channel >= c:
                raise ValueError(f"--channel {channel} out of range for array with {c} channels")
            diff2d = diff[:, :, channel]
        else:
            if aggregate == "mean":
                diff2d = diff.mean(axis=2)
            elif aggregate == "absmean":
                diff2d = np.abs(diff).mean(axis=2)
            elif aggregate == "max":
                diff2d = diff.max(axis=2)
            elif aggregate == "absmax":
                diff2d = np.abs(diff).max(axis=2)
            else:
                raise ValueError(f"Unknown aggregate: {aggregate}")
    else:
        # diff.ndim == 2
        diff2d = diff

    if mode == "signed":
        out = diff2d
    elif mode == "abs":
        out = np.abs(diff2d)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    # Ensure float for plotting
    return out.astype(np.float32, copy=False)


def _downsample_grid(z: np.ndarray, max_points: int) -> np.ndarray:
    """Downsample Z to keep plotting fast.

    We aim at having at most ~max_points on each axis.
    """
    h, w = z.shape
    if max_points <= 0:
        return z

    step_h = max(1, int(np.ceil(h / max_points)))
    step_w = max(1, int(np.ceil(w / max_points)))
    return z[::step_h, ::step_w]


def _compute_zlim(z: np.ndarray, zlim: Optional[Tuple[float, float]], robust_pct: Optional[float]) -> Tuple[float, float]:
    if zlim is not None:
        return zlim

    if robust_pct is None:
        finite = z[np.isfinite(z)]
        if finite.size == 0:
            return (0.0, 1.0)
        return (float(finite.min()), float(finite.max()))

    if not (0.0 < robust_pct < 50.0):
        raise ValueError("--robust-pct must be in (0, 50)")

    finite = z[np.isfinite(z)]
    if finite.size == 0:
        return (0.0, 1.0)

    lo = np.percentile(finite, robust_pct)
    hi = np.percentile(finite, 100.0 - robust_pct)
    if lo == hi:
        # fallback
        lo = float(finite.min())
        hi = float(finite.max())
    return (float(lo), float(hi))


def _export_surface_npz(path: str, X: np.ndarray, Y: np.ndarray, Z: np.ndarray) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    np.savez_compressed(path, X=X, Y=Y, Z=Z)


def _export_surface_ply(path: str, X: np.ndarray, Y: np.ndarray, Z: np.ndarray) -> None:
    """Export as ASCII PLY point cloud (x,y,z)."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    # Flatten
    xs = X.reshape(-1)
    ys = Y.reshape(-1)
    zs = Z.reshape(-1)

    # Keep only finite points
    mask = np.isfinite(xs) & np.isfinite(ys) & np.isfinite(zs)
    xs, ys, zs = xs[mask], ys[mask], zs[mask]

    with open(path, "w", encoding="utf-8") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {xs.size}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("end_header\n")
        for x, y, z in zip(xs, ys, zs):
            f.write(f"{float(x)} {float(y)} {float(z)}\n")


def export_surface_3d(path: str, X: np.ndarray, Y: np.ndarray, Z: np.ndarray) -> None:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npz":
        _export_surface_npz(path, X, Y, Z)
        print(f"Exported 3D surface to: {path} (npz)")
    elif ext == ".ply":
        _export_surface_ply(path, X, Y, Z)
        print(f"Exported 3D surface to: {path} (ply)")
    else:
        raise ValueError("--export3d extension not supported. Use .npz or .ply")


def plot_3d_surface(
    z: np.ndarray,
    *,
    title: str,
    cmap: str,
    zlim: Optional[Tuple[float, float]],
    robust_pct: Optional[float],
    elev: float,
    azim: float,
    max_points: int,
    threshold: Optional[float],
    threshold_high: Optional[float],
    output: Optional[str],
    show: bool,
    export3d: Optional[str],
) -> None:
    z_ds = _downsample_grid(z, max_points=max_points)
    h, w = z_ds.shape

    # Meshgrid
    x = np.arange(w)
    y = np.arange(h)
    X, Y = np.meshgrid(x, y)

    vmin, vmax = _compute_zlim(z_ds, zlim=zlim, robust_pct=robust_pct)

    # Clip for stable colormap scaling
    Zp = np.clip(z_ds, vmin, vmax)

    # Mask out points outside thresholds (not represented)
    if threshold is not None or threshold_high is not None:
        Zp = Zp.astype(np.float32, copy=False)
        if threshold is not None:
            Zp[Zp < float(threshold)] = np.nan
        if threshold_high is not None:
            Zp[Zp > float(threshold_high)] = np.nan

    if export3d:
        export_surface_3d(export3d, X, Y, Zp)

    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection="3d")

    surf = ax.plot_surface(
        X,
        Y,
        Zp,
        cmap=getattr(cm, cmap) if hasattr(cm, cmap) else cmap,
        linewidth=0,
        antialiased=True,
        rstride=1,
        cstride=1,
        vmin=vmin,
        vmax=vmax,
    )

    ax.set_title(title)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Difference")
    ax.view_init(elev=elev, azim=azim)

    # Colorbar
    fig.colorbar(surf, shrink=0.6, aspect=20, pad=0.1, label="Value")

    # Tight-ish layout
    plt.tight_layout()

    if output:
        plt.savefig(output, dpi=200, bbox_inches="tight")
        print(f"Saved 3D plot to: {output}")

    # Show even if we saved, unless user disabled it
    if show:
        plt.show()

    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="3D surface plot of the difference between two .npy files",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("file1", type=str, help="First .npy")
    parser.add_argument("file2", type=str, help="Second .npy")

    parser.add_argument("--mode", choices=["signed", "abs"], default="abs", help="Plot signed or absolute difference")
    parser.add_argument(
        "--aggregate",
        choices=["mean", "absmean", "max", "absmax"],
        default="absmean",
        help="How to reduce channels when input is (H,W,C) and --channel is not set",
    )
    parser.add_argument("--channel", type=int, default=None, help="Channel index to plot (overrides --aggregate)")

    parser.add_argument("--cmap", type=str, default="viridis", help="Matplotlib colormap name")
    parser.add_argument("--title", type=str, default=None, help="Plot title")

    parser.add_argument(
        "--zlim",
        type=float,
        nargs=2,
        metavar=("ZMIN", "ZMAX"),
        default=None,
        help="Fixed z/color limits",
    )
    parser.add_argument(
        "--robust-pct",
        type=float,
        default=1.0,
        help="Use percentiles to set zlim robustly (e.g. 1 => [p1,p99]). Set 0 to disable.",
    )

    parser.add_argument("--elev", type=float, default=35.0, help="Camera elevation")
    parser.add_argument("--azim", type=float, default=-60.0, help="Camera azimuth")
    parser.add_argument(
        "--max-points",
        type=int,
        default=300,
        help="Max points per axis (downsamples for faster rendering). Use <=0 to disable.",
    )

    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=None,
        help="Path to save figure. If omitted, shows window (or auto-saves in headless).",
    )
    parser.add_argument("--no-show", action="store_true", help="Don’t show interactive window")
    parser.add_argument(
        "--show",
        action="store_true",
        help="Force showing the interactive window (ignored in headless/Agg backend)",
    )
    parser.add_argument(
        "--export3d",
        type=str,
        default=None,
        help="Export the plotted/downsampled 3D surface to a file (.npz or .ply)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Do not display points with value below this threshold (masked out)",
    )
    parser.add_argument(
        "--threshold-high",
        type=float,
        default=None,
        help="Do not display points with value above this threshold (masked out)",
    )

    args = parser.parse_args()

    if args.threshold is not None and args.threshold_high is not None:
        if args.threshold > args.threshold_high:
            raise ValueError("--threshold must be <= --threshold-high")

    a = _load_npy(args.file1)
    b = _load_npy(args.file2)

    robust_pct = None if args.robust_pct == 0 else args.robust_pct

    z = _prepare_diff(a, b, channel=args.channel, aggregate=args.aggregate, mode=args.mode)

    base_title = args.title
    if base_title is None:
        base_title = f"{args.mode} diff: {os.path.basename(args.file1)} - {os.path.basename(args.file2)}"
        if z.ndim == 2 and a.ndim == 3:
            if args.channel is not None:
                base_title += f" (channel {args.channel})"
            else:
                base_title += f" ({args.aggregate})"

    # Output policy:
    # - On desktop: default is interactive show if no --output
    # - On headless: if no --output, auto-save to a default PNG next to cwd
    output = args.output
    if output is None and _HEADLESS:
        output = "diff3d.png"
        print(f"Headless environment detected: auto-saving figure to {output}")

    # show policy:
    # - never show in headless (Agg) backends
    # - default (desktop): show unless --no-show
    # - if --show is provided, it overrides --no-show
    show = False if _HEADLESS else ((not args.no_show) or args.show)

    plot_3d_surface(
        z,
        title=base_title,
        cmap=args.cmap,
        zlim=tuple(args.zlim) if args.zlim is not None else None,
        robust_pct=robust_pct,
        elev=args.elev,
        azim=args.azim,
        max_points=args.max_points,
        threshold=args.threshold,
        threshold_high=args.threshold_high,
        output=output,
        show=show,
        export3d=args.export3d,
    )


if __name__ == "__main__":
    main()
