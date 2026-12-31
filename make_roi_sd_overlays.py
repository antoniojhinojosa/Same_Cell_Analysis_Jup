#!/usr/bin/env python3
"""Create SD images with transparent, rainbow-coloured ROI masks.

Defaults are set for RevOptoSST3 session 20261005. The TIFF stack is read
one frame at a time, so even large recordings do not need to fit in RAM.
Output TIFFs are saved one level above each FOV folder; filenames retain
the source ori number (for example, SDori_00001_Ch1_nr.tif).
"""

from __future__ import annotations

import argparse
import colorsys
import re
import sys
from pathlib import Path
from typing import Any, Iterable

try:
    import numpy as np
    from scipy.io import loadmat
    import tifffile
except ImportError as exc:
    raise SystemExit(
        f"Missing Python package: {exc.name}\n"
        "Install the requirements first with:\n"
        "  py -m pip install numpy scipy tifffile"
    ) from exc


DEFAULT_ROOT = Path(r"C:\Data\RevOptoVIP5\20261209")
DEFAULT_MAT = "Suite2P_out.mat"


def numeric_folder_key(path: Path) -> tuple[int, int | str]:
    return (0, int(path.name)) if path.name.isdigit() else (1, path.name.lower())


def choose_tiff(folder: Path) -> Path:
    """Choose ori_0000X_Ch1_nr.tif, allowing any amount of zero padding."""
    fov = int(folder.name) if folder.name.isdigit() else None
    matches = sorted(folder.glob("ori_*_Ch1_nr.tif"))
    if fov is not None:
        exact = []
        for path in matches:
            match = re.fullmatch(r"ori_(\d+)_Ch1_nr\.tif", path.name, re.I)
            if match and int(match.group(1)) == fov:
                exact.append(path)
        matches = exact
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected one ori_*_Ch1_nr.tif in {folder}, found {len(matches)}"
        )
    return matches[0]


def iter_named_values(value: Any, prefix: str = "") -> Iterable[tuple[str, Any]]:
    """Walk dicts/structs loaded by scipy and yield nested named values."""
    if isinstance(value, dict):
        for key, child in value.items():
            if key.startswith("__"):
                continue
            name = f"{prefix}.{key}" if prefix else key
            yield name, child
            yield from iter_named_values(child, name)
    elif isinstance(value, np.ndarray) and value.dtype.names:
        for field in value.dtype.names:
            child = value[field]
            name = f"{prefix}.{field}" if prefix else field
            yield name, child
            yield from iter_named_values(child, name)


def suite2p_stat_to_labels(
    data: dict[str, Any], image_shape: tuple[int, int]
) -> tuple[np.ndarray, str] | None:
    """Reconstruct accepted Suite2p ROIs from dat.stat xpix/ypix entries."""
    # Older Suite2p MATLAB GUI files place these under ``dat``; standard
    # Suite2p exports commonly store ``stat`` and ``iscell`` at the top level.
    dat = data.get("dat") if isinstance(data.get("dat"), dict) else data
    if "stat" not in dat:
        return None

    raw_stat = dat["stat"]
    if isinstance(raw_stat, dict):
        stats = [raw_stat]
    elif isinstance(raw_stat, np.ndarray):
        stats = list(raw_stat.ravel())
    elif isinstance(raw_stat, (list, tuple)):
        stats = list(raw_stat)
    else:
        return None

    # First iscell column is Suite2p's accepted/rejected flag. If absent, use all.
    accepted = np.ones(len(stats), dtype=bool)
    if "iscell" in dat:
        iscell = np.asarray(dat["iscell"])
        if iscell.ndim == 2:
            iscell = iscell[:, 0]
        iscell = np.ravel(iscell)
        if len(iscell) == len(stats):
            accepted = iscell.astype(bool)

    height, width = image_shape
    labels = np.zeros(image_shape, dtype=np.uint32)
    output_roi = 0
    for keep, stat in zip(accepted, stats):
        if not keep:
            continue
        # scipy simplify_cells normally produces dicts. Also tolerate MATLAB
        # structured scalars for files loaded without full simplification.
        if isinstance(stat, dict):
            xpix, ypix = stat.get("xpix"), stat.get("ypix")
        elif isinstance(stat, np.void) and stat.dtype.names:
            xpix = stat["xpix"] if "xpix" in stat.dtype.names else None
            ypix = stat["ypix"] if "ypix" in stat.dtype.names else None
        else:
            continue
        if xpix is None or ypix is None:
            continue
        x = np.asarray(xpix).astype(np.int64).ravel()
        y = np.asarray(ypix).astype(np.int64).ravel()
        if len(x) != len(y) or not len(x):
            continue

        # Suite2p Python files use zero-based pixels. Some MATLAB exports use
        # one-based pixels; a coordinate equal to an image dimension proves it.
        one_based = (x.max(initial=-1) == width) or (y.max(initial=-1) == height)
        if one_based:
            x, y = x - 1, y - 1
        valid = (x >= 0) & (x < width) & (y >= 0) & (y < height)
        if not np.any(valid):
            continue
        output_roi += 1
        labels[y[valid], x[valid]] = output_roi

    if output_roi == 0:
        raise ValueError(
            "Found dat.stat, but no accepted ROIs with usable xpix/ypix coordinates"
        )
    location = "dat.stat (accepted by dat.iscell)" if dat is not data else "stat (accepted by iscell)"
    return labels, location


def orient_2d(array: np.ndarray, image_shape: tuple[int, int]) -> np.ndarray:
    array = np.squeeze(array)
    if array.shape == image_shape:
        return array
    if array.ndim == 2 and array.T.shape == image_shape:
        return array.T
    raise ValueError(f"mask plane has shape {array.shape}, expected {image_shape}")


def masks_to_labels(value: Any, image_shape: tuple[int, int]) -> np.ndarray:
    """Convert a label image, binary stack, or MATLAB cell array to labels."""
    array = np.asarray(value)

    if array.dtype == object:
        labels = np.zeros(image_shape, dtype=np.uint32)
        objects = list(array.ravel())
        if not objects:
            raise ValueError("empty cell array")
        for roi_number, item in enumerate(objects, start=1):
            plane = orient_2d(np.asarray(item), image_shape)
            labels[np.asarray(plane) != 0] = roi_number
        return labels

    array = np.squeeze(array)
    if array.ndim == 2:
        plane = orient_2d(array, image_shape)
        # Igor/Matlab ROIWave convention used here: background is +1 and every
        # identified ROI has its own negative integer (-1, -2, ...). Convert
        # those values to ordinary positive labels while leaving background 0.
        finite_plane = np.asarray(plane)[np.isfinite(plane)]
        if finite_plane.size and np.any(finite_plane < 0):
            labels = np.zeros(image_shape, dtype=np.uint32)
            negative_values = np.unique(finite_plane[finite_plane < 0])
            # -1 is ROI 1, -2 is ROI 2, etc., irrespective of missing numbers.
            negative_values = negative_values[np.argsort(np.abs(negative_values))]
            for roi_number, value in enumerate(negative_values, start=1):
                labels[plane == value] = roi_number
            return labels
        if plane.dtype == bool or np.nanmax(plane) <= 1:
            return (plane != 0).astype(np.uint32)
        labels = np.nan_to_num(plane, nan=0).astype(np.uint32)
        return labels

    if array.ndim == 3:
        spatial_axes = None
        for axes in ((0, 1), (1, 2), (0, 2)):
            shape = (array.shape[axes[0]], array.shape[axes[1]])
            if shape == image_shape or shape[::-1] == image_shape:
                spatial_axes = axes
                break
        if spatial_axes is None:
            raise ValueError(f"no spatial axes in mask stack {array.shape}")
        roi_axis = next(axis for axis in range(3) if axis not in spatial_axes)
        stack = np.moveaxis(array, roi_axis, 0)
        labels = np.zeros(image_shape, dtype=np.uint32)
        for roi_number, plane in enumerate(stack, start=1):
            plane = orient_2d(plane, image_shape)
            labels[np.asarray(plane) != 0] = roi_number
        return labels

    raise ValueError(f"unsupported mask dimensions: {array.shape}")


def load_roi_labels(mat_path: Path, image_shape: tuple[int, int], variable: str | None) -> tuple[np.ndarray, str]:
    data = loadmat(mat_path, simplify_cells=True)
    named = list(iter_named_values(data))

    # Prefer an explicit ROIWave/ROIMask image when present. This is the same
    # image Igor Pro loads and is more authoritative than reconstructed stat.
    if not variable:
        for name, value in named:
            leaf = name.lower().replace("_", "").rsplit(".", 1)[-1]
            if leaf in {"roiwave", "roimask", "roimasks"}:
                try:
                    labels = masks_to_labels(value, image_shape)
                    if np.any(labels):
                        return labels, name
                except (TypeError, ValueError):
                    pass

    # Suite2p files may store each ROI as pixel coordinates in stat rather than
    # as a variable named ROIMask (either top-level or nested under dat).
    if not variable:
        suite2p_labels = suite2p_stat_to_labels(data, image_shape)
        if suite2p_labels is not None:
            return suite2p_labels

    if variable:
        candidates = [(name, value) for name, value in named if name == variable]
        if not candidates:
            raise KeyError(f"MATLAB variable '{variable}' was not found")
    else:
        # Prefer explicit ROI-mask names, then other names containing both words.
        def rank(item: tuple[str, Any]) -> tuple[int, int]:
            name = item[0].lower().replace("_", "")
            leaf = name.rsplit(".", 1)[-1]
            exact = leaf in {"roimask", "roimasks"}
            related = "roi" in leaf and "mask" in leaf
            return (0 if exact else 1 if related else 2, len(name))
        candidates = sorted(named, key=rank)

    failures = []
    for name, value in candidates:
        leaf = name.lower().replace("_", "").rsplit(".", 1)[-1]
        if not variable and "roi" not in leaf and "mask" not in leaf:
            continue
        try:
            labels = masks_to_labels(value, image_shape)
            if np.any(labels):
                return labels, name
        except (TypeError, ValueError) as exc:
            failures.append(f"{name}: {getattr(value, 'shape', type(value).__name__)} ({exc})")

    available = "\n".join(
        f"  {name}: {getattr(value, 'shape', type(value).__name__)}"
        for name, value in named
        if "mask" in name.lower() or "roi" in name.lower()
    )
    raise ValueError(
        f"Could not identify an ROI mask in {mat_path}.\n"
        f"Mask/ROI-like variables:\n{available or '  (none)'}\n"
        f"Rejected candidates:\n" + "\n".join(f"  {x}" for x in failures)
    )


def streaming_standard_deviation(tiff_path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    """Population SD (ddof=0), matching numpy.std over all TIFF frames."""
    with tifffile.TiffFile(tiff_path) as tif:
        if not tif.pages:
            raise ValueError("TIFF contains no pages")
        first = np.asarray(tif.pages[0].asarray(), dtype=np.float64)
        if first.ndim != 2:
            raise ValueError(f"Expected grayscale pages, got shape {first.shape}")
        mean = first.copy()
        m2 = np.zeros(first.shape, dtype=np.float64)
        count = 1
        for page in tif.pages[1:]:
            frame = np.asarray(page.asarray(), dtype=np.float64)
            if frame.shape != first.shape:
                raise ValueError(f"Page {count + 1} shape changed to {frame.shape}")
            count += 1
            delta = frame - mean
            mean += delta / count
            m2 += delta * (frame - mean)
        metadata = {"frames": count, "shape": first.shape, "source_dtype": str(tif.pages[0].dtype)}
    return np.sqrt(m2 / count), metadata


def scale_sd(sd: np.ndarray, low_pct: float, high_pct: float) -> tuple[np.ndarray, float, float]:
    finite = sd[np.isfinite(sd)]
    low, high = np.percentile(finite, [low_pct, high_pct])
    if high <= low:
        high = low + 1.0
    gray = np.clip((sd - low) / (high - low), 0, 1)
    return gray, float(low), float(high)


def rainbow_color(roi_number: int, number_of_rois: int) -> np.ndarray:
    # Progress through the rainbow in ROI-number order; avoid wrapping red-to-red.
    hue = 0.78 * ((roi_number - 1) / max(number_of_rois - 1, 1))
    return np.asarray(colorsys.hsv_to_rgb(hue, 0.95, 1.0), dtype=np.float32)


def overlay_labels(gray: np.ndarray, labels: np.ndarray, alpha: float) -> np.ndarray:
    rgb = np.repeat(gray[..., None], 3, axis=2).astype(np.float32)
    roi_numbers = np.unique(labels)
    roi_numbers = roi_numbers[roi_numbers != 0]
    for index, roi_number in enumerate(roi_numbers, start=1):
        pixels = labels == roi_number
        color = rainbow_color(index, len(roi_numbers))
        rgb[pixels] = (1.0 - alpha) * rgb[pixels] + alpha * color
    return np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8)


def process_folder(folder: Path, args: argparse.Namespace) -> Path:
    source = choose_tiff(folder)
    mat_path = folder / args.mat_name
    if not mat_path.is_file():
        raise FileNotFoundError(mat_path)
    output = folder.parent / f"SD{source.name}"
    if output.exists() and not args.overwrite:
        print(f"SKIP {folder.name}: {output.name} already exists (use --overwrite)")
        return output

    print(f"FOV {folder.name}: calculating SD from {source.name} ...", flush=True)
    sd, metadata = streaming_standard_deviation(source)
    labels, variable_name = load_roi_labels(mat_path, sd.shape, args.mask_variable)
    gray, low, high = scale_sd(sd, args.low_percentile, args.high_percentile)
    overlay = overlay_labels(gray, labels, args.alpha)
    roi_count = int(np.count_nonzero(np.unique(labels)))
    description = (
        f"SD+ROI overlay; source={source.name}; frames={metadata['frames']}; "
        f"mask={variable_name}; rois={roi_count}; alpha={args.alpha}; "
        f"display_percentiles={args.low_percentile},{args.high_percentile}; "
        f"display_limits={low:.8g},{high:.8g}"
    )
    tifffile.imwrite(output, overlay, photometric="rgb", compression="deflate", description=description)
    print(f"  saved {output} ({roi_count} ROIs; mask variable: {variable_name})")
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help=f"Session folder (default: {DEFAULT_ROOT})")
    parser.add_argument("--mat-name", default=DEFAULT_MAT, help="MAT filename inside each FOV folder")
    parser.add_argument("--mask-variable", help="Exact MATLAB variable/path, only needed if automatic detection fails")
    parser.add_argument("--alpha", type=float, default=0.45, help="ROI colour opacity, 0 to 1 (default: 0.45)")
    parser.add_argument("--low-percentile", type=float, default=1.0, help="Black point for SD display (default: 1)")
    parser.add_argument("--high-percentile", type=float, default=99.5, help="White point for SD display (default: 99.5)")
    parser.add_argument("--fov", action="append", help="Process only this FOV folder; repeat for several")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing SD overlay TIFFs")
    args = parser.parse_args()
    if not 0 <= args.alpha <= 1:
        parser.error("--alpha must be between 0 and 1")
    if not 0 <= args.low_percentile < args.high_percentile <= 100:
        parser.error("percentiles must satisfy 0 <= low < high <= 100")
    return args


def main() -> int:
    args = parse_args()
    if not args.root.is_dir():
        raise SystemExit(f"Session folder does not exist: {args.root}")
    requested = set(args.fov or [])
    folders = sorted(
        (path for path in args.root.iterdir() if path.is_dir() and (not requested or path.name in requested)),
        key=numeric_folder_key,
    )
    if not folders:
        raise SystemExit("No matching FOV folders found")

    failures = []
    for folder in folders:
        try:
            process_folder(folder, args)
        except Exception as exc:  # Continue so one bad FOV does not prevent the others.
            failures.append((folder.name, exc))
            print(f"ERROR FOV {folder.name}: {exc}", file=sys.stderr)
    if failures:
        print(f"\nCompleted with {len(failures)} failed FOV(s).", file=sys.stderr)
        return 1
    print(f"\nDone: processed {len(folders)} FOV folder(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
