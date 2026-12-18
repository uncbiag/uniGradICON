"""Quick looks at volumes from the command line, drawn in the terminal (or notebook output) with
256-colour half blocks, so no display, TTY or image viewer is needed.

    unigradicon-show image.nii.gz [more images...]       middle slice of each image
    unigradicon-checkerboard fixed.nrrd warped.nrrd      checkerboard of two images on one grid

The slice is along numpy (itk array) axis 0 by default; -y and -z take axes 1 and 2. --png also
writes the picture to a file.
"""

import argparse
import shutil

import numpy as np


def _read(path):
    import itk
    image = itk.imread(path)
    # itk arrays are [z, y, x]; spacing is (x, y, z)
    return itk.GetArrayFromImage(image).astype(np.float64), tuple(image.GetSpacing())[::-1]


def _axis(args):
    return 2 if args.z else 1 if args.y else 0


def _slice(volume, spacing, axis, projection=None):
    """2D view of volume along axis and the physical (row, column) spacing of its pixels."""
    if projection == "max":
        s = volume.max(axis=axis)
    elif projection == "mean":
        s = volume.mean(axis=axis)
    else:
        s = np.take(volume, volume.shape[axis] // 2, axis=axis)
    return s, tuple(sp for i, sp in enumerate(spacing) if i != axis)


def _normalize(s, reference):
    """[0, 1], from reference's minimum to its 99.5th percentile (so a few bright voxels do not
    leave the rest black)."""
    lo, hi = reference.min(), np.percentile(reference, 99.5)
    if hi <= lo:
        hi = reference.max()
    return np.clip((s - lo) / (hi - lo if hi > lo else 1), 0, 1)


def _bin_mean(a, n, axis):
    """Resample a to n samples along axis by averaging the pixels that fall in each bin
    (nearest pixel when enlarging)."""
    length = a.shape[axis]
    edges = np.linspace(0, length, n + 1)
    starts = np.minimum(np.floor(edges[:-1]).astype(int), length - 1)
    stops = np.maximum(np.ceil(edges[1:]).astype(int), starts + 1)
    sums = np.cumsum(np.insert(a, 0, 0, axis=axis), axis=axis)
    out = np.take(sums, stops, axis=axis) - np.take(sums, starts, axis=axis)
    shape = [1] * a.ndim
    shape[axis] = n
    return out / (stops - starts).reshape(shape)


def render(s, spacing=(1.0, 1.0), width=None):
    """s in [0, 1] as lines of half blocks: each character is two pixels (top = foreground,
    bottom = background), in the 26 greys of the 256-colour palette."""
    if width is None:
        width = min(shutil.get_terminal_size((80, 24)).columns, 120)
    rows = max(1, round(width * s.shape[0] * spacing[0] / (s.shape[1] * spacing[1]) / 2)) * 2
    s = _bin_mean(_bin_mean(s, rows, 0), width, 1)
    grey = np.rint(s * 25).astype(int)
    colour = np.where(grey == 0, 16, np.where(grey == 25, 231, 231 + grey))
    lines = []
    for top, bottom in zip(colour[0::2], colour[1::2]):
        lines.append("".join(f"\x1b[38;5;{t};48;5;{b}m▀" for t, b in zip(top, bottom)) + "\x1b[0m")
    return "\n".join(lines)


def _save_png(s, path):
    import itk
    itk.imwrite(itk.GetImageFromArray(np.rint(s * 255).astype(np.uint8)), path)
    print(f"wrote {path}")


def _common_arguments(parser):
    parser.add_argument("-y", action="store_true", help="slice along array axis 1")
    parser.add_argument("-z", action="store_true", help="slice along array axis 2")
    parser.add_argument("--width", type=int, default=None,
                        help="width in characters (default: the terminal's, at most 120)")
    parser.add_argument("--png", default=None, help="also write the picture to this file")


def show_command():
    parser = argparse.ArgumentParser(description="Show the middle slice (or a projection) of volumes in the terminal.")
    parser.add_argument("volumes", nargs="+", help="images to show")
    projection = parser.add_mutually_exclusive_group()
    projection.add_argument("-max", "--max", dest="projection", action="store_const", const="max",
                            help="maximum intensity projection instead of the middle slice")
    projection.add_argument("-mean", "--mean", dest="projection", action="store_const", const="mean",
                            help="mean projection instead of the middle slice")
    _common_arguments(parser)
    args = parser.parse_args()
    if args.png and len(args.volumes) > 1:
        parser.error("--png takes one volume")
    for path in args.volumes:
        volume, spacing = _read(path)
        s, sp = _slice(volume, spacing, _axis(args), args.projection)
        s = _normalize(s, s)
        print(path, volume.shape, f"min {volume.min():g} max {volume.max():g}")
        print(render(s, sp, args.width))
        if args.png:
            _save_png(s, args.png)


def checkerboard_command():
    parser = argparse.ArgumentParser(
        description="Checkerboard (or difference) of the middle slices of two images on the same grid, such as "
                    "a fixed image and the moving image warped onto it.")
    parser.add_argument("fixed")
    parser.add_argument("warped")
    parser.add_argument("-diff", "--diff", action="store_true", help="show |fixed - warped| instead")
    parser.add_argument("--squares", type=int, default=5, help="checkerboard squares per side (default 5)")
    _common_arguments(parser)
    args = parser.parse_args()

    (a, spacing), (b, _) = _read(args.fixed), _read(args.warped)
    if a.shape != b.shape:
        raise SystemExit(f"{args.fixed} is {a.shape} but {args.warped} is {b.shape}: the checkerboard needs two "
                         "images on the same grid (unigradicon-register's --warped_moving_out is on the fixed grid)")
    axis = _axis(args)
    sa, sp = _slice(a, spacing, axis)
    sb, _ = _slice(b, spacing, axis)
    sa, sb = _normalize(sa, a), _normalize(sb, b)
    if args.diff:
        s = np.abs(sa - sb)
    else:
        rows = np.arange(sa.shape[0]) * args.squares // sa.shape[0]
        cols = np.arange(sa.shape[1]) * args.squares // sa.shape[1]
        s = np.where((rows[:, None] + cols[None, :]) % 2 == 0, sa, sb)
    print(f"{args.fixed} / {args.warped}", a.shape)
    print(render(s, sp, args.width))
    if args.png:
        _save_png(s, args.png)
