#!/usr/bin/env python
"""Crop and upscale a region of a captured page image, so a table or
figure can be read (or embedded) accurately.

Usage:
    python crop_region.py <image.png> <out.png> --x0 0.0 --y0 0.3 --x1 1.0 --y1 0.8
                          [--scale 2.0] [--grid]

Coordinates are FRACTIONS of the image (0..1) or absolute pixels when
`--px` is given. Use fractions: the same crop instruction then works for
any capture size.

Why: a two-up book page captured at 1456x869 puts table cells in ~7px
text. Cropping the table's region and upscaling 2-3x makes the cells
legible for transcription, and produces a clean image to embed beside the
reconstructed Markdown table.

`--grid` overlays a coordinate grid (10% cells, labelled) on the output
so you can read off the region to crop on the next pass.

Note on AX coordinates: the accessibility tree reports bounds in NATIVE
desktop pixels spanning ALL windows of the app (a reader renders several
pages side by side, some at negative x), while a window capture is
resized to the window. There is no reliable conversion between the two,
so pick the crop region by looking at the image instead of trusting AX
bounds.
"""
import argparse
import os
import sys

try:
    from PIL import Image, ImageDraw
except ImportError:
    sys.exit("Pillow not installed. Run: python3 -m pip install Pillow")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("out")
    ap.add_argument("--x0", type=float, default=0.0)
    ap.add_argument("--y0", type=float, default=0.0)
    ap.add_argument("--x1", type=float, default=1.0)
    ap.add_argument("--y1", type=float, default=1.0)
    ap.add_argument("--px", action="store_true", help="treat coords as pixels, not fractions")
    ap.add_argument("--scale", type=float, default=2.0)
    ap.add_argument("--grid", action="store_true", help="overlay a 10 percent coordinate grid")
    args = ap.parse_args()

    img = Image.open(args.image)
    w, h = img.size
    if args.px:
        x0, y0, x1, y1 = args.x0, args.y0, args.x1, args.y1
    else:
        x0, y0 = args.x0 * w, args.y0 * h
        x1, y1 = args.x1 * w, args.y1 * h
    x0 = max(0, min(int(x0), w - 1))
    y0 = max(0, min(int(y0), h - 1))
    x1 = max(x0 + 1, min(int(x1), w))
    y1 = max(y0 + 1, min(int(y1), h))

    crop = img.crop((x0, y0, x1, y1))
    if args.scale != 1:
        crop = crop.resize((int(crop.width * args.scale), int(crop.height * args.scale)),
                            Image.LANCZOS)

    if args.grid:
        d = ImageDraw.Draw(crop)
        cw, ch = crop.width / 10, crop.height / 10
        for i in range(1, 10):
            d.line([(cw * i, 0), (cw * i, crop.height)], fill=(255, 0, 0), width=1)
            d.line([(0, ch * i), (crop.width, ch * i)], fill=(255, 0, 0), width=1)
            d.text((cw * i + 3, 3), f"{i*10}", fill=(255, 0, 0))
            d.text((3, ch * i + 3), f"{i*10}", fill=(255, 0, 0))
        d.rectangle([0, 0, crop.width - 1, crop.height - 1], outline=(255, 0, 0), width=2)

    crop.save(args.out)
    print(f"SRC={args.image} {w}x{h}")
    print(f"CROP={x0},{y0},{x1},{y1}")
    print(f"SAVED={args.out} {crop.width}x{crop.height}")


if __name__ == "__main__":
    main()
