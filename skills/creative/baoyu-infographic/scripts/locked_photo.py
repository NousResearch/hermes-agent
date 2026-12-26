#!/usr/bin/env python3
"""Place a user-supplied photo into a rendered layout without regenerating it.

The photo is composited deterministically (Pillow, no model call) into one
placement rectangle. Only uniform scaling is applied by default: the photo is
never cropped, recoloured, or cut out of its background. If it cannot fill the
rectangle within ``--max-gap`` the script refuses with a crop decision instead
of guessing. A crop runs only with ``--allow-crop`` and an explicit ``--crop``
box in source pixels.

Outputs (all next to ``--out``):
  <out>                      the finished layout (clean, no proof marks)
  <out stem>.proof.png       before | after, placement rectangle outlined
  <out stem>.manifest.json   source hashes, rectangle, scale, verification

``verify`` re-checks a finished file against its manifest and the source photo.

Exit codes: 0 placed / verified, 2 usage or input error, 3 crop decision
needed (nothing written), 4 verification failed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

RESAMPLE = Image.Resampling.LANCZOS
DEFAULT_MAX_GAP = 0.10
PROOF_COLOR = (255, 0, 160)


class PlacementError(Exception):
    """Input the script refuses to place (exit 2)."""


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _pixels_sha256(img: Image.Image) -> str:
    """Hash of decoded pixels, independent of file encoding."""
    rgb = img.convert("RGB")
    digest = hashlib.sha256(f"{rgb.width}x{rgb.height}:".encode())
    digest.update(rgb.tobytes())
    return digest.hexdigest()


def _parse_box(text: str, name: str) -> tuple[int, int, int, int]:
    try:
        x, y, w, h = (int(part) for part in text.split(","))
    except ValueError as exc:
        raise PlacementError(f"{name} must be X,Y,W,H in pixels, got {text!r}") from exc
    if w <= 0 or h <= 0 or x < 0 or y < 0:
        raise PlacementError(f"{name} needs non-negative X,Y and positive W,H, got {text!r}")
    return x, y, w, h


def load_source(path: Path) -> tuple[Image.Image, bool]:
    """Decode the photo as displayed (EXIF orientation applied), opaque RGB.

    A photo with real transparency is refused: flattening it would invent a
    background, which counts as changing the photo.
    """
    with Image.open(path) as raw:
        raw.load()
        rotated = raw.getexif().get(0x0112, 1) != 1
        img = ImageOps.exif_transpose(raw) or raw
        if img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info:
            alpha = img.convert("RGBA").getchannel("A")
            if ImageOps.invert(alpha).getbbox() is not None:  # any alpha < 255
                raise PlacementError(
                    "photo has transparent pixels; placing it would need a background "
                    "decision. Ask the user, or supply an opaque photo."
                )
        return img.convert("RGB"), rotated


def plan_placement(
    src_size: tuple[int, int],
    rect: tuple[int, int, int, int],
    max_gap: float,
) -> dict:
    """Uniform 'contain' fit of the photo inside rect, centred.

    Returns the plan, or a ``needs_crop_decision`` plan when the unfilled
    share of the rectangle along either axis exceeds ``max_gap``.
    """
    sw, sh = src_size
    rx, ry, rw, rh = rect
    scale = min(rw / sw, rh / sh)
    pw, ph = max(1, round(sw * scale)), max(1, round(sh * scale))
    gap_x, gap_y = (rw - pw) / rw, (rh - ph) / rh
    plan = {
        "scale": scale,
        "placed": [rx + (rw - pw) // 2, ry + (rh - ph) // 2, pw, ph],
        "gap": [round(gap_x, 4), round(gap_y, 4)],
    }
    if max(gap_x, gap_y) > max_gap:
        # The crop that WOULD fill the rect at the same aspect, for the user to approve or edit.
        target = rw / rh
        if sw / sh > target:
            cw = round(sh * target)
            crop = [(sw - cw) // 2, 0, cw, sh]
        else:
            ch = round(sw / target)
            crop = [0, (sh - ch) // 2, sw, ch]
        plan.update(status="needs_crop_decision", suggested_crop=crop)
    else:
        plan["status"] = "fits"
    return plan


def _rendered_photo(src: Image.Image, plan: dict) -> Image.Image:
    _, _, pw, ph = plan["placed"]
    return src if src.size == (pw, ph) else src.resize((pw, ph), RESAMPLE)


def _region(img: Image.Image, box: list[int]) -> Image.Image:
    x, y, w, h = box
    return img.crop((x, y, x + w, y + h))


def _mean_abs_diff(a: Image.Image, b: Image.Image, size: int = 32) -> float:
    """Coarse likeness figure for the proof (0 = identical, 255 = opposite).

    Informational only: the gate is the exact pixel match above, because
    noisy photos legitimately score high here after resampling.
    """
    pa = a.convert("RGB").resize((size, size), Image.Resampling.BOX).tobytes()
    pb = b.convert("RGB").resize((size, size), Image.Resampling.BOX).tobytes()
    return sum(abs(x - y) for x, y in zip(pa, pb)) / len(pa)


def verify_output(
    out_img: Image.Image, before: Image.Image | None, src: Image.Image, plan: dict
) -> dict:
    """Check the photo region holds the source and nothing else changed."""
    placed = plan["placed"]
    region = _region(out_img.convert("RGB"), placed)
    expected = _rendered_photo(src, plan)
    checks = {
        "photo_region_matches_source_render": _pixels_sha256(region) == _pixels_sha256(expected),
        "photo_region_likeness_mad": round(_mean_abs_diff(region, src), 3),
        "unscaled": tuple(placed[2:]) == src.size,
    }
    if checks["unscaled"]:
        checks["photo_region_identical_to_source_pixels"] = (
            _pixels_sha256(region) == _pixels_sha256(src)
        )
    if before is not None:
        masked_out, masked_before = out_img.convert("RGB").copy(), before.convert("RGB").copy()
        x, y, w, h = placed
        for canvas in (masked_out, masked_before):
            canvas.paste((0, 0, 0), (x, y, x + w, y + h))
        checks["outside_photo_unchanged"] = (
            _pixels_sha256(masked_out) == _pixels_sha256(masked_before)
        )
    checks["ok"] = (
        checks["photo_region_matches_source_render"]
        and checks.get("photo_region_identical_to_source_pixels", True)
        and checks.get("outside_photo_unchanged", True)
    )
    return checks


def _proof(before: Image.Image, after: Image.Image, plan: dict, rect: list[int]) -> Image.Image:
    """Side-by-side before | after with the requested and placed rectangles drawn."""
    gap = 24
    sheet = Image.new("RGB", (before.width * 2 + gap, before.height + 40), (255, 255, 255))
    sheet.paste(before.convert("RGB"), (0, 40))
    sheet.paste(after.convert("RGB"), (before.width + gap, 40))
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 12), "BEFORE (layout)", fill=(0, 0, 0))
    draw.text((before.width + gap + 8, 12), "AFTER (locked photo placed)", fill=(0, 0, 0))
    for offset in (0, before.width + gap):
        rx, ry, rw, rh = rect
        draw.rectangle((offset + rx, 40 + ry, offset + rx + rw - 1, 40 + ry + rh - 1),
                       outline=PROOF_COLOR, width=2)
    px, py, pw, ph = plan["placed"]
    ox = before.width + gap
    draw.rectangle((ox + px, 40 + py, ox + px + pw - 1, 40 + py + ph - 1),
                   outline=(0, 200, 255), width=1)
    label = f"placed {px},{py} {pw}x{ph} scale {plan['scale']:.4f}"
    draw.text((ox + rx + 4, 40 + ry + rh + 4), label, fill=PROOF_COLOR)
    return sheet


def _sidecars(out: Path) -> tuple[Path, Path]:
    return out.with_name(out.stem + ".proof.png"), out.with_name(out.stem + ".manifest.json")


def place(args: argparse.Namespace) -> int:
    photo, layout, out = Path(args.photo), Path(args.layout), Path(args.out)
    rect = _parse_box(args.rect, "--rect")
    if args.crop and not args.allow_crop:
        raise PlacementError("--crop needs --allow-crop (the user must approve cropping)")
    source_file_sha = _file_sha256(photo)
    src, exif_rotated = load_source(photo)
    source_pixels_sha = _pixels_sha256(src)
    source_size = list(src.size)
    with Image.open(layout) as raw_layout:
        before = raw_layout.convert("RGB")
    rx, ry, rw, rh = rect
    if rx + rw > before.width or ry + rh > before.height:
        raise PlacementError(f"--rect {args.rect} lies outside the {before.width}x{before.height} layout")

    crop_box = None
    if args.crop:
        crop_box = list(_parse_box(args.crop, "--crop"))
        cx, cy, cw, ch = crop_box
        if cx + cw > src.width or cy + ch > src.height:
            raise PlacementError(f"--crop {args.crop} lies outside the {src.width}x{src.height} photo")
        src = src.crop((cx, cy, cx + cw, cy + ch))

    plan = plan_placement(src.size, rect, args.max_gap)
    if plan["status"] == "needs_crop_decision":
        print(json.dumps({
            "status": "needs_crop_decision",
            "message": (
                "The photo does not fill the placement rectangle without cropping. "
                "Ask the user: crop (suggested box below, source pixels), resize the "
                "rectangle, or accept the gap with a larger --max-gap."
            ),
            "photo_size": list(src.size), "rect": list(rect),
            "gap": plan["gap"], "suggested_crop": plan["suggested_crop"],
            "source_sha256": source_file_sha,
        }, indent=2))
        return 3

    after = before.copy()
    placed = plan["placed"]
    after.paste(_rendered_photo(src, plan), (placed[0], placed[1]))
    checks = verify_output(after, before, src, plan)
    if not checks["ok"]:
        print(json.dumps({"status": "verification_failed", "checks": checks}, indent=2))
        return 4

    proof_path, manifest_path = _sidecars(out)
    for destination in (out, proof_path, manifest_path):
        if destination.exists() or destination.is_symlink():
            raise PlacementError(f"{destination} already exists; choose a new output name")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("xb") as output:
        after.save(output, format="PNG")
    with proof_path.open("xb") as proof:
        _proof(before, after, plan, list(rect)).save(proof, format="PNG")
    if _file_sha256(photo) != source_file_sha:
        raise PlacementError("source photo changed on disk during placement")
    manifest = {
        "status": "placed",
        "source": {
            "path": str(photo.resolve()),
            "sha256": source_file_sha,
            "pixels_sha256": source_pixels_sha,
            "size": source_size,
            "exif_orientation_applied": exif_rotated,
        },
        "layout": {"path": str(layout.resolve()), "sha256": _file_sha256(layout),
                   "size": [before.width, before.height]},
        "rect": list(rect),
        "placement": plan,
        "edits": {
            "crop": crop_box,
            "background_removed": False,
            "recolored": False,
            "scaling": "none" if checks["unscaled"] else "uniform lanczos",
        },
        "output": {"path": str(out.resolve()), "sha256": _file_sha256(out)},
        "proof": str(proof_path.resolve()),
        "checks": checks,
    }
    with manifest_path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"status": "placed", "out": str(out), "proof": str(proof_path),
                      "manifest": str(manifest_path), "checks": checks}, indent=2))
    return 0


def verify(args: argparse.Namespace) -> int:
    out = Path(args.out)
    manifest = json.loads(_sidecars(out)[1].read_text(encoding="utf-8-sig"))
    photo = Path(args.photo or manifest["source"]["path"])
    problems = []
    if _file_sha256(photo) != manifest["source"]["sha256"]:
        problems.append("source photo hash differs from the manifest")
    src, _ = load_source(photo)
    if manifest["edits"]["crop"]:
        cx, cy, cw, ch = manifest["edits"]["crop"]
        src = src.crop((cx, cy, cx + cw, cy + ch))
    layout = Path(manifest["layout"]["path"])
    before = None
    if layout.exists() and _file_sha256(layout) == manifest["layout"]["sha256"]:
        with Image.open(layout) as raw_layout:
            before = raw_layout.convert("RGB")
    with Image.open(out) as raw_out:
        checks = verify_output(raw_out.convert("RGB"), before, src, manifest["placement"])
    if not checks["ok"]:
        problems.append("placed pixels do not match the source photo")
    result = {"status": "verified" if not problems else "verification_failed",
              "problems": problems, "checks": checks}
    print(json.dumps(result, indent=2))
    return 0 if not problems else 4


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("place", help="composite the photo into the layout")
    p.add_argument("--layout", required=True, help="rendered layout image (PNG/JPEG)")
    p.add_argument("--photo", required=True, help="user-supplied photo to keep unchanged")
    p.add_argument("--rect", required=True, help="placement rectangle X,Y,W,H in layout pixels")
    p.add_argument("--out", required=True, help="output PNG path")
    p.add_argument("--max-gap", type=float, default=DEFAULT_MAX_GAP,
                   help="largest unfilled share of the rectangle per axis before asking "
                        f"for a crop decision (default {DEFAULT_MAX_GAP})")
    p.add_argument("--allow-crop", action="store_true",
                   help="user approved cropping; required with --crop")
    p.add_argument("--crop", help="crop box X,Y,W,H in source photo pixels")
    p.set_defaults(func=place)
    v = sub.add_parser("verify", help="re-check a placed output against its manifest")
    v.add_argument("--out", required=True, help="output PNG written by place")
    v.add_argument("--photo", help="source photo (default: path in the manifest)")
    v.set_defaults(func=verify)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (PlacementError, OSError) as exc:
        print(json.dumps({"status": "error", "message": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
