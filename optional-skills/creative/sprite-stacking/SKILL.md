---
name: sprite-stacking
description: "Rotatable fake-3D pixel art from 4 views, upstream-kept."
version: 1.0.0
author: Daniel White (danielwh2/sprite-stacking)
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [pixel-art, sprite-stacking, game-dev, godot, unity, phaser, canvas, voxel]
    category: creative
    related_skills: [pixel-art]
    upstream:
      repo: danielwh2/sprite-stacking
      path: skills/sprite-stacking
---

# Sprite Stacking (upstream-maintained)

> **Catalog stub.** This entry is maintained upstream at
> [danielwh2/sprite-stacking](https://github.com/danielwh2/sprite-stacking)
> (MIT). `hermes skills install official/creative/sprite-stacking` pulls the
> current `skills/sprite-stacking/` tree live from that repo (quarantined and
> scanned like any hub install), so this directory holds only the catalog
> metadata.

Sprite stacking draws an object as a strip of flat top-down slices, each
rotated by the same angle and lifted one pixel, so one small sheet gives every
viewing angle in crisp pixels (the look of a rotating pixel-art car or house).
This skill turns a 4-view model sheet (TOP, SIDE, FRONT, BACK) into a carved
slice strip with a visual-hull slicer, writes a check sheet and a standalone
HTML turntable, and gives the render loop and its numbers for web Canvas,
Godot, Unity and Phaser. Articulated parts (doors, hoods, turrets, wheels) get
their own sub-stacks and a `rig.json` of hinges.

## When to Use

- "Make a rotatable pixel art car / house / ship / tower."
- Adding sprite-stacked props to an existing 2D game renderer.
- Turntable stills or video of a pixel-art object.

Not for flat pixel-art images or retro filters on photos: use `pixel-art`.

## What the install contains

| Path | Use |
|---|---|
| `SKILL.md` | pick the path, get a 4-view sheet, carve, render, "done when" list, lessons table |
| `scripts/views_to_slices.py` | the slicer: background removal, outline strip, shared palette, visual-hull carving, check sheet, viewer |
| `scripts/articulate.py` | `VoxelVolume` and rig export for multi-part moving stacks |
| `scripts/viewer.html`, `scripts/rig_viewer.html` | standalone turntable viewers |
| `references/engines.md` | per-engine loaders (Godot, Unity, Phaser, Canvas) |

## Prerequisites

Python 3 with `Pillow` and `NumPy` for the scripts. A private venv keeps them
off the system Python:
`uv venv ~/.cache/sprite-stacking-venv && uv pip install -p ~/.cache/sprite-stacking-venv numpy pillow`
(or one-off: `uv run --with numpy --with pillow python scripts/views_to_slices.py …`).

## Hermes notes

- Source of the 4-view sheet, in upstream's order: `image_generate` with the
  skill's verbatim prompt (swap only the subject), the user's own sheet, or a
  short PIL script that draws the four views at native resolution.
- Run the slicer from the skill dir:
  `~/.cache/sprite-stacking-venv/bin/python "$HERMES_SKILL_DIR/scripts/views_to_slices.py" views.png slices.png --top-nose down --preview check.png --html viewer.html`
  (`--top-nose down` for anything that is not a vehicle).
- Upstream's rule "never ship a stack you have not rendered and looked at":
  open `check.png` with `vision_analyze` before delivering.

## Verification

After install, a drawn 4-view sheet through `views_to_slices.py` prints
`N slices of W x H px -> slices.png`, `preview -> check.png` and
`viewer -> viewer.html`, and exits 0; the check sheet shows the four source
views, an exploded stack and eight turntable angles.
