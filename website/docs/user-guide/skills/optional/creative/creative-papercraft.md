---
title: "Papercraft — Pop-up papercraft scenes, games and films, upstream-kept"
sidebar_label: "Papercraft"
description: "Pop-up papercraft scenes, games and films, upstream-kept"
---

{/* This page is auto-generated from the skill's SKILL.md by website/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. */}

# Papercraft

Pop-up papercraft scenes, games and films, upstream-kept.

## Skill metadata

| | |
|---|---|
| Source | Optional — install with `hermes skills install official/creative/papercraft` |
| Path | `optional-skills/creative/papercraft` |
| Version | `0.7.0` |
| Author | Shikhar (xikhar/papercraft) |
| License | MIT |
| Platforms | linux, macos, windows |
| Tags | `papercraft`, `three-js`, `canvas`, `diorama`, `game`, `animation`, `video`, `creative-coding` |
| Related skills | [`p5js`](../../bundled/creative/creative-p5js.md), [`hyperframes`](../../optional/creative/creative-hyperframes.md) |

## Reference: full SKILL.md

:::info
The following is the complete skill definition that Hermes loads when this skill is triggered. This is what the agent sees as instructions when the skill is active.
:::

# Papercraft (upstream-maintained)

> **Catalog stub.** This entry is maintained upstream at
> [xikhar/papercraft](https://github.com/xikhar/papercraft) (MIT).
> `hermes skills install official/creative/papercraft` pulls the current
> `skills/papercraft/` tree live from that repo (quarantined and scanned like
> any hub install), so this directory holds only the catalog metadata.

Papercraft builds games, interactive scenes, web pages, animations and videos
in one look: a pop-up book diorama made of printed cardstock. Pieces fold up on
hinges from a printed ground, cast soft shadows coloured by the world, and are
seen through a tilt-shift macro lens, with calm hinge motion and optional soft
paper sounds. Everything is drawn in the browser (three.js or Canvas/SVG/CSS);
no image generation is needed. The skill teaches the method (material rules,
structure types, palettes, lighting, lens, motion, sound) and ships a kit of
importable plumbing, two starter templates, and scripts that capture and
measure the result against numeric quality gates.

## When to Use

- "Make a little paper diorama / pop-up book scene of X."
- A browser game or walkable world in a handmade storybook style.
- A short vertical film (9:16 Reel, square post, 4K) that should look like
  paper, with deterministic capture to MP4.
- A landing page or UI with a papercraft look.

Not for real folding instructions, printable craft patterns, or "paper" as in
documents. For general generative art use `p5js`; for HTML-to-video of any
other style use `hyperframes`.

## What the install contains

| Path | Use |
|---|---|
| `SKILL.md` | the 12 material laws, the build process, the "done when" checklist |
| `references/*.md` | look, structures, mechanisms, palettes, motion, sound, formats, three.js, 2D web, worlds, process, gallery |
| `assets/lib/` | kit to import: paper, cards, layered prints, hinges, light, lens, walk field, life, sound, music |
| `assets/templates/popup-3d/`, `popup-2d/` | starter harnesses with a `window.__papercraft` capture hook |
| `assets/gallery/` | reference frames (quality bar and range, never content to copy) |
| `scripts/capture.py` | serves the project, drives headless Chrome, writes PNG stills or MP4s, reports build stats and page errors |
| `scripts/measure.py` | numeric gates on a frame (palette, shadow warmth, tilt-shift focus, print detail, bare ground) |
| `scripts/paper_textures.py`, `extract_cutouts.py`, `ab_sheet.py` | paper texture sets, cutout extraction, blind A/B sheets |

## Prerequisites

- A browser for the templates (three.js r187 loads from the jsDelivr CDN).
- Scripts: Python 3 with `numpy` and `Pillow`; `capture.py` also needs
  Playwright with Chrome, and `ffmpeg` on `PATH` for video. A private venv
  keeps them off the system Python:
  `uv venv ~/.cache/papercraft-venv && uv pip install -p ~/.cache/papercraft-venv numpy pillow playwright`.

## Hermes notes

- Copy `assets/` into the user's project (the templates import the kit through
  an importmap pointing at `../../`), then run
  `~/.cache/papercraft-venv/bin/python "$HERMES_SKILL_DIR/scripts/capture.py" <project> overview --page templates/popup-3d/index.html`.
- `capture.py` launches Chrome with `--enable-gpu`. On a Linux host with no
  GPU (servers, containers) that launch can fail with
  `Page.captureScreenshot: Unable to capture screenshot` or hang. Work from a
  copy of the script whose `args = [...]` line is
  `['--enable-unsafe-swiftshader', '--use-angle=swiftshader']`; frames then
  render on the CPU (slower, same output).
- Use `vision_analyze` on each captured frame: upstream's rule is to look at
  the image, not only at the `measure.py` gates.
- Image generation is optional and only for when the user asks; use
  `image_generate` then.

## Verification

After install, copy `assets/` to a scratch project and capture the 3D
template's opening frame. A healthy run prints a `build … ms, pieces N` line,
`hero: no card cuts into another`, and `-> frames/overview.png`; then
`python scripts/measure.py <project>/frames/overview.png` ends with
`=> N PASS, 0 WARN` on the template's countryside scene.
