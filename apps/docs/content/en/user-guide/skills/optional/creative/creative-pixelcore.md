---
title: "Pixelcore — Build lit, layered pixel-art games and loops, upstream-kept"
sidebar_label: "Pixelcore"
description: "Build lit, layered pixel-art games and loops, upstream-kept"
---

<!-- This page is auto-generated from the skill's SKILL.md by apps/docs/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. -->

# Pixelcore

Build lit, layered pixel-art games and loops, upstream-kept.

## Skill metadata

| | |
|---|---|
| Source | Optional — install with `hermes skills install official/creative/pixelcore` |
| Path | `optional-skills/creative/pixelcore` |
| Version | `1.0.0` |
| Author | Shikhar (xikhar/pixelcore) |
| License | MIT |
| Platforms | linux, macos, windows |
| Tags | `pixel-art`, `game-dev`, `webgl2`, `animation`, `retro`, `2d-lighting`, `loop`, `gif` |
| Related skills | [`pixel-art`](../../optional/creative/creative-pixel-art.md) |

## Reference: full SKILL.md

:::info
The following is the complete skill definition that Hermes loads when this skill is triggered. This is what the agent sees as instructions when the skill is active.
:::

# Pixelcore (upstream-maintained)

> **Catalog stub.** This entry is maintained upstream at
> [xikhar/pixelcore](https://github.com/xikhar/pixelcore) (MIT).
> `hermes skills install official/creative/pixelcore` pulls the current
> `skills/pixelcore/` tree live from that repo (quarantined and scanned like
> any hub install), so this directory holds only the catalog metadata.

Pixelcore builds pixel art that is lit and layered instead of flat: stills,
seamless loops, short films, small playable 2D games, character sheets and UI
screens. It ships a zero-dependency WebGL2 engine with computed 2D light
(shadows, occlusion, reflections, gloss, haze, bloom) and a fixed palette snap,
plus Node scripts that plan a frame from a picture or a brief, capture it in
headless Chrome, run timed "look rounds" that measure the frame and name the
next fix, and record MP4/GIF. Everything is composed from primitives (planes,
shapes, forms, materials, light and motion operators); there are no sprite
sheets.

## When to Use

- "Make a pixel-art side-scroller / platformer / top-down game."
- A pixel animation, walk cycle, creature, parallax scene or seamless GIF loop.
- A pixel poster, wallpaper, menu or HUD, from words, a photo, a sketch or a
  screenshot of the user's own game.

Not for converting an existing image to pixel art or adding retro filters: use
`pixel-art`. Not for rotatable fake-3D objects: `sprite-stacking`. Not for
vector, 3D or photoreal art.

## What the install contains

| Path | Use |
|---|---|
| `SKILL.md` | the six primitive families, ten laws, frame spec, workflow, per-deliverable reading route |
| `assets/engine/` | the WebGL2 engine (deferred 2D light, palette snap, motion) |
| `assets/pages/` | the first page per deliverable (`still`, `loop`, `game`, `character`, `ui`) |
| `assets/starter/`, `assets/gallery/` | grey demo project; reference frames used as style anchors |
| `scripts/*.mjs` | `new-project`, `serve`, `refkit`, `round`, `shot`, `record`, `look`, `rigid`, `build-single`, `selftest` |
| `references/*.md` | primitives, surfaces, light, motion, characters, life, translate, formats, style |

## Prerequisites

- Node.js 22 or newer (the headless driver uses Node's built-in WebSocket).
- Chrome or Chromium; set `CHROME=/path/to/chrome` to override auto-detection.
- Optional `ffmpeg` on `PATH` for MP4/GIF output (`PX_FFMPEG` overrides).
- No npm packages, bundlers or CDNs.

## Hermes notes

- Upstream's commands write the skill folder as `$S`, set from another
  agent's skill-dir variable; in Hermes that is the installed skill
  directory, so set
  `S="$HERMES_SKILL_DIR"` (or the absolute path `skill_view` reports) before
  the commands in the upstream `## Start` block.
- Run `node "$S/scripts/selftest.mjs"` once per machine first. If it reports
  `Chrome exited during startup` (code 21 for a snap Chromium, SIGABRT for
  others) on Linux, the host blocks Chrome's user-namespace sandbox (Ubuntu
  24.04+ AppArmor). The harness adds `--no-sandbox` only for root, so point
  `CHROME` at a two-line wrapper:
  `mkdir -p ~/.local/bin && printf '#!/bin/sh\nexec /path/to/chrome --no-sandbox "$@"\n' > ~/.local/bin/chrome-nosandbox && chmod +x ~/.local/bin/chrome-nosandbox && export CHROME=~/.local/bin/chrome-nosandbox`.
  A snap Chromium still exits with code 21 behind the wrapper (verified on
  Ubuntu 26.04): use a non-snap Chrome/Chromium binary, e.g. the one the
  `browser` toolset installs under `~/.hermes/tools/chromium-*/`.
- No GPU: `PX_GPU=swiftshader` (or `--gpu swiftshader` on selftest) switches
  the harness to software WebGL2; expect slower captures.
- `serve.mjs --detach` leaves a local server running; stop it with
  `node "$S/scripts/serve.mjs" --stop --port <port>` when the work is handed
  over.
- Upstream says to judge frames by looking at them: open the `shots/*.png`
  sheets that `round.mjs` and `shot.mjs` write with `vision_analyze` before
  every next change.
- The time budget is the user's: hand over only through
  `node "$S/scripts/round.mjs" --handover`, as upstream requires.

## Verification

After install, `node "$S/scripts/selftest.mjs"` ends `selftest: PASS`, and
`node "$S/scripts/new-project.mjs" demo --kind still --size 480x270`, then
from `demo/` `serve.mjs --port <port> --detach` and
`PX_PORT=<port> node "$S/scripts/shot.mjs" index.html --out out/still.png --t 0 --strict`
prints `--strict: OK` and writes a 480x270 PNG.
