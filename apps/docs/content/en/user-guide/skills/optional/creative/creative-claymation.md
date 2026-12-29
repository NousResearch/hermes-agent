---
title: "Claymation — Stop-motion clay scenes, clips and games; upstream-kept"
sidebar_label: "Claymation"
description: "Stop-motion clay scenes, clips and games; upstream-kept"
---

<!-- This page is auto-generated from the skill's SKILL.md by apps/docs/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. -->

# Claymation

Stop-motion clay scenes, clips and games; upstream-kept.

## Skill metadata

| | |
|---|---|
| Source | Optional — install with `hermes skills install official/creative/claymation` |
| Path | `optional-skills/creative/claymation` |
| Version | `1.5.0` |
| Author | Narinthon Yangngam (fournarin/claymation) |
| License | MIT |
| Platforms | linux, macos, windows |
| Tags | `creative`, `3d`, `threejs`, `animation`, `stop-motion`, `clay`, `video`, `games` |
| Related skills | [`hyperframes`](../../optional/creative/creative-hyperframes.md), [`p5js`](../../bundled/creative/creative-p5js.md), [`manim-video`](../../bundled/creative/creative-manim-video.md) |

## Reference: full SKILL.md

:::info
The following is the complete skill definition that Hermes loads when this skill is triggered. This is what the agent sees as instructions when the skill is active.
:::

# Claymation (upstream-maintained)

> **Catalog stub.** This entry is maintained upstream at
> [fournarin/claymation](https://github.com/fournarin/claymation) (MIT).
> `hermes skills install official/creative/claymation` pulls the current
> `skills/claymation/` (SKILL.md, the clay kit, example scenes, references and
> the headless renderer) live from that repo, quarantined and scanned like any
> hub install, so this directory holds only the catalog metadata.

The agent sculpts a subject as soft plasticine pieces in a small JavaScript
scene file, lights it as a tabletop set and moves it "on twos" (12 poses a
second). The kit supplies the clay material, finger marks, set, light and macro
lens. A bundled renderer turns a scene into a PNG, contact sheet, MP4, WebP or
GIF without a browser, a display or a GPU, and exports GLB/OBJ for Blender or a
game engine. No API key, no image or video model, no per-render cost.

## When to Use

- "Make a claymation / stop-motion / plasticine loop, title or character."
- A handmade, tactile hero section or a small browser game with a clay look.
- A clay 3D model (GLB/OBJ) to take into Blender or a game engine.

Use `hyperframes` for HTML motion graphics and captions, `manim-video` for
maths explainers, and `video_generate` for photoreal or filmed footage.

## Prerequisites

- Node.js 22+ and one `npm install` inside the installed skill folder
  (three 0.162.0, headless `gl`, `pngjs`; about 5 seconds, prebuilt binaries).
- `ffmpeg` on `PATH` for MP4, WebP and GIF; stills need none.
- Rendering is local. Browser pages load three.js from jsDelivr unless you
  bundle it.

## Notes for Hermes users

- Run the renderer with the `terminal` tool and look at every still or contact
  sheet with `vision_analyze`. Expect two or three rounds; the first render is
  rarely the one to deliver.
- Keep the user's scene files in their project, not in the skill folder:
  a skill update replaces that folder, `node_modules` included, so run
  `npm install` again after one.

## Verification

`node scripts/render.mjs assets/scenes/starter.js --still 1.5 --out <dir>/starter`
prints `still <dir>/starter.png (1280x720)` and the image shows a blue clay bird
beside a red mushroom. For a loop, `--loopcheck` says whether the last frame
leads back into the first.
