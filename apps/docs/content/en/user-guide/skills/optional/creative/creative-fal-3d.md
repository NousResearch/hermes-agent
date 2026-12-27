---
title: "Fal 3D — Generate 3D meshes (GLB) from text or an image via fal.ai"
sidebar_label: "Fal 3D"
description: "Generate 3D meshes (GLB) from text or an image via fal.ai"
---

<!-- This page is auto-generated from the skill's SKILL.md by apps/docs/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. -->

# Fal 3D

Generate 3D meshes (GLB) from text or an image via fal.ai.

## Skill metadata

| | |
|---|---|
| Source | Optional — install with `hermes skills install official/creative/fal-3d` |
| Path | `optional-skills/creative/fal-3d` |
| Version | `1.0.0` |
| Author | Hermes Agent (agent-tools-scout) |
| License | MIT |
| Platforms | linux, macos, windows |
| Tags | `3d`, `mesh`, `glb`, `text-to-3d`, `image-to-3d`, `fal`, `tripo`, `meshy`, `hunyuan`, `trellis`, `game-assets`, `generation` |
| Related skills | [`dream-loop`](../../optional/creative/creative-dream-loop.md), [`unreal-mcp`](../../optional/creative/creative-unreal-mcp.md) |

## Reference: full SKILL.md

:::info
The following is the complete skill definition that Hermes loads when this skill is triggered. This is what the agent sees as instructions when the skill is active.
:::

# fal-3d — hosted text-to-3D and image-to-3D

One script, one key, five hosted 3D generators. Use this when the user wants an
actual mesh file (GLB by default; FBX/OBJ/USDZ URLs when the model returns them)
for a game, a Blender/Unreal scene, AR, or a 3D print. Cloud generation takes
30 s to a few minutes and costs $0.22–1.50 per model; no local GPU.

## When to Use

- "Make me a 3D model of a treasure chest / cartoon fox / this mug in the photo"
- Game or scene assets for `unreal-mcp`, `dream-loop`, Blender, Godot, three.js
- Turn a product photo or a generated image (`image_generate`) into a mesh
- Something printable: geometry-only, then hand the GLB/OBJ to a slicer
- The user has a fal.ai account; any fal key works, saved as `FAL_3D_KEY`

Do NOT use for editing an existing mesh (retexture, rig, remesh — Meshy's own CLI
or Blender do that) or for scenes built from primitives (write the Blender/three.js
code instead).

## Models

| id | text | image | faces knob | pick it when |
|----|------|-------|------------|--------------|
| `hunyuan-3.1-rapid` (default) | yes | yes | model-decided | fastest and cheapest; $0.225 per model (+$0.15 `--pbr`); prompt ≤ 200 chars; OBJ+MTL out, GLB when available |
| `hunyuan-3.1-pro` | yes | yes | 40k–1.5M | dense high-poly mesh; $0.375; `--no-texture` gives a white geometry-only model |
| `tripo-p2` | yes | yes | ≤ 25k | production PBR assets, `--quad` topology, `--texture-quality`, seedable, `--negative-prompt`; $1.00–1.30 |
| `tripo-h3.5` | yes | yes | 1k–2M | sharpest geometry (crisp edges, fine parts), seedable, `--negative-prompt`; $0.30 untextured / $0.40 standard / $0.50 detailed / $0.60 extreme textures; no `--quad` |
| `meshy-7.5` | yes | yes | 100–300k | game-ready assets, `--quad`, `--pbr`; full high-poly mesh unless `--quad`/`--faces` (those turn on remeshing); $0.80 untextured / $1.20 textured; also returns FBX + USDZ |
| `meshy-t2.5` | yes | yes | 100–30k | cheapest textured game asset: $0.20 untextured / $0.60 textured, PBR included, seedable (text); triangles only (no `--quad`) |
| `meshy-t3-preview` | yes | yes | 100–30k (≤ 15k with `--quad`) | clean low-poly game asset, triangles by default or `--quad`, `--pbr`; $0.40 untextured / $0.80 textured; no seed; preview model (may change upstream) |
| `seed3d-3.0` | no | yes | tier default (~500k) | ByteDance, image only, dense mesh with 4K PBR textures; ~$0.50 per model, ~$0.22 with `--no-texture`; no `--faces`/`--seed` |
| `trellis-2` | no | yes | 5k–2M vertices | open Microsoft model, image only, GPU-time billing; good for a single clean product shot |

Prices come from fal's model pages at authoring time and change; `--dry-run` never
bills. Every endpoint is queue-based: the script blocks until the mesh is ready.

## Procedure

1. Locate the script (skills install under `~/.hermes/skills/`; profiles under
   `~/.hermes/profiles/<name>/skills/`):
   ```bash
   SKILL_DIR=$(dirname "$(find ~/.hermes/skills -path '*/fal-3d/SKILL.md' 2>/dev/null | head -1)")
   [ -f "$SKILL_DIR/SKILL.md" ] || { echo "fal-3d is not installed: hermes skills install official/creative/fal-3d"; false; }
   ```
   Stop here if that prints: `$SKILL_DIR` is `.` and every later command would fail.
2. Get an interpreter with the fal SDK once per machine. `hermes pm environment` builds
   (or reuses) an isolated venv from Hermes's own pinned `fal` extra and prints its
   Python; it never touches the environment Hermes runs in:
   ```bash
   PY="$(hermes pm environment fal-3d --extra fal)"
   "$PY" -c "import fal_client" || echo "fal environment failed — rerun the line above and read its error"
   test -n "$FAL_3D_KEY" || echo "FAL_3D_KEY missing — https://fal.ai/dashboard/keys"
   ```
   Loading this skill passes the saved `FAL_3D_KEY` to the `terminal` tool. Hermes
   keeps its own `FAL_KEY` out of the terminal, so a user who has only that one saves
   the same key again: `hermes config set FAL_3D_KEY <key>`.
3. Write the prompt as an object description, not a scene: one subject, material,
   style, and view-independent details ("low-poly wooden treasure chest, iron
   bands, closed lid, stylized game asset"). For image-to-3D use a single object on
   a plain background, front or three-quarter view; a busy photo yields a blob.
   Generate the reference with `image_generate` first when the user only has words
   but wants a specific look.
4. Preview the payload, then generate:
   ```bash
   "$PY" "$SKILL_DIR/scripts/fal_3d.py" --model hunyuan-3.1-rapid \
     --prompt "low-poly wooden treasure chest, iron bands, closed lid" --dry-run
   "$PY" "$SKILL_DIR/scripts/fal_3d.py" --model hunyuan-3.1-rapid \
     --prompt "low-poly wooden treasure chest, iron bands, closed lid" -o chest
   ```
   `--dry-run` prints only `{endpoint, payload}`. Hunyuan rapid may return OBJ
   instead of GLB, so give `-o` no extension there and read `format` from the JSON.
   Image-to-3D from a local file (uploaded to fal's CDN first) or a URL; `--prompt`
   is ignored (with a stderr note) when `--image` is given:
   ```bash
   "$PY" "$SKILL_DIR/scripts/fal_3d.py" --model tripo-p2 --image ./mug.png \
     --quad --faces 20000 --pbr -o mug.glb
   ```
   Cheap geometry for printing (no textures):
   ```bash
   "$PY" "$SKILL_DIR/scripts/fal_3d.py" --model meshy-7.5 \
     --prompt "chess knight piece, smooth, solid base" --no-texture -o knight.glb
   ```
   Give the `terminal` call `timeout=600`: the default 180 s can end a textured or
   dense model early. The script prints `queued: request_id=...` and then one
   `generated: <url>` line per file on stderr as it goes. If a run is cut off after
   either, the job is already billed, so do not generate again. Download the URLs, or
   look them up by request ID (`--dry-run` prints the endpoint):
   ```bash
   "$PY" -c "import os, fal_client; print(fal_client.SyncClient(key=os.environ['FAL_3D_KEY']).result('<endpoint>', '<request_id>'))"
   ```
5. The script prints JSON with `output`, `url`, `format`, `preview_url`, `seed` and
   `other_formats` (FBX/OBJ/USDZ URLs when the model returned them). `output` is an
   absolute path; return the mesh with `MEDIA:<output>`, show the `preview_url` render so
   the user can judge without opening a viewer, and mention the seed when present.
6. Iterate by changing one thing at a time (prompt wording, model, seed, `--faces`).
   Escalate cost only when the cheap tier fails: `hunyuan-3.1-rapid` (or `meshy-t2.5`
   for a low-poly game asset with PBR) → `tripo-h3.5` (detailed hard-surface or many-part objects, seedable, $0.40) → `hunyuan-3.1-pro` → `tripo-p2` (`--quad`, `--faces` ≤ 25k) → `meshy-7.5` (when FBX/USDZ
   downloads or higher polycounts are needed). `--quad` (tripo, meshy-7.5, meshy-t3-preview) gives cleaner
   topology for sculpting and rigging; triangles are fine for engines.

## Pitfalls

- **`--faces` is clamped, never rejected** — 5,000 on `hunyuan-3.1-pro` becomes
  40,000 (its floor); 999,999 on `tripo-p2` becomes 25,000. Models with no face knob
  (`hunyuan-3.1-rapid`) drop it and the script prints a `note: ... ignored` line on
  stderr. `--list` shows each range.
- **`--seed` is only honoured where declared**: tripo-p2 / tripo-h3.5, meshy-t2.5
  text-to-3D, trellis-2. Hunyuan and Meshy 7.5 have no seed knob; Meshy image-to-3D has none either.
- **`--no-texture` maps per model**: tripo `texture=false, pbr=false`; meshy
  `mode=preview` / `should_texture=false`; hunyuan pro `generate_type=Geometry`;
  hunyuan rapid `enable_geometry=true`. Trellis always textures.
- **`tripo-h3.5` picks a dense mesh when `--faces` is unset**: a textured lantern came
  back as a 56 MB GLB. Pass `--faces 50000` (or lower) for a game-engine or web asset.
- **Hunyuan rapid returns OBJ + MTL + a texture PNG**, not always a GLB; the script
  saves the OBJ with its MTL and texture beside it, named after the OBJ so two meshes
  can share a folder (listed in `companions`), and fixes the extension when `-o` has none. Deliver all three files together.
  Pass `-o thing.glb` only for models that return GLB, or check `format` in the JSON.
- **`trellis-2` has no text-to-3D endpoint**; the script exits with a message to pass
  `--image`. Generate a reference with `image_generate` first.
- **Prompt length limits**: hunyuan rapid 200 chars, meshy 600, tripo/hunyuan pro 1024.
  Over-long prompts are rejected by the endpoint (HTTP 422), not truncated.
- **Local `--image` files are uploaded to fal's public CDN** (`upload_file`);
  say so when the reference is a private photo, or pass a URL you already host.
- **`fal_client` errors with "User is locked. Reason: Exhausted balance"** means the
  fal account needs a top-up, not a code problem. Surface the message.
- The script only forwards keys each endpoint's OpenAPI schema declares; `--quad`
  on hunyuan is dropped with a stderr note, not an error.

## Verification

- `"$PY" fal_3d.py --list` prints every model with its text and image endpoints.
- `--dry-run` shows the exact endpoint + payload before any billable call, and
  `<upload:/abs/path>` in place of a local image instead of uploading it.
- After generation the output file starts with the `glTF` magic (`head -c 4 out.glb`)
  for GLB, or `# ` / `v ` lines for OBJ; `preview_url` opens to a rendered PNG.
