---
name: studio-material
description: "Separate interactive objects from scenery in play."
version: "0.1.0"
author: Mark (unsupportedpastels), Hermes Agent
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    category: work
    tags: [texture, materials, contrast]
    related_skills: [studio-world, studio-prop, studio-playtest]
---

# Paint a surface

Paint a surface that supports the rules. Keep the object legible before
adding wear, texture detail or a paid pass.

## When to Use

Use when a prop blends into the background, when indicators need separate
states or when a model needs texture work. Don't change gameplay collision.

## Procedure

1. Inspect the target and one nearby reference from the project with `read_file`
   or a permitted local preview. Note lighting, projected size, texture limits,
   UV layout if any and the specific distinction a player must see.
2. Make a local three-swatch test: base, rim and state mark. For a dark harbor,
   try ink `#071e27`, brass `#ffcc76` and foam `#8fe4cc`. Pair each state with a
   different shape: hollow bell, bright clapper, check. Reserve the brightest
   value for what the player can act on now.
3. Apply swatches to a copy with `patch` or save a new SVG tile with `write_file`.
   For repeatable patterns match opposite edges, then view a 3×3 tiling. Keep
   a clean silhouette at the smallest size. For pixel art check sampling and
   atlas gutters before changing the painting.
4. For 3D inspect the importer first. Keep base color in its expected color space
   and roughness, metallic and normal data in the expected data channels. Note
   normal orientation and channel packing explicitly. Compare one matte and one
   glossy test in identical lighting. Never assume UVs survived remeshing.
5. If a connected texture pass is requested, load Meshy's `meshy-3d` skill and
   inspect its available tools. Use its texturing workflow only after approval
   for the named model, prompt and credits. Don't regenerate geometry to fix
   color. Keep the untextured mesh and local fallback until import is verified.

## Pitfalls

A baked highlight can suggest a false light direction. Close-up detail becomes
noise in motion. Don't bake a gameplay indicator permanently into a reusable
wall texture. Never assert a texture was applied from a prompt alone.

## Verification

Compare before and after at actual size, in grayscale and in a shadow or dim
scene. Show a seam or state transition at high magnification if relevant. Return
the material file, palette or map-to-slot table, unchanged source path and what
the player can now distinguish. Say if engine lighting couldn't be tested.
