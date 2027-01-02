---
name: studio-prop
description: "Build a prop at game scale and test its fit."
version: "0.1.0"
author: Mark (unsupportedpastels), Hermes Agent
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    category: work
    tags: [assets, models, scale]
    related_skills: [studio-character, studio-material, studio-motion]
---

# Make a game asset

Make one usable object before planning a collection. A local silhouette tests
scale and function without needing a generation service.

## When to Use

Use for a pickup, landmark, modular piece or first 3D blockout. Respect the
project's actual import formats. Don't assume a 3D plugin is needed.

## Prerequisites

Use `read_file` for the target scene or ask with `clarify` what the item does
and how large it appears. Default to a transparent 64 px SVG for a flat icon.
Meshy is optional. Its own `meshy-3d` skill and currently exposed tools govern
any connected work. It requires a key and Node.js 18+; first start downloads its
server. Leave that setup to the user through the normal plugin flow.

## Procedure

1. Fix a short contract: name, units, bounds, facing, pivot, interaction radius,
   foreground/background contrast and destination. Match one neighboring object.
   If there is no scene, state an assumption and make a standalone preview.
2. With `write_file`, create a fresh source file. For a pickup simplify to one
   outer contour, one cutout and one bright edge. Use a `viewBox`, explicit size,
   transparent outside and no external resources. For a bell, adapt the original
   `skill_view(name="studio-prop", file_path="assets/tide-bell.svg")`.
   Preserve a visible clapper when reduced. Don't hand a bell to someone asking
   for a tree: draw the requested outline and check it at size.
3. For a 3D request start with local primitives in the target scene or a small
   text OBJ with explicit vertex and face rows. Set base center to the origin,
   state up axis and real height. Use consistent outward face winding. Check
   referenced vertex indices, missing faces and scale before calling it a mesh.
   Keep collision simple and separate from decorative geometry.
4. Display a native-size preview in context. If the project is read-only make a
   separate mock scene. Show the object, dimensions and one meaningful choice,
   such as a wider rim versus a taller silhouette. Keep the blockout usable.
5. Only on request and explicit per-job approval for the cost and named inputs,
   load `meshy-3d` and follow its generation and review workflow. Check real
   tool availability; don't invent an MCP method. Use a single object description
   with material boundaries, pivot intent and views, not a whole scene. A draft,
   texture, remesh, rig and animation are separate decisions. Stop after the
   approved stage. Keep the job reference for status instead of resubmitting.

## Pitfalls

A download card isn't proof of successful import. An OBJ alone won't embed a
material. Never upload an entire project, include unrelated files or auto-replace
a working asset. Don't assume a provider's usage terms cover redistribution.

## Verification

Reopen the local artifact from its final path. Check target size and a smaller
crop on light and dark backgrounds, pivot, silhouette and boundaries. For a mesh
compare measured dimensions and face count to the agreed budget and try an
import when available. Report what was checked, what remains and how to swap back.
