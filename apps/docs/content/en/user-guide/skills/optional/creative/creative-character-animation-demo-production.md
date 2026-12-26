---
title: "Character Animation Demo Production — Turn Blender Actions into VFX demo videos with QA"
sidebar_label: "Character Animation Demo Production"
description: "Turn Blender Actions into VFX demo videos with QA"
---

<!-- This page is auto-generated from the skill's SKILL.md by apps/docs/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. -->

# Character Animation Demo Production

Turn Blender Actions into VFX demo videos with QA.

## Skill metadata

| | |
|---|---|
| Source | Optional — install with `hermes skills install official/creative/character-animation-demo-production` |
| Path | `optional-skills/creative/character-animation-demo-production` |
| Version | `1.0.0` |
| Author | 123mikeyd |
| License | MIT |
| Platforms | windows, linux, macos |
| Tags | `blender`, `animation`, `nla`, `vfx`, `cinematic`, `ffmpeg`, `verification` |

## Reference: full SKILL.md

:::info
The following is the complete skill definition that Hermes loads when this skill is triggered. This is what the agent sees as instructions when the skill is active.
:::

# Character Animation Demo Production

Turn a rigged character's existing Blender Actions into a short, effects-heavy
demonstration or engine-facing animation test: Action sequencing, in-place
travel, bone-anchored VFX, iterative visual QA, lossless frame rendering, video
encoding, and honest verification. It complements broader Blender
scene-preparation skills and focuses on turning an animation library into a
reviewable video without modifying the source library.

## When to Use

A rigged character already has several Blender Actions and needs a demo reel,
motion preview, or VFX test rendered to video.

## Core rules

- **Read the scene before designing a showcase.** Inspect the untouched scene
  front and above, then isolated model sheets. Record spacing, scale, facing,
  depth, and supported/elevated relationships; adjust only explicitly
  authorized props.
- **Never build the cinematic inside the animation-library master.** Open the
  verified master and save a new versioned scene before adding NLA strips,
  cameras, lights, or effects.
- **Treat an unsaved live Blender scene as protected source.** Do not overwrite
  it. On Windows, check Blender's matching autosave file first; otherwise use
  File → Save Copy… into a new versioned file.
- **Audition imported clips on their original rig+mesh pairs before
  consolidation.** Render a labeled representative still from each pair; the
  source-pair contact sheet is the ground truth that clips are distinct and
  correctly bound.
- **Handle bare-armature batches as protected carriers.** If only one import has
  the mesh and the rest are armatures alone, do not duplicate the mesh across
  every rig. Preserve each native Action on its carrier, use reversible labels
  when source names are generic, and retarget/bake only selected clips.
- **Keep body motion and world travel separate.** Preserve skeletal Actions;
  parent the armature to a motion-root Empty and animate that root for travel.
  For consecutive traveling clips, accumulate each next path from the previous
  endpoint rather than resetting to world zero.
- **Anchor effects to evaluated bones, not guessed coordinates.** Sample the
  actual hand/staff bone in the final NLA pose and place charge, muzzle, or
  projectile from that world-space point.
- **A scale-zero VFX object does not disable its light.** Keyframe light energy
  to zero outside the effect's active beat.
- **Artist look approval precedes full video.** Render representative frames for
  approach, each attack, impact, and ending before the full sequence.

## Procedure

### 1. Protect and inspect the source

Confirm the source `.blend` is saved and open it in a separate background
Blender process. Inventory the authoritative mesh, armature, packed textures,
FPS, Action names, Action frame ranges, and skeleton scale. Confirm locomotion
is in-place by sampling the hips/root at the Action's start and end.

### 2. Build the Action sequence

1. Inventory imported objects before deleting anything; marketplace/mocap
   imports often create one armature+mesh pair per clip.
2. Render an audition still from each original pair with only that pair visible.
3. Verify skeleton compatibility (ordered bone names, hierarchy, rest matrices,
   bone directions, roll). Transfer an Action directly only when those pass;
   otherwise retarget and bake a target-specific derivative.
4. Deduplicate clips by *motion*, not names: evaluate each on the canonical rig
   and compare a deterministic pose signature.
5. Create a continuous baseline track spanning the scene. Put attack clips on a
   higher NLA track with `extrapolation='NOTHING'` so gaps reveal the baseline,
   not the rest pose.
6. Set `use_auto_blend = False`, then explicit `blend_in`/`blend_out`; read the
   strip values back after saving (changing auto-blend can zero explicit blends).
7. Trim imported Action lead-ins/out at the NLA strip's
   `action_frame_start`/`action_frame_end`, never destructively in the source.
8. Add a motion-root Empty, preserve the armature's world transform while
   parenting, and keyframe the Empty for travel (correct facing on Z rotation,
   never bones).
9. Verify travel direction and floor contact before rendering locomotion: a
   positive dot between a forward marker and root velocity, and nonnegative
   evaluated-mesh floor clearance. Correct facing with a 180° root Z rotation
   only across the locomotion beat.
10. For a travel-then-dance-in-place beat, play the traveling Action once, then
    repeat it while compensating only the evaluated hips X/Y on the root,
    preserving Z.

### 3. Create readable effects

- Keep negative space around the face; no accidental eye glow.
- Make projectile direction obvious: anticipation, hand-localized charge, short
  connector, leading projectile, trailing particles.
- Put defensive impacts entirely on the incoming side of the barrier.
- For a traveling ground shockwave, prefer an explosion-masked cut
  (impact → full-frame dust cover → low chase camera → lingering reveal).
- An expanding torus scaled as an object multiplies both major radius and tube
  thickness; animate major radius separately.

Measure the animated attachment point at the key release frame:

```python
scene.frame_set(frame)
pb = arm.pose.bones['RightHand']
hand_world = arm.matrix_world @ pb.matrix.translation
```

### 4. Review before full render

Render a small set of representative frames and check: the character is visible,
textured, upright, and facing the action; no T/bind-pose at clip boundaries;
projectile origin connects to the hand; barriers block on the incoming side;
occlusion of the face is only an approved story beat; props don't occlude the
lane; no always-on VFX lighting washes the scene.

### 5. Render and encode robustly

Prefer a numbered PNG sequence (recoverable, selective rerenders). Benchmark the
worst representative frame and disclose total frames and estimated time before a
long render. Encode with FFmpeg:

```bash
ffmpeg -y -framerate 24 -start_number 1 \
  -i 'frames/frame_%04d.png' \
  -c:v libx264 -preset slow -crf 18 -pix_fmt yuv420p \
  -movflags +faststart output.mp4
```

With a soundtrack, map the image sequence and audio stream explicitly, and do
NOT add `-shortest` reflexively — when audio is a fraction of a frame shorter it
can silently drop the final video frame. Omit it or pad/trim to the exact
duration, then require `ffprobe -count_frames` to match the rendered count.

### 6. Verify the actual deliverable

Count rendered frames; use `ffprobe` for codec/fps/duration/dimensions; build a
coverage sheet (every labeled section) and a boundary-pair sheet (frames
immediately before/after transitions); inspect adjacent frames for bind poses,
snaps, missing actors, penetration, face coverage, eye glow, and black frames.
Treat `ffprobe` as authoritative for stream facts — a semantic reviewer must not
override codec/raster/duration.

## Pitfalls

- **Matching bone names do not make a raw Action portable.** For a multi-rig
  test, compare ordered bone names *and* rest-space directions/rolls. If rest
  transforms differ, bake target-specific retargeted Actions.
- **Don't trust a clip labeled "loopable."** Sample every run frame and compare
  frame-to-frame pose deltas with the segment median; repeated spikes at cycle
  boundaries expose hidden discontinuities.
- **A direct last→first butt join is acceptable only with proven endpoint
  continuity.** Otherwise overlap strips on ascending tracks with short explicit
  blends (often 6–10 frames at 24 FPS).
- **Exclude hidden helper meshes from retarget grounding and camera bounds**
  (e.g. a hidden Icosphere can extend bounds below the feet and lift the
  character a metre).
- **Build contact BVHs from one consistent mesh topology.** Mixing
  modifier-reduced evaluated vertices with original polygon indices can crash
  `BVHTree.FromPolygons`; validate every polygon index against vertex count.
- **Keep animated custom-property controls floating-point at every key**
  (`float(value)` even at 0/1); Python ints can switch an ID property to
  discrete evaluation and snap a smooth motion.
- **Hemisphere-align baked quaternion keys before subframe QA** (negate a new
  key when its dot with the preceding key is negative) to avoid half-frame
  rotation spikes.
- **Batch dense FFmpeg `eq(n,frame)` contact-sheet selections** (~32 terms per
  call) to avoid expression-parser recursion/allocation limits.
- **A successful encode is not a visual pass**; validate transitions from the
  rendered frame sequence and inspect the delivered-size image independently.
- **Reassert FPS after every import** — importers can reset scene frame rate.

## Verification

- Source animation library untouched.
- Versioned cinematic `.blend` + MP4 delivered.
- Representative stills + transition contact sheets pass.
- Final MP4 metadata (codec/fps/duration/dimensions) verified with `ffprobe`.
