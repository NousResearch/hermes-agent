---
title: "Image To Video Production — Animate still images into short coherent video"
sidebar_label: "Image To Video Production"
description: "Animate still images into short coherent video"
---

<!-- This page is auto-generated from the skill's SKILL.md by apps/docs/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. -->

# Image To Video Production

Animate still images into short coherent video.

## Skill metadata

| | |
|---|---|
| Source | Optional — install with `hermes skills install official/creative/image-to-video-production` |
| Path | `optional-skills/creative/image-to-video-production` |
| Version | `1.0.0` |
| Author | 123mikeyd |
| License | MIT |
| Platforms | windows, macos, linux |
| Tags | `image-to-video`, `video-generation`, `prompting`, `continuity`, `animation` |
| Related skills | [`web-to-video`](../../optional/media/media-web-to-video.md) |

## Reference: full SKILL.md

:::info
The following is the complete skill definition that Hermes loads when this skill is triggered. This is what the agent sees as instructions when the skill is active.
:::

# Image-to-Video Production

Turn an existing illustration or photograph into a short, coherent video while
preserving the source composition, character identity, props, and visual
style. It covers inspecting the source frame, writing a generation prompt that
preserves continuity, verifying the delivered clip, and preparing longer edits.

## When to Use

The user supplies a still image and wants it animated, asks for an
image-to-video prompt, requests a revision with changed action or props, or
delegates the creative direction for a short clip.

## Prerequisites

Playback review needs a way to inspect the delivered frames (contact sheet +
full-motion playback). Verify the model and provider actually used against the
one that was requested; a named catalog option is not proof of native
resolution or audio support.

## Core workflow

1. **Inspect the opening frame and its source.** Use vision to inventory
   subjects left-to-right, held props, hands, vehicles, readable text, and the
   environment. Run a mechanical-contact gate before animation: every
   action-critical board, tool, foot, wheel, joint, contact shadow, and ground
   plane must be complete and unambiguous in frame zero — video generation
   amplifies a defect rather than inventing the hidden mechanism.
2. **Choose one readable story beat per clip.** Treat a coordinated gesture as
   one beat and keep it in one continuous take rather than splitting it at a
   pause. Favor a setup, one action, and one punchline over several competing
   events. Split a compound sequence into approved short beats and use each
   approved ending plate as the next clip's literal opening frame.
3. **Keep the camera physically clear.** State whether it tracks, moves ahead,
   pushes in, or stays locked. Distinguish camera orbit, camera roll, subject
   rotation, and flat-image rotation instead of saying only "rotate".
4. **Preserve anchors.** Name every important character and distinguishing
   feature. Require stable faces, hands, clothing, prop ownership, composition,
   existing typography, and art style. For a source with baked-in lettering,
   keep the camera locked, generate restrained motion, then composite the exact
   source typography and graphic regions back over the frames with a feathered
   mask — video models regenerate lettering each frame and it wobbles/mutates.
5. **Animate in layers.** Assign primary action, secondary motion, environment
   motion, and reactions to separate layers. Keep crisp cursors, click states,
   grabbed objects, and other exact mechanical contacts in deterministic 2.5D/3D
   animation or compositing; use generation only for organic shimmer,
   transformation, atmosphere, and living motion.
6. **Specify audio deliberately.** Separate ambience, effects, music, dialogue,
   and subtitles; say so if no speech is wanted. Treat an opening silent hold as
   an explicit beat before the first word.
7. **Focused negative prompt** when supported: duplicates, missing characters,
   anatomy errors, fused vehicles, altered text, unwanted style changes, scene
   cuts, and any source prop that must disappear.
8. **Generate, download, verify non-empty output, and deliver the file.** Name
   the model actually used. Verify returned duration against requested duration.
   Inspect both sampled frames and full motion — contact sheets catch gross
   continuity changes, while motion review catches floating contact, shimmer,
   synthetic zoom, and loop seams. Treat visual review as insufficient to
   confirm dialogue intelligibility unless playback includes audio.

## Prompt structure

Write plain prose in this order:

1. Preserve the opening image and style.
2. Identify every principal subject and fixed anchor.
3. Define one continuous shot or explicit cuts.
4. Describe body/vehicle motion and environmental motion.
5. Describe the central action and its direction in screen/camera space.
6. Describe bystander reactions.
7. Give the final comic, emotional, or cinematic beat.
8. Add continuity constraints, audio layers, and exclusions.

## Source-image and provider handling

- Prefer a route that accepts the local image directly. If the tool only accepts
  public HTTPS media, use a verified upload that returns a reachable URL before
  submitting; treat temporary URLs as non-durable.
- Preflight hosted cost with the exact duration, resolution, audio, and variant
  count, and check the available balance before proposing a paid render. A
  "4K" catalog option does not prove native rather than upscaled output.
- If the requested/default provider is unavailable but not required by name,
  use another enabled backend and disclose the actual model on delivery.
- If a major object must be corrected, edit the still first and use the
  approved result as frame zero — asking the model to replace a prominent
  source-frame object is unreliable because frame zero is visually anchored,
  unless the user explicitly asked to transform it during motion.

## Cause-before-reaction staging

Make the trigger visibly precede the reaction: pose, then cue, then response.
For an upright threat that must remain standing, specify planted feet, stable
hip/shoulder height, and head/eye-only reaction after the cue. A premature
crouch, flinch, or fall changes the story's cause and effect.

## Verification checklist

- Input image was analyzed before prompting.
- Exact subject/vehicle count appears in the prompt.
- Camera direction and target location are unambiguous.
- Typography is composited back (preserve) or removed from an approved plate.
- Hands and held props have clear ownership.
- One primary action and one ending beat are readable.
- Audio intent is explicit.
- Output was actually downloaded and verified before delivery.
