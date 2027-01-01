---
name: studio-motion
description: "Time a pose, contact and recovery to player input."
version: "0.1.0"
author: Mark (unsupportedpastels), Hermes Agent
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    category: work
    tags: [animation, timing, feedback]
    related_skills: [studio-character, studio-prop, studio-foley]
---

# Animate an action

Animate a single action from intent through recovery. Keep the game state and
the pose aligned even if the player interrupts or skips the animation.

## When to Use

Use for unclear timing, an unresponsive interaction, an idle loop or a rigged
character action. Establish a working static version before adding movement.

## Procedure

1. Locate the event, anchor and authoritative state transition with `search_files`
   and `read_file`. Ask which instant matters if unclear. Is a bell collected on
   press or on landing? Mark that instant once in the action timeline. Never use
   an arbitrary animation callback as a second source of score or inventory.
2. Block three poses. For a bell that rings on landing: strike at 0 ms with a
   bright clapper, swing to 12° at 70 ms, settle through −5° at 160 ms and rest
   at 260 ms. Pivot at the loop, not the sprite center. Trigger the tone on the
   strike. For a jump with travel, anchor impact to the real landing instead.
3. Make a local test in a separate scene or `patch` an approved copy. Use the
   engine's animation curves, a sprite strip or CSS keyframes tied to the event.
   Use elapsed time, not frame counts. A reduced-motion setting or
   `prefers-reduced-motion` should give a stable check mark immediately.
4. Define interruptions: what happens on repeat, pause, undo, reset and scene
   exit? Clear stale tracks, timers and listeners. Avoid locking player controls
   during decoration. For a loop compare first and last pose, root orientation
   and velocity; don't hold a duplicate endpoint for an extra frame.
5. For a 3D rig, confirm scale, rest pose, skeleton, root motion policy and clip
   format. If Meshy is requested and available, consult `meshy-3d` for current
   rigging and animation support. Confirm eligibility before proposing a job.
   Get separate approval for cost and upload at each paid stage. Preserve the
   original mesh. Test a single clip before preparing a set.

## Pitfalls

An animated preview doesn't prove retargeting. A visual bob shouldn't move the
collision shape. Never rely on animation completion for recovery when reduced
motion disables it. Avoid rapid flashes and involuntary camera motion.

## Verification

Return the clip or changed file and a small timeline (event, time, pose, sound).
Replay normal, double input, mid-action reset and reduced motion. Count state
changes and cues; each authorized event fires once. Check planted feet, root
drift and imported duration on real rigs. Label storyboard-only work as such.
