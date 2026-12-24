---
title: "Godot Game Development — Build and test Godot games MVP-first with headless tests"
sidebar_label: "Godot Game Development"
description: "Build and test Godot games MVP-first with headless tests"
---

<!-- This page is auto-generated from the skill's SKILL.md by apps/docs/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. -->

# Godot Game Development

Build and test Godot games MVP-first with headless tests.

## Skill metadata

| | |
|---|---|
| Source | Optional — install with `hermes skills install official/gaming/godot-game-development` |
| Path | `optional-skills/gaming/godot-game-development` |
| Version | `1.0.0` |
| Author | 123mikeyd |
| License | MIT |
| Platforms | windows, linux, macos |
| Tags | `godot`, `game-development`, `gdscript`, `testing`, `2.5d`, `mvp` |
| Related skills | [`test-driven-development`](../../bundled/software-development/software-development-test-driven-development.md) |

## Reference: full SKILL.md

:::info
The following is the complete skill definition that Hermes loads when this skill is triggered. This is what the agent sees as instructions when the skill is active.
:::

# Godot Game Development

Build and test Godot games by shipping a playable vertical slice first, then
integrating real assets. It emphasizes deterministic RED–GREEN headless tests
for rules, a separate human-play gate for feel, and careful import/export
practices that preserve source assets. It is not a general 3D-modelling or art
skill — use it for the Godot project side.

## When to Use

Building or testing a Godot game, porting one to browser export, adding a
playable first loop, or diagnosing why an imported character/level misbehaves.

## Prerequisites

- The Godot console binary, verified with `godot --version` (Windows: keep the
  editor + console executable together in one versioned tool dir).
- `ffmpeg`/`ffprobe` for recording and verifying visual playback.

## Core rules

- **Build the playable rule set before importing expensive hero assets.** Use
  unmistakable placeholders until movement, attacks, damage, camera, UI,
  respawn, and win conditions pass; animation must not conceal broken mechanics.
- **Work MVP-first, then integrate.** Prove one complete playable loop before
  expanding. For an existing authored environment, integrate the preserved
  rooms/props rather than replacing them with more placeholders.
- **Separate deterministic rules from engine callbacks.** Put damage, knockback,
  stocks, cooldowns, and other calculable state in small testable scripts; let
  scene nodes handle input, physics, visuals, and audio.
- **Treat headless success and live play as different gates.** Automated tests
  prove rules and scene construction; the real game window proves framing,
  labels, controls, contrast, effect scale, and playability.
- **Preserve source assets.** Export characters from protected source copies,
  import derivatives into the Godot project, and never modify the approved
  master to fix an engine-side staging problem.
- **Original or licensed assets for public builds**; franchise material stays
  private-prototype only.

## Procedure

1. **Inspect the exact project before creating.** Honor design-review gates.
   Create a dedicated project only when none exists.
2. **Verify the engine executable** (`--version`) before creating files.
3. **Define a vertical slice**: actors, arena, movement plane, controls,
   attacks, damage/health model, loss condition, restart, visible HUD. Defer
   real character imports until this slice runs.
4. **Drive deterministic behavior with RED–GREEN tests.** Write one failing
   `SceneTree` runner test, require a real nonzero exit for the missing
   behavior, implement the smallest rule, rerun.
5. **Construct the runtime scene.** Keep collision geometry, visible geometry,
   gameplay scripts, and presentation nodes separately named.
6. **For a 2.5D fighter, constrain deliberately.** Use `CharacterBody3D`
   fighters and 3D stages, but force the fighter depth coordinate to the combat
   plane after movement. Implement horizontal movement, gravity,
   jump/double-jump, attacks, shielding/dodge, blast zones, stocks, respawn,
   winner state, and restart before advanced combat.
7. **Make controls visible in-game.** Show controls, damage/percent, stocks, and
   restart instruction in the first playable.
8. **Verify tests, bounded headless smoke, exit codes, engine errors, and the
   live viewport.**
9. **Import approved characters only after gameplay approval.** One
   authoritative mesh/armature and tested Actions per character, map clips to a
   small state machine, preserve root-motion intent, and keep hitboxes
   independent from decorative mesh detail.
10. **Prove the asset contract test-first.** Derive assertions from each
    character's actual presentation (expected GLB, textures, skeleton/clips or
    static mesh). Write a failing import test first, then the presentation
    state-to-clip mapping.
11. **Deliver a ready-to-start playtest.** Launch the current project without
    editing moves; use `--path PROJECT --script res://tools/LAUNCHER.gd`, not
    `--editor`. Leave the game at setup, and don't leave bots attacking an
    unattended player.

## 2.5D platform-fighter first playable

Start with one main platform and two or three elevated platforms; two local
fighters with distinct placeholder silhouettes; horizontal movement, jump,
double-jump, light attack, special attack, and shield; percentage damage and
knockback that scales with damage; three stocks, blast zones, respawn, winner
message, and restart; a fixed readable 3D camera and a simple original backdrop.
Only then add ledge grabs, directional attacks, hit pause, DI, animation cancel
windows, CPU behavior, items, stage hazards, character selection, or networking.

## Pitfalls (Godot-specific)

- **Never trust a runner that prints PASS after a `SCRIPT ERROR`.** Make the
  runner own `quit(1)` paths; Godot can log an error while a later
  unconditional success exit returns zero.
- **Keep derivative `.blend` review files outside the project** (or in a
  directory with `.gdignore`), not merely outside `assets/`; Godot recursively
  imports `tools/` too, and an unset Blender executable can block the batch.
- **Validate imported root travel in world coordinates.**
  `Skeleton3D.get_bone_global_pose()` is skeleton-relative, not scene-world.
  Multiply by `skeleton.global_transform` before asserting world anchoring.
- **Preserve an approved GLB mesh exactly when extending its animation
  library**: append only animation-referenced accessors/bufferViews and remap
  channels by verified node identity. Serialize changes to the same GLB through
  one writer, basing each merge on the latest verified asset.
- **Diagnose a frozen imported clip across the animation transition before
  changing export**: `AnimationPlayer.seek()` alone does not advance a pending
  crossfade's weights. Prove free-running motion with `advance()` or real
  process frames.
- **Don't rely on the editor `class_name` cache in headless runners**; preload
  script dependencies explicitly.
- **Don't query instance methods on a script resource**; instantiate the script
  and call `instance.has_method(...)`.
- **Don't call a missing method merely to demonstrate RED**; guard it first and
  record a failure, or the runtime error can abort only that function while the
  runner continues.
- **Don't validate a runtime-built scene immediately after attaching it**; wait
  one process frame so `_ready()` can create children and group memberships.
- **Don't use a successful headless launch as visual approval**; dark materials,
  clipped HUD, tiny fighters, and unreadable controls stay invisible to
  structural tests.
- **Reassert FPS after every import.** Importers can reset the scene frame rate;
  set it again and verify the final file matches the encoder rate.
- **Renderer-only characters have a different contract** than skeletal ones; a
  `Skeleton3D` is not required from every roster member.
- **When reusing a ground animation for a visual-only aerial attack**, inspect
  both hit clocks; do not let the aerial inherit ground windup/cooldown.

## Verification

- Tests pass with a real nonzero-exit RED phase for each behavior.
- A bounded headless smoke run passes and the project exits cleanly.
- The live game window shows controls, framing, and readable effects.
- Exported/imported assets match the source manifest (durations, node identity,
  materials).
