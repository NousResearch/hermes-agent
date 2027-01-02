---
name: studio-foley
description: "Make distinct cues for actions, warnings and rewards."
version: "0.1.0"
author: Mark (unsupportedpastels), Hermes Agent
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    category: work
    tags: [sound, events, mix]
    related_skills: [studio-motion, studio-score, studio-playtest]
---

# Give actions a sound

Make events distinguishable in play. Start with the two cues that carry the
most information and give each a visual equivalent.

## When to Use

Use for feedback, warnings, pickups, movement and ambience. A looping backing
track belongs to `studio-score`. Don't make an account a condition of a preview.

## Prerequisites

Reuse the local desk from `studio-score` or the project's own audio system.
ElevenLabs Sound Effects is optional. Its key needs Sound Effects permission;
every generation is paid. Never request credentials in chat.

## Procedure

1. Trace the gameplay event, not the button press. Write a cue sheet with
   event, character, duration, retrigger policy, priority and visible equivalent.
   For a ferry: a low wooden knock on landing, once per move, port highlighted;
   a brighter rising pair on the **first** bell visit, replacing the knock,
   check mark shown. On undo restore eligibility without replaying the reward.
2. Start local. Reuse the already saved audition or use
   `skill_view(name="studio-score", file_path="assets/sound-desk.html")` and
   `write_file` a fresh copy. Adapt both cue envelopes and pitches to the actual
   scene. Shorten the release for rapid inputs. Keep room for the motif and test
   each cue alone, then over the loudest bar. Hand off the playable file or
   exported WAVs, not just adjectives for a future recording.
3. In an approved project copy, bind to the resolved event once. Cap concurrent
   voices, stop old instances on scene changes and avoid queuing a burst during
   pause. For variants vary material or pitch slightly without changing the
   warning interval. Give the player a working mute control.
4. If requested, use the ElevenLabs Sound Effects plugin's sound-design skill
   for prompting and its local finishing workflow where available. Check the
   `elevenlabs_sound_effect` schema. The catalog supports 0.5–30 seconds and
   optional looping. Specify material, action, perspective, tail and exclusions.
   For example: “Single hollow cedar tap, close, dry, soft room decay, no voices
   or music.” Obtain approval for the prompt, length and charge **per call**.
   For a shorter event trim a copy locally; don't buy a batch for variations.

## Pitfalls

Normalizing every file to the same peak doesn't give equal perceived loudness.
An effect tied to rendering may fire every frame. A decorative sound shouldn't
mask a warning. A clean trim can still click at the loop seam. Retain masters.

## Verification

Replay success, repeat, cancellation and mute. Note which cue fired and the
visible fallback. Check the actual files for silence, clipping and excess lead-in;
listen at low volume if possible. Deliver cue paths, trigger table, formats,
known mix limitations and any integration still needed. Don't claim to have
heard audio from a chart or a successful download alone.
