---
name: studio-score
description: "Write a motif that loops and changes with the stakes."
version: "0.1.0"
author: Mark (unsupportedpastels), Hermes Agent
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    category: work
    tags: [music, cues, loops]
    related_skills: [studio-world, studio-foley, studio-playtest]
---

# Score the level

Compose for the amount of time the player actually spends in a scene. Leave
space for the sounds that tell them what just changed.

## When to Use

Use for a theme, loop or transition. If effects are requested too, build one
shared audition with `studio-foley` rather than asking about the scene again.

## Prerequisites

The included local sound desk uses browser audio and generates PCM samples
without a network call. ElevenLabs Music is optional and requires a paid plan
and a key with Music permission. Don't ask for secrets or configure an account.

## Procedure

1. Ask with `clarify` only if the scene is missing. “What is the player doing?”
   might offer exploring, racing the tide or returning home. Mark the entry,
   average stay if known, event to leave room for, exit and whether play pauses.
2. Choose a short original motif. Vary a rest, register or bass note to signal
   pressure instead of simply making the music louder. Set tempo, beats per bar,
   bar count and loop boundary. Seconds = bars × beats per bar × 60 / BPM.
   For four bars of 4/4 at 120 BPM that gives eight seconds. Keep the final beat
   compatible with the opening chord. Don't copy an existing score or artist.
3. Get `skill_view(name="studio-score", file_path="assets/sound-desk.html")`.
   Use `write_file` to save its complete HTML in a fresh project file. It has a
   looping bed, a landing cue and a bell reward, each downloadable as WAV.
   Adapt the note arrays, rhythm, labels and cues with `patch` on the copy to fit
   this scene. Keep frequencies below half the sample rate, attacks short but
   nonzero and the final release within the loop. Show the saved audition path.
4. Open locally, start the bed with a gesture, trigger both cues and stop. For
   integration start one music voice on scene entry, avoid stacking on retries,
   respect mute and stop on exit. Save exports in the user's chosen new location;
   don't assume a browser download reached the project directory.
5. If the user wants ElevenLabs Music, consult the plugin's bundled music skill
   for prompting and composition plans. Check live schemas, including
   `elevenlabs_music_compose` for a direct composition or
   `elevenlabs_music_job` for an existing background job. The catalog describes
   3 seconds to 10 minutes. Specify instrumental intent, duration, loop point,
   instruments and space for cues. Get approval for the exact prompt, files,
   retention implications and length-based charge before sending. Use one take;
   edits, stems and extensions aren't automatic. Don't claim a job is a track.

## Pitfalls

A generator's duration doesn't guarantee a musical seam. Compressed audio may
add padding. Check the imported loop in the actual engine. A waveform test can't
establish whether a cue sounds pleasant or whether licensing covers a release.

## Verification

Confirm the file decodes and has the intended sample count, channels and length.
Check for clipping, a seam discontinuity and overlapping voices. Audition two
wraps with effects when possible; distinguish numerical checks from listening.
Return paths, tempo, loop bounds, trigger and mute instructions, and any unknowns.
