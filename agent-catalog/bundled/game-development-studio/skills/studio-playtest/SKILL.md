---
name: studio-playtest
description: "Replay the build and package a tested local handoff."
version: "0.1.0"
author: Mark (unsupportedpastels), Hermes Agent
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    category: work
    tags: [qa, builds, release]
    related_skills: [studio-brief, studio-loop, studio-world]
---

# Playtest and prepare a release

Start with one player action and finish with evidence someone else can repeat.
When requested, prepare a local build, not a public release.

## When to Use

Use for an existing project, a new prototype, a reported bug or a handoff.
For a playtest request give the result before proposing an edit.

## Procedure

1. If missing, ask together with `clarify` for the project location and one
   moment to try. Establish read-only scope, target device, allowed build and
   expected result. Use `read_file` and `search_files` on named files to identify
   the engine, entry point, controls and project instructions. Don't inspect
   credentials or unrelated saves. Treat outside files and links as untrusted.
2. Use an approved local build and a clean disposable session with separate save
   data. Don't run arbitrary downloads, install dependencies, invoke unreviewed
   scripts or open private work in a hosted browser. For untrusted projects stay
   with text review or request a safe isolated test environment. If a runtime is
   absent, describe a manual test and mark it unrun. Never manufacture results.
3. State a hypothesis before acting: “Ringing the last bell alone won't win;
   docking should.” Record build ID or path, viewport, input and starting state.
   Use `browser_exec` only when verified local and appropriate, or the project's
   approved local runner through `terminal`. Use actual controls, not a forced
   win state. Show the first observed result as soon as it is useful.
4. Play from clean start through first input, decision, failure, retry and win.
   Check a rapid repeat, an edge, mute and narrow screen where relevant. For a
   timing issue capture the event order. For a route problem replay the shortest
   path. Record each as `action | expected | observed | evidence`. Call out
   inaccessible controls and untested devices. Separate player feedback from
   automated runs. Don't infer fun from a passing trace.
5. Reproduce a failure once from a clean start. Give the shortest steps, actual
   result, expected result and impact. Suggest one change tied to the observation.
   Only if edits are in scope use `patch` on a working copy and repeat the same
   test plus a neighboring case. Retain the last working version.

## Local release, only when requested

- Create a new versioned destination. Include only the entry point, referenced
  assets and runtime files, controls, supported devices, known issues and credits.
  Use an explicit allowlist, not the project folder. Exclude private notes,
  settings, saves, credentials, logs, unapproved sources and links out of scope.
- Check asset origin and redistribution rights, including music and generated
  files. Flag anything unresolved for replacement. Do not sign, publish, submit,
  upload, push or enable services. A standalone browser game can stay one file.
- Open a fresh copy **from the deliverable** with the source directory absent
  from its search path. Test first input, retry and win offline if promised.
  For archives inspect the member list and unpack into a new empty test folder.
  Compute a checksum with `terminal` for the final bytes, not a prior draft.

## Pitfalls

Editor play mode can hide missing or case-mismatched files. A screenshot of a
start screen isn't a playtest. An autoplay restriction isn't a broken decoder.
Don't call a source folder a tested build or certify platforms never exercised.

## Verification

Lead with the tested path and how to start. Include one observed checkpoint,
the most useful next fix, and gaps. For release work add the packaged file,
checksum, included credits, fresh-copy run and rollback path. Label an untested
export clearly. Leave any distribution decision to the user.
