---
name: studio-loop
description: "Make a browser game with a goal, feedback and retry."
version: "0.1.0"
author: Mark (unsupportedpastels), Hermes Agent
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    category: work
    tags: [prototype, browser, mechanics]
    related_skills: [studio-brief, studio-world, studio-playtest]
---

# Build a playable loop

Make the smallest game that can be started, understood, lost and played again.
Use the supplied original game for a quick start, not as a requirement for every idea.

## When to Use

Use for a new playable prototype or a focused change to its rules. An existing
project keeps its own engine and workflow. For a test-only request don't edit it.

## Prerequisites

The default build is one local HTML file with inline SVG, CSS and JavaScript.
No package manager, API key, server, fonts, downloads or paid tools. Sound is
optional and starts off. Use a normal browser, not a script-free file preview.

## Procedure

1. Use the chosen brief. For an undecided player or a request for a quick game,
   start with Bellwake. Get the complete source via
   `skill_view(name="studio-loop", file_path="assets/bellwake.html")`. Use
   `write_file` to put just its HTML in a new `index.html` in a fresh project
   folder, never inside the skill. If the same local filesystem is available,
   an exclusive-create copy from the returned skill directory also works.
   If writing isn't possible give the complete source in chat, not a dead path.
2. Make the choice matter. Keep Copper Shoals first for exploration. For a tight
   puzzle move Last Light to the front of `charts`. For a surprise, try a new
   named chart with bells on 5, 7 and 8. Verify its route before keeping it.
   Change the **copy** with `patch`. Don't interpolate user strings into markup;
   store plain text as escaped data and display with `textContent`.
3. For a different premise, implement its actual rule instead. Keep a single
   authoritative state: start, valid inputs, transition, outcome, retry. Render
   instructions, goal and progress from it. Handle one press per action, prevent
   duplicate events, support tap without hover and keep buttons keyboard reachable.
   End input on a terminal state but leave retry reachable. Reset pending timers,
   controls and visuals. If time matters, pause on blur and offer a slower mode.
4. Show the saved path and first action once they're real. Exercise the delivered
   file with local browser tools where available. Read actual labels and status,
   not just internal variables. Fix and replay failures before the handoff.

## Bellwake smoke route

Start at 0 with six moves. Sail lands two stops clockwise, Drift one back, with
wraparound. Only landing rings a bell. The three default charts have these
winning paths (S = Sail, D = Drift); keep solutions out of the player hint:

- Copper Shoals: S S S S S D. Stops 2, 4, 6, 8, 1, 0.
- The Crooked Mile: S S D S S S. Stops 2, 4, 3, 5, 7, 0.
- Last Light: S D S S S S. Stops 2, 1, 3, 5, 7, 0.
- Optional new chart 5, 7, 8: D D D D S S. Stops 8, 7, 6, 5, 7, 0.

## Pitfalls

Check victory before exhaustion: docking on the last move counts. A repeated
visit doesn't ring twice. Undo must restore spent moves **and** bells. A disabled
sound device must not prevent a move. Hard-coded hints drift when rules change.

## Verification

Open the actual file offline. On the first default chart Sail once, see port 2
and two bells left, then Undo. Drift six times: expect Tide out. Try one more
move; the board must stay put. Restart, win, advance and complete the remaining
charts. Check arrows, pointer buttons, a narrow screen and sound off. For changed
rules rerun with new expected values. Give the openable file, controls, one
non-spoiling hint, results and any untested device or audio path.
