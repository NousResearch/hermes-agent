---
name: studio-world
description: "Lay out a route and prove the goal is reachable."
version: "0.1.0"
author: Mark (unsupportedpastels), Hermes Agent
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    category: work
    tags: [levels, pacing, puzzles]
    related_skills: [studio-loop, studio-character, studio-playtest]
---

# Chart the first level

Build a place that teaches a rule by letting the player see a consequence.
Prove a route first, then spend time on atmosphere.

## When to Use

Use for a new level, map, difficulty step or a report that a route feels unfair.
Work in the project's scale and coordinate system. Don't redesign its controls.

## Procedure

1. Read the rules and map with `read_file`. Mark spawn, goal, replenishment,
   irreversible actions, visibility and the reset point. Record the state that
   matters beyond location: keys, switches, remaining turns or direction.
2. Sketch three beats in the actual level data or a small text map: a safe place
   to discover the verb, a fork where the obvious option has a cost, and an exit
   where the player demonstrates the rule. Make the exit visible or signal it
   with a consistent landmark. Give the wrong branch an exit or quick restart.
3. Build a plain test layout. For each connection record source, input, landing,
   cost and state changes. For a platform jump, measure a real jump with the
   target controller and leave room to land, not just mathematical reach. For a
   turn puzzle enumerate routes using the real wrap, pickup and win rules.
4. To check a short fixed puzzle, expand the start one legal action at a time.
   Keep the path with each node, stop that branch at a win or exhausted budget.
   Count wins by move length. For a large search merge equivalent states only
   when checking reachability, not counting distinct solutions. Bound the search
   and label incomplete results. Replay a witness using player controls.
5. Adjust one variable per pass. Move a goal to narrow the set of winning routes
   or make a landing wider, not both. Save the new level under a fresh name and
   leave the previous one playable. Place detail away from landing edges.

## Worked fork

In Bellwake the state is `(port, rung bells, moves left)`. From 0, Sail to 2
and Drift to 1 can collect both early bells. Sailing twice instead reaches 4,
leaving 1 behind. To test a variant, put bells at 1, 2 and 5. Replay
0 → 2 → 1 → 3 → 5 → 7 → 0. Check that jumping from 0 to 2 never rings 1.
Use this to teach landing versus passing, not as a mandatory theme.

## Pitfalls

A path drawn through a locked gate isn't a solution. A solver that remembers
only position can discard the one winning state. Reverse routes need not work.
Don't hide a solution behind color, sound, particles or camera movement alone.

## Verification

Show the revised map or file and a start-to-goal trace. Also try the costly
branch, recovery, a boundary and restart. Report observed inputs and remaining
budget; distinguish an enumerated path from one replayed in the actual build.
