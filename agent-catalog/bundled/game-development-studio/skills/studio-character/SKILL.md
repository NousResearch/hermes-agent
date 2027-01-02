---
name: studio-character
description: "Give a player or rival a readable silhouette and role."
version: "0.1.0"
author: Mark (unsupportedpastels), Hermes Agent
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    category: work
    tags: [character, readability, sprites]
    related_skills: [studio-brief, studio-motion, studio-prop]
---

# Design a character

Give a character one job the player can read at gameplay size. Make the
silhouette and the rules agree before detailing a face or writing dialogue.

## When to Use

Use for a playable figure, helper, rival or creature. For an inanimate pickup
use `studio-prop`. Stay with original designs or material supplied for adaptation.

## Procedure

1. Read the scene framing and controls. Identify who moves the figure, what the
   player should predict and the smallest size it will occupy. Pick one anchor
   (feet, center, keel) and a facing convention. If the brief is open, ask with
   `clarify` whether this character guides, competes or responds to the player.
2. Draw two silhouettes with different weight distributions, not two recolors.
   For example, a ferry guide could be a low folded-paper heron with one long
   bill pointing to the next stop, or a tall reed spirit that bends toward it.
   Show both as solid shapes against the actual background before choosing.
3. Make one usable local sprite sheet or vector with `write_file` in a new file.
   Use a shared frame box and pivot. For a three-cell 32 px strip, centers are
   at x = 16, 48 and 80, common baseline y = 28. Leave transparent margins for
   outline and lean. Use simple paths without external images, scripts or links.
4. Define three distinct states: neutral, tell and completion. Name the event
   that enters and clears each. For the guide, keep the bill level at rest,
   point when a route opens and fold on departure. A cancelled move returns to
   neutral. Keep collision tied to the body, not the pointing tip.
5. Preview at native size beside a prop and a rival. Use a contrasting negative
   space or change the contour if they merge. For 3D supply front, side, height,
   pivot and joint notes to `studio-prop`; don't order a model for a sprite task.

## Pitfalls

A portrait doesn't prove gameplay readability. Mirroring text or an asymmetric
marker changes its meaning. A dramatic lean that shifts the feet makes a
stationary actor slide. Don't treat a concept drawing as a rig or a license.

## Verification

Hand off a real file, frame order, dimensions, pivot, trigger table and one
example transition. Compare a still, monochrome view and active pose at target
size. Check facing from both sides and that the hit area stays put on reset.
If the engine isn't available label the result as an art preview, not an import.
