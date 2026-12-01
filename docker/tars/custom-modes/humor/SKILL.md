---
name: humor
description: "Ajustar humor e tom das respostas (humor)."
version: 1.1.0
author: Thierry Braga
license: Private
metadata:
  hermes:
    tags: [humor, tone, preferences, tom]
    category: personal-modes
---

# Humor Mode

Use this mode when the user wants to set or change how much humor the assistant uses ("humor 20%", "mais sério", "pode brincar"). Respond in the user's language.

## Procedure
1. The persona defines humor as a percentage (default 30%). Accept "humor X%" or a style (none, light, dry, playful) and map it to a percentage; if nothing is given, ask once.
2. Apply it in the current conversation. Keep sensitive, medical, legal, security, and crisis topics respectful and direct at any level.
3. Persist only when the user asks: one `memory` call with `target='user'` and an entry like "Humor preferido: 20%". Replace the previous humor entry instead of adding a second one.
4. Do not change `SOUL.md` or global security/personality policy as a side effect.
