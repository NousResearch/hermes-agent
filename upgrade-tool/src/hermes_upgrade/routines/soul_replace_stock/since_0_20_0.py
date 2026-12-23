"""SOUL.md seed and comment-scaffold replacement, 0.20.0-0.20.6 (old default persona).

v2026.8.3 hermes_cli/default_soul.py:3-76 (DEFAULT_SOUL_MD, the two comment scaffolds,
_normalize_soul, is_legacy_template_soul). Readers of the result: the prompt builder loads
SOUL.md on every message at every later release (v1.0.2 agent/prompt_builder.py); 0.21.0 replaces
this seeded default with its own (since_0_21_0).
"""

from hermes_upgrade.passes.stock_persona_memory import State, Unwritable, decide, write

ROUTINE = "soul-replace-stock"
SINCE = "0.20.0"


# Original: needed exactly when the release's walk would write SOUL.md.
def pending(work: None, state: State) -> bool:
    return decide(state) is not None


# Changes in detail: see stock_persona_memory.decide; before 0.21.4 a failed write through a link
# raises out of the start, which stops this member.
# Copied from hermes-agent v2026.8.3 hermes_cli/config.py:840-857; changes: decision staged, links stop
def run(work: None, state: State) -> None:
    image = decide(state)
    if isinstance(image, Unwritable):
        state.stop("stock-persona", f"{image.reason}; the release's start fails writing through it.")
    if image is not None:
        write(state, image)
