"""SOUL.md seed and stock replacement, 0.21.0-1.0.2 (directness persona).

v2026.8.31 hermes_cli/default_soul.py:10-112: the comment scaffolds, the previous seeded default
and the ASCII `--` installer variant are all replaced by the new DEFAULT_SOUL_MD (the 0.21.1 and
0.21.3 refactors keep the values). From 0.21.4 a link that cannot be written through is replaced
by the release (v2026.9.21 hermes_cli/config.py:589-607); the tool does not replace it and reports
it instead. Readers: every later release's prompt builder; 1.0.2 still seeds the same text.
"""

from hermes_upgrade.lib.writers import since
from hermes_upgrade.passes.stock_persona_memory import State, Unwritable, decide, write

ROUTINE = "soul-replace-stock"
SINCE = "0.21.0"


# Original: needed exactly when the release's walk would write SOUL.md.
def pending(work: None, state: State) -> bool:
    return decide(state) is not None


# Changes in detail: see stock_persona_memory.decide; the 0.21.4+ link replacement is reported, not done.
# Copied from hermes-agent v0.21.6 hermes_cli/config.py:531-562; changes: decision staged, links reported
def run(work: None, state: State) -> None:
    image = decide(state)
    if isinstance(image, Unwritable):
        if since(state.target, "0.21.4"):
            state.hold("stock-persona", f"{image.reason}; the release replaces the link, the tool leaves it.")
            return
        state.stop("stock-persona", f"{image.reason}; the release's start fails writing through it.")
    if image is not None:
        write(state, image)
