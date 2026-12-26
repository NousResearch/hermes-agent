"""``/autolearn``: show or persist how readily automatic background reviews save something.

The level is profile configuration, read at the start of every review. Changing it never touches a
live agent, so the conversation's system prompt and prompt cache stay as they are.
"""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
from io import StringIO

from agent.review_levels import ReviewLevel, parse_review_level

LEVEL_KEY = "auxiliary.background_review.level"
ENABLED_KEY = "auxiliary.background_review.enabled"
_CHOICES = "|".join(level.value for level in ReviewLevel)
_DESCRIPTIONS = {
    ReviewLevel.LOW: "saves only your corrections and what you ask it to remember",
    ReviewLevel.MEDIUM: "saves corrections and proven, reusable lessons",
    ReviewLevel.HIGH: "looks for something to save in most sessions",
}


@dataclass(frozen=True)
class AutolearnResult:
    ok: bool
    level: str
    changed: bool
    message: str


def _current() -> tuple[ReviewLevel, bool]:
    """``(level, automatic reviews enabled)`` as the next review will read them."""
    from hermes_cli.config import cfg_get, load_config_readonly
    from utils import is_truthy_value

    config = load_config_readonly()
    return (parse_review_level(cfg_get(config, *LEVEL_KEY.split("."))),
            is_truthy_value(cfg_get(config, *ENABLED_KEY.split(".")), default=True))


def _status(level: ReviewLevel, enabled: bool) -> str:
    text = f"Auto-learning: {level.value} ({_DESCRIPTIONS[level]})."
    return text if enabled else f"{text}\nAutomatic reviews are disabled ({ENABLED_KEY}: false), so it has no effect."


def run_autolearn_command(requested: str | None) -> AutolearnResult:
    """Report the level, or persist ``low`` / ``medium`` / ``high`` through the canonical config writer."""
    current, enabled = _current()
    word = (requested or "").strip().lower()
    if not word:
        return AutolearnResult(True, current.value, False,
                               f"{_status(current, enabled)}\nChange it with /autolearn [{_CHOICES}].")
    if word not in {level.value for level in ReviewLevel}:
        return AutolearnResult(False, current.value, False, f"Usage: /autolearn [{_CHOICES}]")

    from hermes_cli.config import set_config_value

    # set_config_value reports a managed key through stderr + SystemExit and a package-managed install
    # through stderr alone; either way its text is the reply.
    output = StringIO()
    try:
        with redirect_stdout(output), redirect_stderr(output):
            set_config_value(LEVEL_KEY, word)
    except SystemExit:
        pass
    except (OSError, RuntimeError, ValueError) as exc:
        return AutolearnResult(False, current.value, False, f"Failed to save the auto-learning level: {exc}")
    level, enabled = _current()
    if level.value != word:
        detail = output.getvalue().strip() or f"{LEVEL_KEY} is managed and cannot be changed."
        return AutolearnResult(False, level.value, False, detail)
    return AutolearnResult(True, level.value, level is not current, _status(level, enabled))
