"""Enter-key routing for slash commands the classic CLI runs at once instead of queueing.

/model needs the prompt_toolkit terminal-handoff helpers of the interactive pickers. /steer, /bg,
/btw and /stop while the agent runs must not queue through ``_pending_input``: the process loop is
blocked inside ``chat()``, so they would only run after the foreground turn, turning /steer into a
next-turn message (defeating mid-run injection, #34569) and starting the /bg side task after the turn
it should run alongside (#75221). The foreground turn is left alone: no interrupt, no steer
(``agent.steer()`` is thread-safe). A plugin command registered with ``busy_policy="dispatch"`` runs on
a thread of its own beside the turn.

Every route invalidates after reset: ``process_command()`` prints through ``patch_stdout`` and never
invalidates the app, so the cleared input area would keep showing the submitted text.
"""

from __future__ import annotations


def _run_model(cli, event, text: str) -> None:
    if not cli.process_command(text):
        cli._should_exit = True
        if event.app.is_running:
            event.app.exit()


def _run_steer(cli, event, text: str) -> None:
    cli._dispatch_inline_steer(event.app.current_buffer, text)


def _run_now(cli, event, text: str) -> None:
    cli.process_command(text)


def _run_beside_turn(cli, event, text: str) -> None:
    cli._run_plugin_command_beside_turn(text)


# (the CLI's predicate, what Enter does when it holds); the first that holds wins.
_ROUTES = (
    ("_should_handle_model_command_inline", _run_model),
    ("_should_handle_steer_command_inline", _run_steer),
    ("_should_handle_background_command_inline", _run_now),
    ("_should_handle_stop_command_inline", _run_now),
    ("_should_handle_plugin_command_inline", _run_beside_turn),
)


def enter_inline_command(cli, event, text: str, has_images: bool) -> bool:
    """Run *text* now when a route claims it; True when handled (False: the caller queues it)."""
    run = next((route for predicate, route in _ROUTES if getattr(cli, predicate)(text, has_images=has_images)),
               None)
    if run is None:
        return False
    run(cli, event, text)
    if run is not _run_steer:
        event.app.current_buffer.reset(append_to_history=True)
    event.app.invalidate()
    return True
