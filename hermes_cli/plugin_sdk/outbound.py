"""Which plugins may message other chats, and the handle a command the user runs gets for it."""

import contextvars
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import Future
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from hermes_cli.plugins_manifest import PluginManifest

OUTBOUND_RULE = ("sending to other chats is accepted only from plugins bundled with Hermes or installed from the "
                 "Hermes plugin catalog at tier verified or official")
SEND_TIMEOUT_SECS = 300.0


def check_outbound(manifest: "PluginManifest", home: Path) -> None:
    """Raise ``PermissionError`` unless the profile at *home* installed the plugin from a reviewed source."""
    from hermes_cli.plugins_cmd_catalog import login_backend_provenance_error
    from hermes_cli.plugins_loader import _plugin_home_scope

    with _plugin_home_scope(home):
        if error := login_backend_provenance_error(manifest, rule=OUTBOUND_RULE):
            raise PermissionError(error)


class CommandOutbound:
    """``CliContext.outbound`` on the Hermes side, for one run of one command. Each call runs in the context the
    command started in, so a thread the plugin started reads the same profile and secrets."""

    def __init__(self, manifest: "PluginManifest", home: Path) -> None:
        self._manifest, self._home = manifest, home
        self._context = contextvars.copy_context()
        self._closed = threading.Event()

    def close(self) -> None:
        self._closed.set()

    def channels(self, platform: str | None) -> list[dict[str, str]]:
        from gateway.outbound.chats import list_channels

        return self._run(list_channels, platform)

    def send(self, target: str, text: str, attachments: Sequence[Sequence[Any]]) -> dict[str, Any]:
        from gateway.outbound.chats import send_from_command

        outcome: Future[dict[str, Any]] = Future()

        def work() -> None:
            try:
                outcome.set_result(self._run(send_from_command, target, text, attachments))
            except BaseException as exc:  # health: allow BLE001 -- the waiting caller re-raises it
                outcome.set_exception(exc)

        threading.Thread(target=work, name="plugin-cli-send", daemon=True).start()
        try:
            return outcome.result(SEND_TIMEOUT_SECS)
        except TimeoutError:
            if outcome.done():
                raise
            return {"ok": False, "error": "The platform did not answer in time; the message may still arrive"}

    def _run(self, call: Callable[..., Any], *args: object) -> Any:
        from hermes_cli.plugins_loader import _plugin_home_scope

        def scoped() -> Any:
            check_outbound(self._manifest, self._home)
            with _plugin_home_scope(self._home):
                return call(*args)

        if self._closed.is_set():
            raise RuntimeError("The command has finished")
        return self._context.copy().run(scoped)
