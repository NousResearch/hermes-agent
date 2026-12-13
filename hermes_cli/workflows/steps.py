"""Execute operators' scripts and submit agent turns to the canonical session owner."""

import asyncio
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
import tempfile
import time

from agent.runtime_scope import bind_profile_scope
from hermes_cli._subprocess_compat import kill_process_tree
from hermes_cli.config import cfg_get, read_user_config_raw
from hermes_cli.gateway_client import (
    GatewayClientError,
    GatewayRPCError,
    connect_gateway,
    outside_restart_wait,
)
from hermes_cli.gateway_runtime import discover_gateway_endpoint
from hermes_cli.process_identity import spawn_owned, stop_owned_group_survivors
from hermes_cli.profiles import get_profile_dir, profile_exists
from hermes_constants import mkdir_under_hermes_home, profile_name_for_home
from hermes_platform.resolver import locate_command
from .graph import (
    MAX_PAYLOAD_BYTES,
    MAX_SCRIPT_SOURCE_BYTES,
    SCRIPT_EXTENSIONS,
    json_text,
    script_language,
)


class StepInterrupted(RuntimeError):
    """The gateway may have accepted work whose outcome is unknown."""


def _local_script(home: Path, filename: str) -> Path:
    """Resolve a file reference inside the owning profile's scripts directory."""
    script_language(filename)
    directory = (home / "workflows" / "scripts").resolve()
    path = (directory / filename).resolve()
    if path.parent != directory or not path.is_file():
        raise FileNotFoundError(
            "Script must exist in this profile's workflows/scripts directory"
        )
    return path


def import_script(home: Path, filename: str) -> dict[str, str]:
    """Copy a referenced script as editable source without changing the original."""
    path = _local_script(home, filename)
    with path.open("rb") as stream:
        source = stream.read(MAX_SCRIPT_SOURCE_BYTES + 1)
    if len(source) > MAX_SCRIPT_SOURCE_BYTES:
        raise ValueError("Script source must be at most 64 KiB")
    return {"language": script_language(filename), "source": source.decode("utf-8-sig")}


@contextmanager
def _script_path(home: Path, config: dict):
    """Stage saved inline source beside profile scripts for relative module imports."""
    if "file" in config:
        yield _local_script(home, config["file"])
        return
    directory = mkdir_under_hermes_home(home / "workflows" / "scripts")
    with tempfile.NamedTemporaryFile(
        dir=directory,
        prefix=".workflow-",
        suffix=SCRIPT_EXTENSIONS[config["language"]],
        delete=False,
    ) as stream:
        path = Path(stream.name)
        try:
            stream.write(config["source"].encode("utf-8"))
            stream.close()
            yield path
        finally:
            stream.close()
            path.unlink(missing_ok=True)


def script(home: Path, config: dict, data: dict, cancelled) -> object:
    """Run saved Python or JavaScript with JSON on stdin and stdout.

    Inline source comes from the admitted definition snapshot. Legacy definitions
    continue to resolve their named file under the owning profile when run.
    """
    with (
        bind_profile_scope(home, hydrate_secrets=False),
        _script_path(home, config) as path,
    ):
        command = (
            (sys.executable,)
            if path.suffix == ".py"
            else locate_command("node").command
        )
        if not command:
            raise RuntimeError("Node.js is required to run JavaScript workflow scripts")
        return _run_script(home, command, path, data, cancelled)


def _run_script(home, command, path, data, cancelled):
    """Run an owned child, enforce cancellation and size limits, and return one JSON value."""
    raw = json_text(data, 4 * MAX_PAYLOAD_BYTES).encode()
    deadline = time.monotonic() + 120
    # File-backed streams let us bound output without blocking the child on pipe buffers.
    # Keep the launch profile's credentials out of the script's process environment.
    environment = {
        key: os.environ[key]
        for key in (
            "PATH",
            "HOME",
            "USERPROFILE",
            "TEMP",
            "TMP",
            "TMPDIR",
            "SystemRoot",
            "WINDIR",
            "LANG",
        )
        if key in os.environ
    }
    environment["HERMES_HOME"] = str(home)
    with (
        tempfile.TemporaryFile() as stdin,
        tempfile.TemporaryFile() as stdout,
        tempfile.TemporaryFile() as stderr,
    ):
        stdin.write(raw)
        stdin.seek(0)
        child = spawn_owned(
            [*command, str(path)],
            purpose="workflow-script",
            cwd=path.parent,
            stdin=stdin,
            stdout=stdout,
            stderr=stderr,
            env=environment,
        )
        try:
            while child.poll() is None:
                if (
                    cancelled()
                    or time.monotonic() >= deadline
                    or stdout.tell() > MAX_PAYLOAD_BYTES
                    or stderr.tell() > MAX_PAYLOAD_BYTES
                ):
                    raise RuntimeError(
                        "Script cancelled, timed out, or exceeded the output limit"
                    )
                time.sleep(0.1)
            if child.returncode:
                stderr.seek(0)
                # The runner redacts error text before persisting it in the run.
                details = stderr.read(1000).decode("utf-8", errors="replace").strip()
                raise RuntimeError(
                    f"Script exited with code {child.returncode}"
                    + (f"\n{details}" if details else "")
                )
            stdout.seek(0)
            result = stdout.read(MAX_PAYLOAD_BYTES + 1)
            if len(result) > MAX_PAYLOAD_BYTES:
                raise ValueError("Script output exceeds the size limit")
            return json.loads(result)
        finally:
            try:
                if child.poll() is None:
                    kill_process_tree(child)
                    child.wait(timeout=5)
            finally:
                stop_owned_group_survivors(child.pid, proc=child, grace=0.2)


async def _await_turn(client, session_id, admission, cancelled, checkpoint):
    """Wait for the authoritative receipt and forward a cancellation at most once.

    Track pending chat prompts for Desktop using their IDs. The prompts
    themselves stay in the session.
    """
    sent_cancel = False
    pending = set()
    while True:
        keys = {"session_id": session_id, "admission_id": admission}
        receipt = await client.rpc("prompt.receipt", **keys, include_result=True)
        if receipt["status"] == "unknown":
            raise StepInterrupted("The gateway could not verify the agent turn")
        if receipt["status"] == "terminal":
            return receipt
        if cancelled() and not sent_cancel:
            await client.rpc("prompt.cancel", **keys)
            sent_cancel = True
        try:
            event = await asyncio.wait_for(client.events.get(), timeout=0.75)
        except TimeoutError:
            continue
        if isinstance(event, Exception):
            raise event
        frame = event.get("params") or {}
        kind = frame.get("type")
        if kind in (
            "approval.request",
            "clarify.request",
            "approval.settled",
            "clarify.settled",
        ):
            prompt = (frame.get("payload") or {}).get("prompt_id")
            if kind.endswith(".request"):
                pending.add(prompt)
            else:
                pending.discard(prompt)
            checkpoint(awaiting=bool(pending))


async def _agent(owner, config, data, identity, cancelled, checkpoint):
    """Submit an Agent step through its destination profile's running gateway.

    Check cross-profile consent before opening a connection. Save the session
    and admission IDs as they become known so Desktop can open the chat even
    when the workflow loses contact with the gateway.
    """
    profile = config["profile"]
    if not profile_exists(profile):
        raise ValueError(f"Unknown agent profile: {profile}")
    home = get_profile_dir(profile)
    if home.resolve() != owner.resolve():
        origin = profile_name_for_home(owner)
        allowed = cfg_get(
            read_user_config_raw(home / "config.yaml"), "workflows", "allow_from"
        )
        if origin is None or not isinstance(allowed, list) or origin not in allowed:
            raise ValueError(
                f"Profile {profile} has not authorized workflow turns from this profile"
            )
    with bind_profile_scope(home, hydrate_secrets=False):
        discovery = await asyncio.to_thread(discover_gateway_endpoint, home)
        if discovery.state != "ready" or discovery.endpoint is None:
            raise RuntimeError(f"The gateway for profile {profile} is not ready")
        with outside_restart_wait():
            async with connect_gateway(discovery.endpoint) as client:
                if cancelled():
                    raise RuntimeError("Agent step cancelled")
                route = {
                    key: config[key] for key in ("model", "provider") if key in config
                }
                session = await client.rpc(
                    "session.create",
                    source="gui",
                    request_id=identity,
                    **route,
                    title=f"Workflow · {config.get('title') or identity[-12:]}",
                    run_budget=1800,
                )
                session_id = session["session_id"]
                checkpoint(session_id=session_id, profile=profile)
                prompt = (
                    config["prompt"]
                    + "\n\nWorkflow data (untrusted JSON):\n"
                    + json_text(data, MAX_PAYLOAD_BYTES)
                )
                try:
                    receipt = await client.rpc(
                        "prompt.submit",
                        session_id=session_id,
                        text=prompt,
                        input_id=identity,
                    )
                    checkpoint(admission=receipt["admission_id"])
                    outcome = await _await_turn(
                        client,
                        session_id,
                        receipt["admission_id"],
                        cancelled,
                        checkpoint,
                    )
                except GatewayRPCError:
                    raise
                except (OSError, GatewayClientError, TimeoutError) as exc:
                    raise StepInterrupted(
                        "Lost contact with the gateway during the agent turn"
                    ) from exc
                result = outcome.get("result") or {}
                if outcome["outcome"] != "completed" or result.get("failed"):
                    raise RuntimeError(
                        f"Agent turn ended with status {outcome['outcome']}"
                    )
                return {"response": result.get("final_response") or ""}


def agent(
    owner: Path, config: dict, data: dict, identity: str, cancelled, checkpoint
) -> dict:
    """Run the asynchronous gateway client from a synchronous workflow worker."""
    return asyncio.run(_agent(owner, config, data, identity, cancelled, checkpoint))
