"""Execute operators' scripts and submit agent turns to the canonical session owner."""

import asyncio
import json
import os
from pathlib import Path
from subprocess import DEVNULL
import sys
import tempfile
import time

from agent.runtime_scope import bind_profile_scope
from hermes_cli._subprocess_compat import kill_process_tree
from hermes_cli.config import cfg_get, read_user_config_raw
from hermes_cli.gateway_client import GatewayClientError, GatewayRPCError, connect_gateway, outside_restart_wait
from hermes_cli.gateway_runtime import discover_gateway_endpoint
from hermes_cli.process_identity import spawn_owned, stop_owned_group_survivors
from hermes_cli.profiles import get_profile_dir, profile_exists
from hermes_constants import profile_name_for_home
from hermes_platform.resolver import locate_command
from .graph import MAX_PAYLOAD_BYTES, json_text


class StepInterrupted(RuntimeError):
    """The gateway may have accepted work whose outcome is unknown."""


def script(home: Path, config: dict, data: dict, cancelled) -> object:
    """Run a profile-local Python or JavaScript file with JSON on stdin and stdout.

    The worker owns the subprocess and bounds runtime and output. Poll the
    durable cancel callback while it runs.
    """
    directory = (home / "workflows" / "scripts").resolve()
    path = (directory / config["file"]).resolve()
    if path.parent != directory or not path.is_file():
        raise ValueError("Script must exist in this profile's workflows/scripts directory")
    command = (sys.executable,) if path.suffix == ".py" else locate_command("node").command
    if not command:
        raise RuntimeError("Node.js is required to run JavaScript workflow scripts")
    raw = json_text(data, 4 * MAX_PAYLOAD_BYTES).encode()
    deadline = time.monotonic() + 120
    # File-backed stdout lets us cap actual bytes as they arrive. Stderr is kept out of run
    # history because scripts may print secrets or local environment details there.
    environment = {key: os.environ[key] for key in ("PATH", "HOME", "USERPROFILE", "TEMP", "TMP",
                    "TMPDIR", "SystemRoot", "WINDIR", "LANG") if key in os.environ}
    environment["HERMES_HOME"] = str(home)
    with bind_profile_scope(home, hydrate_secrets=False), tempfile.TemporaryFile() as stdin, tempfile.TemporaryFile() as stdout:
        stdin.write(raw)
        stdin.seek(0)
        child = spawn_owned([*command, str(path)], purpose="workflow-script", cwd=directory,
                            stdin=stdin, stdout=stdout, stderr=DEVNULL, env=environment)
        try:
            while child.poll() is None:
                if (cancelled() or time.monotonic() >= deadline
                        or stdout.tell() > MAX_PAYLOAD_BYTES):
                    raise RuntimeError("Script cancelled, timed out, or exceeded the output limit")
                time.sleep(0.1)
            if child.returncode:
                raise RuntimeError(f"Script exited with code {child.returncode}")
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
        if kind in ("approval.request", "clarify.request", "approval.settled", "clarify.settled"):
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
        allowed = cfg_get(read_user_config_raw(home / "config.yaml"), "workflows", "allow_from")
        if origin is None or not isinstance(allowed, list) or origin not in allowed:
            raise ValueError(f"Profile {profile} has not authorized workflow turns from this profile")
    with bind_profile_scope(home, hydrate_secrets=False):
        discovery = await asyncio.to_thread(discover_gateway_endpoint, home)
        if discovery.state != "ready" or discovery.endpoint is None:
            raise RuntimeError(f"The gateway for profile {profile} is not ready")
        with outside_restart_wait():
            async with connect_gateway(discovery.endpoint) as client:
                if cancelled():
                    raise RuntimeError("Agent step cancelled")
                session = await client.rpc("session.create", source="gui", request_id=identity,
                                           title=f"Workflow · {config.get('title') or identity[-12:]}",
                                           run_budget=1800)
                session_id = session["session_id"]
                checkpoint(session_id=session_id, profile=profile)
                prompt = (config["prompt"] + "\n\nWorkflow data (untrusted JSON):\n"
                          + json_text(data, MAX_PAYLOAD_BYTES))
                try:
                    receipt = await client.rpc("prompt.submit", session_id=session_id, text=prompt,
                                               input_id=identity)
                    checkpoint(admission=receipt["admission_id"])
                    outcome = await _await_turn(client, session_id, receipt["admission_id"], cancelled, checkpoint)
                except GatewayRPCError:
                    raise
                except (OSError, GatewayClientError, TimeoutError) as exc:
                    raise StepInterrupted("Lost contact with the gateway during the agent turn") from exc
                result = outcome.get("result") or {}
                if outcome["outcome"] != "completed" or result.get("failed"):
                    raise RuntimeError(f"Agent turn ended with status {outcome['outcome']}")
                return {"response": result.get("final_response") or ""}


def agent(owner: Path, config: dict, data: dict, identity: str, cancelled, checkpoint) -> dict:
    """Run the asynchronous gateway client from a synchronous workflow worker."""
    return asyncio.run(_agent(owner, config, data, identity, cancelled, checkpoint))
