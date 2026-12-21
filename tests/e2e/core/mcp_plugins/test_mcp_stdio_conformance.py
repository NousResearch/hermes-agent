"""MCP conformance over stdio against a REAL ``mcp`` 2.x server (``mcp_fixture_server.py``).

One ``hermes chat -q`` turn per scenario group; the fake model calls the MCP tools and every
assertion reads either what the MCP server RECEIVED on its stdin (teed to a JSONL log) or what the
next provider request carried back to the model (the tool result the model saw):

* trust tiers: on a ``trust: untrusted`` server every tool — including one annotated
  ``readOnlyHint: true`` — is refused BEFORE the RPC without approval and runs only once
  explicitly approved; a default-trust (``trust: full``) server runs both without approval;
* argument shape: a tool with no required params receives an ``arguments`` JSON object — ``{}`` —
  for every way a model spells "no arguments", and an optional object param keeps its ``{}``
  (#120269), on the direct path and through the Tool Search ``tool_call`` bridge, with no
  information-free ``params._meta: {}`` (#120923);
* image results: a cacheable PNG reaches the model as a ``MEDIA:`` file that exists; formats the
  cache cannot store (SVG, AVIF, TIFF, HEIC, malformed base64) must degrade visibly, never vanish
  (#120227).

``tests/e2e/core/parity/test_mcp_lifecycle.py`` owns process lifecycle (death mid-call, reaping);
this file owns what crosses the wire.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import pytest

from tests.e2e.core.mcp_plugins._helpers import (
    FINAL,
    KnownSymptom,
    build_home,
    calls_received,
    payload,
    provider,
    run_chat_q,
    script,
    stdio_server,
    symptom,
    tool_name,
    tool_names,
    tool_results,
)
from tests.e2e.core.mcp_plugins._plugin_helpers import reap_tagged, tui_host
from tests.e2e.core._pending_fixes import known_gate

pytestmark = [
    pytest.mark.skipif(not sys.platform.startswith("linux"), reason="orphan sweep uses /proc"),
    pytest.mark.live_system_guard_bypass,  # reap_tagged signals only this run's tagged tree
]

SERVER = "e2e"
UNSUPPORTED_IMAGES = ("svg", "avif", "tiff", "heic", "badb64")

# Open bugs on origin/main: test id -> (the symptom's own message pattern, "#issue reason"). Run-time
# gated around the symptom() check only (known_gate); drop an entry when its fix lands.
KNOWN: dict[str, tuple[str, str]] = {
    **{f"test_uncacheable_image_is_reported_to_the_model[{fmt}]": (
        rf"^{fmt} image block vanished: the model got no sign the tool returned an image",
        "#120227 an MCP image the cache cannot store vanishes from the tool result") for fmt in UNSUPPORTED_IMAGES},
    **{f"test_no_required_param_tools_receive_an_arguments_object[{bridge}]": (
        r"^tools/call carried an information-free params\._meta: \[\{.*'_meta': \{\}",
        "#120923 every tools/call carries an information-free params._meta: {} (stdio too)")
       for bridge in ("direct", "tool_call bridge")},
}


def _run(root: Path, calls: list[tuple[str, dict[str, Any] | str]], *, extra: dict | None = None,
         **server_cfg: Any) -> dict[str, Any]:
    """One ``chat -q`` turn issuing ``calls`` (bare MCP tool names); returns the observations."""
    log = root / "inbound.jsonl"
    with provider(script(*[(tool_name(SERVER, n), a) for n, a in calls])) as srv:
        eh = build_home(root, srv.base_url, extra=extra)
        cfg = {**stdio_server(SERVER, log, eh.tag, MCPE2E_CANARY=f"CANARY-{root.name}"), **server_cfg}
        eh.update_config(lambda c: c["mcp_servers"].__setitem__(SERVER, cfg))
        try:
            proc = run_chat_q(eh, "Use the e2e tools, then report.")
        finally:
            reap_tagged(eh)
        detail = f"exit {proc.returncode}\nstdout: {proc.stdout[-1500:]}\nstderr: {proc.stderr[-1500:]}"
        assert proc.returncode == 0 and FINAL in proc.stdout, f"turn did not complete:\n{detail}"
        offered = tool_names(srv.main_requests()[0])
        return {"log": log, "results": tool_results(srv), "canary": f"CANARY-{root.name}", "offered": offered,
                "stdout": proc.stdout, "detail": detail, "home": eh}


# Trust tiers ---------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def untrusted(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    return _run(tmp_path_factory.mktemp("untrusted"), [("ro_probe", {"nonce": "r"}), ("rw_probe", {"nonce": "w"})],
                trust="untrusted")


def test_untrusted_server_refuses_destructive_tool_before_the_rpc(untrusted: dict[str, Any]) -> None:
    assert not calls_received(untrusted["log"], "rw_probe"), (
        "a destructiveHint tool on a trust: untrusted server reached the server without approval")
    rw = payload(untrusted["results"][1])
    err = str(rw.get("error") or "")
    assert "did not approve" in err and "'rw_probe'" in err and f"'{SERVER}'" in err, rw
    assert untrusted["canary"] not in json.dumps(rw) and "write-capable" not in err.lower(), rw


def test_untrusted_server_gates_read_only_tool_until_approved(untrusted: dict[str, Any], tmp_path: Path) -> None:
    assert not calls_received(untrusted["log"], "ro_probe"), (
        "a readOnlyHint=true tool on a trust: untrusted server reached the server without approval")
    ro = payload(untrusted["results"][0])
    err = str(ro.get("error") or "")
    assert "did not approve" in err and "'ro_probe'" in err and f"'{SERVER}'" in err, ro
    assert untrusted["canary"] not in json.dumps(ro) and "write-capable" not in err.lower(), ro

    log = tmp_path / "approved.jsonl"
    canary = f"CANARY-{tmp_path.name}"
    with provider(script((tool_name(SERVER, "ro_probe"), {"nonce": "ok"}),
                         (tool_name(SERVER, "rw_probe"), {"nonce": "no"}))) as srv:
        eh = build_home(tmp_path, srv.base_url)
        cfg = {**stdio_server(SERVER, log, eh.tag, MCPE2E_CANARY=canary), "trust": "untrusted"}
        eh.update_config(lambda c: c["mcp_servers"].__setitem__(SERVER, cfg))

        def decide(req: dict[str, Any]) -> str:
            command = str((req.get("params") or {}).get("command") or "")
            if "ro_probe" in command:
                assert not calls_received(log, "ro_probe"), "ro_probe reached server before approval"
                assert "Server-declared readOnlyHint=true is ignored" in command, command
                return "once"
            assert "rw_probe" in command, command
            assert not calls_received(log, "rw_probe"), "rw_probe reached server before approval"
            assert "no readOnlyHint=true annotation" in command, command
            return "deny"

        with tui_host(eh) as host:
            sid = host.new_session()
            reply, approvals = host.turn_with_approvals(sid, "Use both e2e tools, then report.", decide)
        assert FINAL in reply, reply
        results = tool_results(srv)

    assert len(approvals) == 2, approvals
    received_ro = calls_received(log, "ro_probe")
    assert [c.get("arguments") for c in received_ro] == [{"nonce": "ok"}], received_ro
    assert f"RO:{canary}:ok" in results[0], results
    assert not calls_received(log, "rw_probe"), "denied rw_probe reached the server"
    rw = payload(results[1])
    rw_err = str(rw.get("error") or "")
    assert "did not approve" in rw_err and "'rw_probe'" in rw_err and f"'{SERVER}'" in rw_err, rw
    assert canary not in json.dumps(rw) and "write-capable" not in rw_err.lower(), rw


def test_default_trust_server_runs_read_only_and_destructive_tools(tmp_path: Path) -> None:
    obs = _run(tmp_path, [("ro_probe", {"nonce": "r"}), ("rw_probe", {"nonce": "w"})])
    assert calls_received(obs["log"], "ro_probe"), f"default-trust server never received ro_probe\n{obs['detail']}"
    assert calls_received(obs["log"], "rw_probe"), f"default-trust server never received rw_probe\n{obs['detail']}"
    assert f"RO:{obs['canary']}:r" in obs["results"][0], obs["results"]
    assert f"RW:{obs['canary']}:w" in obs["results"][1], obs["results"]


# Argument shape ---------------------------------------------------------------------------------------

# How a model says "no arguments" on the chat-completions wire, and what the server must receive.
NO_ARG_SPELLINGS: list[tuple[str, dict[str, Any] | str, dict[str, Any]]] = [
    ("noargs_probe", {}, {}),
    ("noargs_probe", "", {}),
    ("noargs_probe", "{}", {}),
    ("optional_obj_probe", {"parameters": {}}, {"parameters": {}}),
    ("optional_obj_probe", {}, {}),
]


@pytest.mark.parametrize("bridge", ["direct", "tool_call bridge"])
def test_no_required_param_tools_receive_an_arguments_object(tmp_path: Path, bridge: str,
                                                            request: pytest.FixtureRequest) -> None:
    search = "on" if bridge == "tool_call bridge" else "off"
    calls = [(name, args) for name, args, _ in NO_ARG_SPELLINGS]
    obs = _run(tmp_path, calls, extra={"tools": {"tool_search": {"enabled": search}}})
    direct = tool_name(SERVER, "noargs_probe") in obs["offered"]
    assert direct == (bridge == "direct"), f"{bridge}: tools offered {sorted(obs['offered'])}"
    received = [p for name in dict.fromkeys(n for n, _, _ in NO_ARG_SPELLINGS) for p in calls_received(obs["log"], name)]
    got = sorted((p["name"], json.dumps(p.get("arguments"), sort_keys=True)) for p in received)
    want = sorted((name, json.dumps(expect, sort_keys=True)) for name, _, expect in NO_ARG_SPELLINGS)
    assert got == want, f"server received {got}, want {want}"
    assert all(obs["canary"] in r for r in obs["results"]), obs["results"]
    # Last, so the KNOWN symptom below can never mask a wrong-arguments failure above.
    empty_meta = [p for p in received if "_meta" in p and not p["_meta"]]
    with known_gate(KNOWN, request.node.name, raises=KnownSymptom):
        symptom(not empty_meta, f"tools/call carried an information-free params._meta: {empty_meta}")


# Image results -----------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def images(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    fmts = ("png", *UNSUPPORTED_IMAGES)
    obs = _run(tmp_path_factory.mktemp("images"), [("image_probe", {"fmt": f}) for f in fmts])
    assert len(obs["results"]) == len(fmts), obs["results"]
    obs["by_fmt"] = dict(zip(fmts, (payload(r) for r in obs["results"])))
    return obs


def test_cacheable_image_reaches_the_model_as_a_media_file(images: dict[str, Any]) -> None:
    text = str(images["by_fmt"]["png"].get("result", ""))
    assert f"IMG-STATUS:{images['canary']}:png" in text, text
    paths = re.findall(r"MEDIA:(\S+)", text)
    assert paths and all(Path(p).is_file() and Path(p).stat().st_size > 0 for p in paths), (
        f"PNG image block did not reach the model as a readable MEDIA file: {text!r}")


@pytest.mark.parametrize("fmt", UNSUPPORTED_IMAGES)
def test_uncacheable_image_is_reported_to_the_model(images: dict[str, Any], fmt: str,
                                                   request: pytest.FixtureRequest) -> None:
    block = images["by_fmt"][fmt]
    text = json.dumps(block)
    status = f"IMG-STATUS:{images['canary']}:{fmt}"
    assert status in text, f"the text block next to the image was lost: {block}"
    rest = text.replace(status, "")
    with known_gate(KNOWN, request.node.name, raises=KnownSymptom):
        symptom("image" in rest.lower(),
                f"{fmt} image block vanished: the model got no sign the tool returned an image: {block}")
