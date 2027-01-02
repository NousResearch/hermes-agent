"""Sidecar/HTTP regressions for Photon #124010 and #135175, without cloud access."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from plugins.platforms.photon import sidecar_paths

_SIDECAR = Path("plugins/platforms/photon/sidecar").resolve()
_HARNESS = Path(__file__).with_name("photon_heartbeat_harness.mjs")

# Message subscription method from Advanced iMessage 2.2.0 (MIT),
# dist/client-UZMHAKPA.js:1300-1328. Only its RPC and mapping inputs are faked.
_SUBSCRIBE = """\
  subscribeEvents(filter) {
    const abort = new AbortController();
    const onHeartbeat = this._onHeartbeat;
    const rpcStream = this._streamClient.subscribeMessageEvents(
      {
        chatGuid: filter?.chat ? normalizeChatGuid(filter.chat) : void 0
      },
      { signal: abort.signal }
    );
    async function* mapEvents() {
      try {
        for await (const frame of rpcStream) {
          if (frame.sequence === void 0 || !frame.messageChanged) {
            if (frame.heartbeat) {
              onHeartbeat?.();
            }
            continue;
          }
          const event = mapMessageEvent(frame.sequence, frame.messageChanged);
          if (event) {
            yield event;
          }
        }
      } catch (err) {
        throw fromGrpcError(err);
      }
    }
    return new TypedEventStream(mapEvents(), async () => abort.abort());
  }
"""


def _pkg(root: Path, name: str, version: str, exports, files: dict[str, str], *, kind="module") -> None:
    package = root / "node_modules" / name
    package.mkdir(parents=True)
    (package / "package.json").write_text(json.dumps({
        "name": name, "version": version, "type": kind, "exports": exports,
    }), encoding="utf-8")
    for name, text in files.items():
        file = package / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text, encoding="utf-8")


def _seed_sdk(root: Path, *, drifted: bool) -> None:
    # Same CommonJS property lookup as nice-grpc's ClientFactory. In the
    # drift case, the transport still works but the export cannot be wrapped.
    _pkg(root, "nice-grpc", "2.1.17", "./lib/index.js", {
        "lib/index.js": """\
const factory = require('./client/createServerStreamingMethod.js');
exports.createMethod = (path, stream) => factory.createServerStreamingMethod({ path }, stream);
""",
        "lib/client/createServerStreamingMethod.js": (
            "exports.createServerStreamingMethod = (_definition, stream) => () => stream;\n"
            + ("Object.freeze(exports);\n" if drifted else "")
        ),
    }, kind="commonjs")
    _pkg(root, "@photon-ai/advanced-imessage", "2.2.0", {"./grpc": "./dist/grpc.js"}, {
        "dist/grpc.js": 'export { MessagesResource } from "./client-UZMHAKPA.js";',
        "dist/client-UZMHAKPA.js": """\
import { createMethod } from 'nice-grpc';
const mapMessageEvent = (_sequence, event) => event;
const fromGrpcError = (error) => error;
const TypedEventStream = function(source) { return source; };
export class MessagesResource {
  constructor(stream, path = '/photon.imessage.v1.MessageService/SubscribeMessageEvents') {
    this._streamClient = { subscribeMessageEvents: createMethod(path, stream) };
  }
""" + _SUBSCRIBE + "}\n",
    })
    _pkg(root, "@spectrum-ts/imessage", "12.10.1", "./dist/index.js", {
        "dist/index.js": """\
// Mixed attachments already supported, as in the installed 12.10.1 provider.
// const toInboundMessages = async
// const rebuildFromAppleMessage = async
// const buildUnwrappedContentMessage = async
// const parts = toOrderedParts(message.content.text, attachments);
export { MessagesResource } from "@photon-ai/advanced-imessage/grpc";
""",
    })
    _pkg(root, "spectrum-ts", "12.10.1", {
        ".": "./dist/index.js", "./providers/imessage": "./dist/imessage.js",
    }, {
        "dist/index.js": """\
import { PassThrough } from "node:stream";
import { MessagesResource } from "@spectrum-ts/imessage";
export const attachment = null, voice = null, poll = null, text = null,
  markdown = null, richlink = null, typing = null;
export function Spectrum() {
  const streams = globalThis.fixtureStreams = new Map();
  for (const name of ["message", "message2", "poll"]) {
    streams.set(name, new PassThrough({ objectMode: true }));
  }
  // Run the poll through the same factory (but with the poll RPC path).
  const polls = new MessagesResource(streams.get("poll"),
    '/photon.imessage.v1.PollService/SubscribePollEvents').subscribeEvents();
  void polls.next();
  if (process.env.FIXTURE_SCENARIO === "second-line") {
    const second = new MessagesResource(streams.get("message2")).subscribeEvents();
    void second.next();
  }
  return { stop() {}, messages: new MessagesResource(streams.get("message")).subscribeEvents() };
}
""",
        "dist/imessage.js": """\
export const effect = null;
globalThis.fixtureProbeCalls = 0;
export const imessage = Object.assign(() => ({ space: { get: () => ({ getMessage: () => {
  globalThis.fixtureProbeCalls++;
  const alive = process.env.FIXTURE_SCENARIO.startsWith("quiet") ||
    process.env.FIXTURE_SCENARIO === "fallback";
  throw Object.assign(new Error(alive ? "not found" : "fixture rejection"), { code: alive ? 5 : 7 });
} }) } }), { config: () => ({}) });
""",
    })


def _run(tmp_path, scenario, *, prepared=False):
    if not prepared:
        for file in _SIDECAR.glob("*.mjs"):
            shutil.copyfile(file, tmp_path / file.name)
        _seed_sdk(tmp_path, drifted=scenario == "fallback")
    env = {key: os.environ[key] for key in ("PATH", "SystemRoot") if key in os.environ}
    run = subprocess.run(
        ["node", str(_HARNESS), str(tmp_path), scenario],
        env={**env, "PHOTON_PROJECT_ID": "fixture-id",
             "PHOTON_PROJECT_SECRET": "fixture-secret", "PHOTON_SIDECAR_TOKEN": "fixture-token",
             "PHOTON_SIDECAR_PORT": "0", "FIXTURE_SCENARIO": scenario},
        capture_output=True, text=True, timeout=10, check=False,
    )
    reports = {}
    for line in run.stdout.splitlines():
        reports.update(json.loads(line))
    return run, reports


@pytest.mark.parametrize("scenario", ["quiet-start", "quiet-after-message"])
def test_healthy_quiet_subscription_does_not_restart(tmp_path, scenario):
    run, reports = _run(tmp_path, scenario)
    assert run.returncode == 0, (reports, run.stderr)
    before, after = reports["before"], reports["after"]
    assert before["watchdogMode"] == "heartbeat"
    assert before["heartbeatCount"] == 0 and before["lastHeartbeatAt"] is None
    assert after["heartbeatCount"] == 120
    seconds = "01" if scenario == "quiet-after-message" else "00"
    assert before["lastInboundAt"] == f"2026-01-01T00:00:{seconds}.000Z"
    assert after["lastHeartbeatAt"] == f"2026-01-01T01:00:{seconds}.000Z"
    assert after["silentForMs"] == 3_600_000
    assert reports["probes"] == 0


@pytest.mark.parametrize("scenario", ["missed", "never", "second-line"])
def test_stalled_subscription_exits_for_restart_even_when_probe_is_inconclusive(tmp_path, scenario):
    run, reports = _run(tmp_path, scenario)
    assert reports["probe"]["status"] == 503
    assert reports["probe"]["body"]["outcome"] == "inconclusive"
    assert run.returncode == 75, (reports, run.stderr)
    expected_beats = {"never": 0, "missed": 1, "second-line": 2}
    assert reports["before"]["heartbeatCount"] == expected_beats[scenario]
    assert reports["elapsedMs"] - reports["start"] == 110_000
    assert "message subscription stalled" in run.stderr


def test_unreadable_heartbeat_logs_once_and_keeps_legacy_probe_restart(tmp_path):
    run, reports = _run(tmp_path, "fallback")
    assert run.returncode == 75, (reports, run.stderr)
    assert reports["fallback"]["lastProbeOutcome"] == "alive"
    assert run.stderr.count("falling back to silence probes") == 1
    assert reports["fallback"]["watchdogMode"] == "silence-probe"


def test_mirror_refresh_runs_sidecar_with_existing_dependencies(tmp_path, monkeypatch):
    source = tmp_path / "source"
    home = tmp_path / "home"
    monkeypatch.delenv("PHOTON_SIDECAR_DIR", raising=False)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(sidecar_paths, "_dir_writable", lambda _path: False)
    monkeypatch.setattr(sidecar_paths, "_SIDECAR_DIR", None)
    monkeypatch.setattr(sidecar_paths, "SOURCE_SIDECAR_DIR", source)

    shutil.copytree(_SIDECAR, source, ignore=shutil.ignore_patterns("node_modules"))
    mirror = sidecar_paths._sidecar_dir()
    assert mirror == home / "photon" / "sidecar"
    _seed_sdk(mirror, drifted=False)
    (mirror / "index.mjs").write_text("throw new Error('stale copy');", encoding="utf-8")
    # A gateway restart drops the cached resolver result and refreshes source files.
    monkeypatch.setattr(sidecar_paths, "_SIDECAR_DIR", None)
    run, reports = _run(sidecar_paths._sidecar_dir(), "quiet-start", prepared=True)
    assert run.returncode == 0, (reports, run.stderr)
    assert reports["after"]["heartbeatCount"] == 120


def _file_hashes(root: Path) -> dict[Path, str]:
    return {
        path.relative_to(root): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in root.rglob("*") if path.is_file()
    }


def test_bundled_sidecar_runs_heartbeat_watchdog_without_changing_files(tmp_path, monkeypatch):
    monkeypatch.delenv("PHOTON_SIDECAR_DIR", raising=False)
    bundle = tmp_path / "bundle"
    source = bundle / "plugins" / "platforms" / "photon" / "sidecar"
    shutil.copytree(_SIDECAR, source, ignore=shutil.ignore_patterns("node_modules"))
    (bundle / "install-stamp.json").write_text('{"payload":"bundled"}', encoding="utf-8")
    _seed_sdk(source, drifted=False)
    # Set the same mtime as the lockfile so the baked deps are current even
    # on filesystems with coarse timestamps.
    marker = source / "node_modules" / ".package-lock.json"
    shutil.copy2(source / "package-lock.json", marker)
    assert sidecar_paths._is_in_sealed_bundle(source)
    runtime = sidecar_paths.resolve_sidecar_dir(source)
    assert runtime == source

    before = _file_hashes(source)
    run, reports = _run(runtime, "bundled-start", prepared=True)
    assert run.returncode == 0, (reports, run.stderr)
    assert _file_hashes(source) == before
    assert reports["after"].get("watchdogMode") == "heartbeat"
    assert reports["after"]["heartbeatCount"] == 1
