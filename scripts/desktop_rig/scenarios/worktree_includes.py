"""New worktree dialog with a `.worktreeinclude` that lists safe, credential-like and missing inputs.

Builds a synthetic repo per leg (no personal data; the `.env` holds a dummy value), opens the
New worktree dialog through `$worktreeDialog` (the atom every entry point publishes to: the
shortcut, the coding rail kebab, the sidebar +), then drives the dialog with trusted input:
types the branch name, ticks (or not) the per-file checkbox, clicks "New worktree". Two passes:

* ``skip``: default dialog, nothing ticked -> `.env` must stay out of the new tree.
* ``approve``: `.env` ticked (head only; main has no checkbox) -> `.env` copied.

After each pass the files on disk are read back. Frames are captured every ~0.25 s into
``<run>/shots/<leg>-frames/`` for an MP4 of the whole flow.

    just desktop-rig shoot scripts/desktop_rig/scenarios/worktree_includes.py \\
        --expect "head.skip_env_copied=False" --expect "head.approve_env_copied=True" \\
        --expect "head.skip_local_cfg_copied=True" --expect "head.skip_tracked_kept=True" \\
        --expect "head.preview_missing=['fixtures/required.db']" \\
        --expect "head.skip_nested_env_reachable=False" --expect "head.approve_nested_env_reachable=False" \\
        --expect "head.skip_deep_link_env_reachable=False" --expect "head.approve_deep_link_env_reachable=False"
"""

import base64
import json
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from websockets.exceptions import ConnectionClosed, WebSocketException
from websockets.sync.client import connect


def _repo() -> Path:
    """The fixture the CLI (`hermes -w`) and gateway (`/api/git/worktree/add`) legs use too."""
    base = Path(tempfile.mkdtemp(prefix="rig-wt-includes-"))
    repo = base / "demo-repo"
    repo.mkdir()

    def git(*args):
        subprocess.run(["git", "-c", "user.email=rig@example.invalid", "-c", "user.name=rig", *args],
                       cwd=repo, check=True, capture_output=True, timeout=30)

    git("init", "-q", "-b", "main")
    (repo / "settings.json").write_text('{"tracked": true}\n', encoding="utf-8")
    (repo / "gen").write_text("tracked file at HEAD\n", encoding="utf-8")
    (repo / ".gitignore").write_text("local.cfg\n.env\n.worktrees/\nconfig/\nextlink\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-q", "-m", "init")
    # Main checkout local state (synthetic values only).
    (repo / "settings.json").write_text('{"local edit": true}\n', encoding="utf-8")
    (repo / "local.cfg").write_text("x=1\n", encoding="utf-8")
    (repo / ".env").write_text("TOKEN=synthetic-not-a-secret\n", encoding="utf-8")
    (repo / "config").mkdir()
    (repo / "config" / "app.json").write_text("{}\n", encoding="utf-8")
    outside = base / "outside"
    outside.mkdir()
    (outside / "data.txt").write_text("outside the repo\n", encoding="utf-8")
    (repo / "extlink").symlink_to(outside)
    # `gen` is a file at HEAD but a folder in the main checkout: placing gen/seed.txt fails.
    git("rm", "-q", "--cached", "gen")
    (repo / "gen").unlink()
    (repo / "gen").mkdir()
    (repo / "gen" / "seed.txt").write_text("seed\n", encoding="utf-8")
    (repo / ".worktreeinclude").write_text(
        "local.cfg\n.env\nsettings.json\nconfig\nextlink\n../outside/data.txt\ngen/seed.txt\n"
        "fixtures/required.db\n?fixtures/optional.db\n",
        encoding="utf-8")
    return repo


# What the user can see after creating: the toast region's text, and the sidebar badge.
_VISIBLE_NOTICES = """(() => {
  const regions = [...document.querySelectorAll('[role=region]')]
    .filter(r => /notif/i.test(r.getAttribute('aria-label') || ''))
  const shown = el => { const b = el.getBoundingClientRect(); return b.width > 0 && b.height > 0 &&
    getComputedStyle(el).visibility !== 'hidden' && getComputedStyle(el).opacity !== '0' }
  const toasts = regions.flatMap(r => [...r.querySelectorAll('[role=alert],[role=status],[data-slot=alert]')])
    .filter(shown).map(t => t.innerText.replace(/\\s+/g, ' ').trim())
  return { regions: regions.length, toasts: [...new Set(toasts)],
           regionText: regions.filter(shown).map(r => r.innerText.replace(/\\s+/g, ' ').trim()) }
})()"""


class _Film:
    """Continuous recording of the whole flow: the compositor's own screencast stream (every
    frame it paints, with its timestamp) on a second CDP session to the same page, from the
    first action to the last readback. ``<leg>-frames/frames.ffconcat`` replays it in real time:
    ``ffmpeg -f concat -i frames.ffconcat -vsync vfr -pix_fmt yuv420p out.mp4``."""

    def __init__(self, leg):
        req = leg._ws.request  # same page, own session: screencast events never mix with commands
        host, port = leg._ws.remote_address[:2]
        self.dir = Path(leg.out_dir) / f"{leg.name}-frames"
        self.dir.mkdir(parents=True, exist_ok=True)
        self._ws = connect(f"ws://{host}:{port}{req.path}", max_size=128 * 1024 * 1024, open_timeout=20)
        self._frames: list[tuple[str, float]] = []
        self._error: BaseException | None = None
        self._started = threading.Event()
        self._clean = False
        self._stop = threading.Event()
        self._ws.send(json.dumps({"id": 1, "method": "Page.startScreencast",
                                  "params": {"format": "png", "everyNthFrame": 1}}))
        self._thread = threading.Thread(target=self._pump, daemon=True)
        self._thread.start()

    def _pump(self) -> None:
        # Any way the stream stops early fails the recording: close() re-raises it, so the
        # rig never reports success over an empty or shortened film.
        try:
            while not self._stop.is_set():
                try:
                    msg = json.loads(self._ws.recv(timeout=0.5))
                except TimeoutError:
                    continue
                if msg.get("id") == 1:
                    if "error" in msg:
                        raise RuntimeError(f"Page.startScreencast refused: {msg['error']}")
                    self._started.set()
                if msg.get("method") != "Page.screencastFrame":
                    continue
                params = msg["params"]
                name = f"{len(self._frames):05d}.png"
                (self.dir / name).write_bytes(base64.b64decode(params["data"]))
                self._frames.append((name, params["metadata"].get("timestamp") or time.time()))
                self._ws.send(json.dumps({"id": 2, "method": "Page.screencastFrameAck",
                                          "params": {"sessionId": params["sessionId"]}}))
        except ConnectionClosed as exc:
            self._error = RuntimeError(f"screencast socket closed before the flow ended: {exc}")
        except (OSError, ValueError, KeyError, RuntimeError, WebSocketException) as exc:
            self._error = exc
        else:
            self._clean = True  # anything else that ends the worker leaves this False

    def roll(self, seconds: float) -> None:
        time.sleep(seconds)  # the stream records continuously; this only holds the view on screen

    def close(self) -> None:
        end = time.time()
        self._stop.set()
        self._thread.join(5)
        stuck = self._thread.is_alive()
        self._ws.close()
        lines = ["ffconcat version 1.0"]
        for i, (name, ts) in enumerate(self._frames):
            nxt = self._frames[i + 1][1] if i + 1 < len(self._frames) else max(end, ts + 0.04)
            lines += [f"file {name}", f"duration {max(nxt - ts, 0.001):.3f}"]
        if self._frames:
            lines.append(f"file {self._frames[-1][0]}")
        (self.dir / "frames.ffconcat").write_text("\n".join(lines) + "\n", encoding="utf-8")
        if self._error is not None:
            raise RuntimeError(f"recording failed after {len(self._frames)} frames") from self._error
        if stuck:
            raise RuntimeError("recording worker did not stop within 5 s")
        if not self._clean:
            raise RuntimeError("recording worker died (see its traceback above)")
        if not self._started.is_set():
            raise RuntimeError("Page.startScreencast never answered")
        if not self._frames:
            raise RuntimeError("recording captured no frames")


def _pass(leg, film: _Film, repo: Path, branch: str, approve: bool) -> None:
    leg.eval(f"""(async () => {{ const p = await import('/src/store/projects.ts');
        p.$worktreeDialog.set({{ repoPath: {json.dumps(str(repo))} }}); return true }})()""")
    leg.wait_for("!!document.querySelector('[role=dialog] input')", 20, "worktree dialog")
    film.roll(1.0)
    leg.click(selector="[role=dialog] input")
    leg.cdp("Input.insertText", text=branch)
    time.sleep(1.5)  # preview IPC
    film.roll(1.0)
    leg.record(f"{branch}_preview", leg.eval(
        "[...document.querySelectorAll('[data-slot=worktree-include-preview] li')]"
        ".map(li => [li.dataset.includeAction, li.innerText.split('\\n')[0].trim()])"))
    leg.record("preview_missing", leg.eval(
        "(() => { const e = document.querySelector('[data-slot=worktree-include-missing]');"
        " return e ? (e.innerText.match(/fixtures\\/[\\w.]*\\w/g) || []) : [] })()"))
    leg.shot(f"{branch}-dialog")
    has_box = leg.eval("!!document.querySelector('[data-include-path=\".env\"]')")
    leg.record(f"{branch}_has_checkbox", has_box)
    if has_box:
        leg.record(f"{branch}_checkbox_default", leg.eval(
            "document.querySelector('[data-include-path=\".env\"]').dataset.state"))
    if approve and has_box:
        leg.click(selector='[data-include-path=".env"]')
        film.roll(1.0)
        leg.record(f"{branch}_checkbox_after_click", leg.eval(
            "document.querySelector('[data-include-path=\".env\"]').dataset.state"))
        leg.shot(f"{branch}-dialog-ticked")
    leg.click("New worktree")
    leg.wait_for("!document.querySelector('[role=dialog]')", 30, "dialog closed")
    film.roll(2.5)
    leg.shot(f"{branch}-created")
    wt = repo / ".worktrees" / branch
    leg.record(f"{branch}_worktree_exists", wt.is_dir())
    leg.record(f"{branch}_env_copied", (wt / ".env").exists())
    leg.record(f"{branch}_local_cfg_copied", (wt / "local.cfg").exists())
    leg.record(f"{branch}_tracked_kept",
               (wt / "settings.json").read_text(encoding="utf-8-sig") == '{"tracked": true}\n')
    leg.record(f"{branch}_config_linked", (wt / "config").is_symlink())
    leg.record(f"{branch}_extlink_placed", (wt / "extlink").exists() or (wt / "extlink").is_symlink())
    leg.record(f"{branch}_outside_copied", (repo / ".worktrees" / "outside").exists())
    leg.record(f"{branch}_gen_seed_placed", (wt / "gen" / "seed.txt").exists())
    notices = leg.eval(_VISIBLE_NOTICES)
    leg.record(f"{branch}_notices", notices)
    text = " ".join(notices.get("toasts") or notices.get("regionText") or [])
    leg.record(f"{branch}_notice_missing_visible", "fixtures/required.db" in text)
    leg.record(f"{branch}_notice_failed_visible", "gen/seed.txt" in text)
    leg.record(f"{branch}_notice_held_visible", ".env" in text)


def run(leg):
    leg.goto("/")
    leg.dismiss_first_run()
    for kind in ("keyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="Escape", code="Escape", windowsVirtualKeyCode=27)
    film = _Film(leg)
    repo = _repo()
    leg.record("repo", str(repo))
    film.roll(1.0)
    try:
        _pass(leg, film, repo, "skip", approve=False)
        time.sleep(3)
        leg.eval("(async () => { (await import('/src/store/notifications.ts')).$notifications.set([]); return true })()")
        _pass(leg, film, repo, "approve", approve=True)
    finally:
        film.close()
