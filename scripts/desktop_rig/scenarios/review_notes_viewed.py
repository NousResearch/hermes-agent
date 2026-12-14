"""Review pane: line notes bound to the diff revision, and viewed marks.

Each leg gets its own scratch git repo with four uncommitted edits. The scenario leaves a note
on an added line and on a removed line in two files, then rewrites the commented line on disk
the way an agent would and refreshes the pane. It records whether the note is flagged outdated
(head) or still pinned to the rewritten line (base), and the prompt Edit-in-composer produces.
It then marks three files viewed, changes one of them and refreshes (only the two unchanged
files stay viewed), and moves a viewed file to a new path (flagged, mark not carried).

A CDP screencast of the whole flow is saved as ``<run>/shots/<leg>-review-flow.mp4``.

    just desktop-rig shoot scripts/desktop_rig/scenarios/review_notes_viewed.py --run <id> \\
        --expect "rchead.note_stale=true" --expect "rchead.viewed_after_rewrite=2 of 4 viewed"
"""

from __future__ import annotations

import base64
import json
import shutil
import subprocess
import time
from pathlib import Path

REVIEW = "await import('/src/store/review.ts')"

FILES = {
    "src/math.ts": "export function add(a, b) {\n  return a + b\n}\n\nexport const LIMIT = 20\n",
    "src/format.ts": "export function label(n) {\n  return 'n=' + n\n}\n",
    "docs/notes.md": "# Notes\n\ndrop me\nkeep me\n",
    "src/util.ts": "export const id = x => x\n",
}

EDITS = {
    "src/math.ts": "export function add(a: number, b: number) {\n  return a + b\n}\n\nexport const LIMIT = 25\n",
    "src/format.ts": "export function label(n: number) {\n  return `n=${n}`\n}\n",
    "docs/notes.md": "# Notes\n\nkeep me\n",
    "src/util.ts": "export const id = <T>(x: T) => x\n",
}


def git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=rig", "-c", "user.email=rig@example.invalid", *args],
                   check=True, capture_output=True)


def make_repo(leg) -> Path:
    repo = Path(leg.out_dir).parent / f"repo-{leg.name}"
    shutil.rmtree(repo, ignore_errors=True)
    repo.mkdir(parents=True)
    git(repo, "init", "-q", "-b", "main")
    for rel, text in FILES.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text)
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "initial")
    for rel, text in EDITS.items():
        (repo / rel).write_text(text)
    return repo


class Recorder:
    """Collect Page.screencastFrame events off the leg's socket while the scenario drives it."""

    def __init__(self, leg):
        self.leg = leg
        self.frames: list[tuple[float, bytes]] = []
        self._recv = leg._ws.recv
        leg._ws.recv = self._tap

    def _tap(self, *args, **kwargs):
        raw = self._recv(*args, **kwargs)
        msg = json.loads(raw)
        if msg.get("method") == "Page.screencastFrame":
            params = msg["params"]
            self.frames.append((params["metadata"]["timestamp"], base64.b64decode(params["data"])))
            self.leg._ws.send(json.dumps({"id": 900000 + len(self.frames), "method": "Page.screencastFrameAck",
                                          "params": {"sessionId": params["sessionId"]}}))
        return raw

    def start(self) -> None:
        self.leg.cdp("Page.startScreencast", format="jpeg", quality=88, everyNthFrame=1)

    def hold(self, seconds: float) -> None:
        """Keep draining frames for *seconds* (the socket is only read inside cdp())."""
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.leg.eval("1")
            time.sleep(0.1)

    def stop(self, out: Path) -> str | None:
        self.leg.cdp("Page.stopScreencast")
        self.leg._ws.recv = self._recv
        if len(self.frames) < 2:
            return None
        work = out.with_suffix("")
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir()
        lines = ["ffconcat version 1.0"]
        for i, (stamp, data) in enumerate(self.frames):
            name = f"f{i:05d}.jpg"
            (work / name).write_bytes(data)
            nxt = self.frames[i + 1][0] if i + 1 < len(self.frames) else stamp + 1.5
            lines += [f"file {name}", f"duration {max(0.04, min(nxt - stamp, 4.0)):.3f}"]
        lines.append(f"file f{len(self.frames) - 1:05d}.jpg")
        (work / "list.ffconcat").write_text("\n".join(lines) + "\n")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", "list.ffconcat",
                        "-vf", "fps=30,scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p", "-c:v", "libx264",
                        "-preset", "slow", "-crf", "18", "-movflags", "+faststart", str(out)],
                       check=True, cwd=work)
        shutil.rmtree(work, ignore_errors=True)
        return str(out)


def press_selector(leg, selector: str, *, shift: bool = False) -> None:
    point = leg.eval(f"""(() => {{ const e = document.querySelector({json.dumps(selector)}); if (!e) return null;
        e.scrollIntoView({{block: 'center'}}); const r = e.getBoundingClientRect(); return [r.x + 30, r.y + r.height / 2] }})()""")
    if point is None:
        raise RuntimeError(f"[{leg.name}] no {selector}")
    for kind in ("mouseMoved", "mousePressed", "mouseReleased"):
        leg.cdp("Input.dispatchMouseEvent", type=kind, x=point[0], y=point[1], button="left", clickCount=1,
                modifiers=8 if shift else 0)
    time.sleep(0.5)


def open_file(leg, rel: str) -> None:
    name = rel.rsplit("/", 1)[-1]
    point = leg.wait_for(f"""(() => {{ const e = [...document.querySelectorAll('[data-slot="review-pane"] [aria-selected]')]
        .find(e => e.getBoundingClientRect().width > 0 && e.innerText.split('\\n')[0].trim() === {json.dumps(name)});
        if (!e) return null; const r = e.getBoundingClientRect(); return [r.x + 40, r.y + r.height / 2] }})()""",
                         15, f"review row {name}")
    for kind in ("mouseMoved", "mousePressed", "mouseReleased"):
        leg.cdp("Input.dispatchMouseEvent", type=kind, x=point[0], y=point[1], button="left", clickCount=1)
    leg.wait_for(f"(async () => {{ const r = {REVIEW}; return r.$reviewSelectedPath.get() === {json.dumps(rel)}"
                 f" && !r.$reviewDiffLoading.get() && !!r.$reviewDiff.get() }})()", 20, f"{rel} diff")
    time.sleep(0.8)


def comment(leg, rel: str, key: str, body: str, *, extend_to: str | None = None) -> None:
    open_file(leg, rel)
    press_selector(leg, f'[data-review-line="{key}"]')
    if extend_to:
        press_selector(leg, f'[data-review-line="{extend_to}"]', shift=True)
    leg.wait_for("!!document.querySelector('[data-slot=\"review-pane\"] textarea')", 10, "comment editor")
    leg.eval("document.querySelector('[data-slot=\"review-pane\"] textarea').focus()")
    for ch in body:  # typed, so the recording shows it
        leg.cdp("Input.insertText", text=ch)
        time.sleep(0.02)
    for kind in ("rawKeyDown", "keyUp"):
        leg.cdp("Input.dispatchKeyEvent", type=kind, key="Enter", code="Enter", windowsVirtualKeyCode=13, modifiers=2)
    time.sleep(0.6)


def refresh(leg) -> None:
    leg.click(selector='[data-slot="review-pane"] button[aria-label="Refresh tree"]')
    time.sleep(2.0)


def run(leg):
    leg.switch_machine(None)
    leg.dismiss_first_run()
    leg.goto("/")
    repo = make_repo(leg)
    rec = Recorder(leg)
    rec.start()

    # Fresh pane per attempt (a re-shoot reuses the running app): close it, forget marks from
    # an earlier attempt where the build has them, then reveal it on this leg's repo.
    leg.eval(f"""(async () => {{ const r = {REVIEW}; r.closeReview(); r.$reviewScope.set('uncommitted');
        try {{ (await import('/src/store/review-viewed.ts')).$reviewViewedMarks.set({{}}) }} catch {{}}
        r.revealReview({json.dumps(str(repo))}); return true }})()""")
    leg.wait_for(f"(async () => {{ const r = {REVIEW}; return r.$reviewFiles.get().length === 4 }})()", 30, "4 changed files")
    rec.hold(1.0)

    # Notes on an added line, a removed line in another file, and (head) a 2-line range.
    comment(leg, "src/math.ts", "new:2", "Guard against NaN here.")
    comment(leg, "docs/notes.md", "old:3", "Why drop this line?")
    comment(leg, "src/format.ts", "new:1", "Return type, please.", extend_to="new:2")
    open_file(leg, "src/math.ts")
    rec.hold(1.0)
    leg.shot("notes")

    # The agent rewrites the commented line while the notes are pending.
    (repo / "src/math.ts").write_text(EDITS["src/math.ts"].replace("  return a + b", "  return Number(a) + Number(b)"))
    refresh(leg)
    rec.hold(1.5)
    notes = leg.eval(f"(async () => {{ const r = {REVIEW}; return r.$reviewComments.get()"
                     f".map(c => [c.path, c.line, c.endLine ?? null, !!c.stale]) }})()")
    leg.record("notes", json.dumps(notes))
    leg.record("note_stale", str(bool(notes and notes[0][3])).lower())
    leg.record("diff_shows_rewrite", str(bool(leg.eval(f"(async () => ({REVIEW}).$reviewDiff.get()"
                                                       f".includes('Number(a)'))()"))).lower())
    leg.record("outdated_badges", leg.eval("document.querySelectorAll('[data-review-comment-stale]').length"))
    leg.shot("after-rewrite")

    leg.click(selector='[data-slot="review-pane"] button[aria-label="Edit in composer instead of sending"]')
    leg.wait_for("[...document.querySelectorAll('[contenteditable=\"true\"]')].some(e => e.innerText.includes('review comments'))",
                 15, "prompt in composer")
    rec.hold(1.5)
    leg.record("prompt", leg.eval("[...document.querySelectorAll('[contenteditable=\"true\"]')]"
                                  ".map(e => e.innerText).find(t => t.includes('review comments'))"))
    leg.shot("prompt-in-composer")

    # Viewed marks: three files read, one of them changes, one moves.
    has_viewed = leg.eval(f"(async () => 'toggleReviewViewed' in ({REVIEW}))()")
    leg.record("has_viewed", str(bool(has_viewed)).lower())
    if has_viewed:
        for rel in ("src/math.ts", "src/format.ts", "src/util.ts"):
            open_file(leg, rel)
            leg.click(selector="[data-review-viewed-toggle]")
            rec.hold(0.4)
        leg.record("viewed_before", leg.dom_text("[data-review-viewed-progress] span"))
        leg.shot("viewed-3")

        (repo / "src/format.ts").write_text(EDITS["src/format.ts"] + "export const SEP = ', '\n")
        refresh(leg)
        rec.hold(1.0)
        leg.record("viewed_after_rewrite", leg.dom_text("[data-review-viewed-progress] span"))
        leg.shot("viewed-after-rewrite")

        leg.click(selector="[data-review-viewed-progress] button")
        rec.hold(1.0)
        leg.record("next_unviewed", leg.eval(f"(async () => ({REVIEW}).$reviewSelectedPath.get())()"))

        git(repo, "add", "-A")
        git(repo, "mv", "src/util.ts", "src/identity.ts")
        refresh(leg)
        rec.hold(1.0)
        leg.record("renamed_flags", leg.eval("document.querySelectorAll('[data-review-viewed-renamed]').length"))
        leg.shot("viewed-rename")

    video = rec.stop(Path(leg.out_dir) / f"{leg.name}-review-flow.mp4")
    leg.record("video", video)
