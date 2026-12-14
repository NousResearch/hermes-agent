"""Review pane: line notes bound to the diff revision, a chosen batch sent to the chat, viewed marks.

Each leg gets its own scratch git repo (with a local bare "origin") on branch ``feat/review-a``
and four uncommitted edits. The scenario leaves a note on an added line, a removed line in
another file and a two-line range, then rewrites the commented line on disk the way an agent
would and refreshes the pane: head flags that note Outdated, base keeps it pinned to the new
code. It holds one note back (head), sends the rest to the owning chat and waits for the
model's reply; the held note stays listed.

Viewed marks (legs that have them) run in the Branch scope: mark three files, close the pane,
force-push an amended branch from a second clone, fetch it and reopen (only the files whose
blob pair is unchanged stay viewed), jump to the next unviewed file, move a viewed file
(flagged, mark not carried), then check out a second branch with identical content (nothing
viewed there) and come back (marks return). Nothing leaves the scratch repos.

A CDP screencast of the whole flow is saved as ``<run>/shots/<leg>-review-flow.mp4``.

    just desktop-rig shoot scripts/desktop_rig/scenarios/review_notes_viewed.py --run <id> \\
        --expect "rchead.note_stale=true" --expect "rchead.viewed_after_force_push=2 of 4 viewed" \\
        --expect "rchead.sent_has_held=false" --expect "rchead.renamed_flags=1" \\
        --expect "rchead.viewed_other_branch_count=0"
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
                   check=True, capture_output=True, timeout=60)


def make_repo(leg) -> Path:
    root = Path(leg.out_dir).parent / f"repo-{leg.name}"
    shutil.rmtree(root, ignore_errors=True)
    origin, repo = root / "origin.git", root / "work"
    root.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(origin)], check=True, capture_output=True, timeout=60)
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    for rel, text in FILES.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text, encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "initial")
    git(repo, "remote", "add", "origin", str(origin))
    git(repo, "push", "-q", "origin", "main")
    git(repo, "checkout", "-q", "-b", "feat/review-a")
    for rel, text in EDITS.items():
        (repo / rel).write_text(text, encoding="utf-8")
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
        (work / "list.ffconcat").write_text("\n".join(lines) + "\n", encoding="utf-8")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", "list.ffconcat",
                        "-vf", "fps=30,scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p", "-c:v", "libx264",
                        "-preset", "slow", "-crf", "18", "-movflags", "+faststart", str(out)],
                       check=True, cwd=work, timeout=300)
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


def note_rows(leg):
    return leg.eval(f"(async () => {{ const r = {REVIEW}; return r.$reviewComments.get()"
                    f".map(c => [c.path, c.line, c.endLine ?? null, !!c.stale, !!c.held]) }})()")


def send_batch(leg, rec) -> None:
    """Hold the docs/notes.md note back (where the build can), send the rest, wait for the reply."""
    held = leg.eval("""(() => { const row = [...document.querySelectorAll('[data-slot="review-pane"] [role="checkbox"]')]
        .find(b => b.closest('div.group')?.innerText.includes('docs/notes.md')); if (!row) return false; row.click(); return true })()""")
    leg.record("held_one", str(bool(held)).lower())
    rec.hold(0.8)
    leg.record("batch_label", leg.eval("""(() => [...document.querySelectorAll('[data-slot="review-pane"] span')]
        .map(e => e.innerText).find(t => /comment/.test(t) && /\\d/.test(t)) ?? '')()"""))
    leg.shot("batch")
    before = leg.eval("document.querySelectorAll('[data-role=\"assistant\"]').length")
    leg.eval("""[...document.querySelectorAll('[data-slot="review-pane"] button')]
        .find(b => b.innerText.trim() === 'Send comments to Hermes').click()""")
    leg.wait_for("""[...document.querySelectorAll('[data-role="user"]')].some(e => e.innerText.includes('review comments'))""",
                 30, "batch in the chat")
    # The pending row ("Waiting for …") counts as an assistant row; wait for the answer itself.
    leg.wait_for(f"""(() => {{ const rows = document.querySelectorAll('[data-role="assistant"]');
        const text = rows[rows.length - 1]?.innerText.trim() ?? '';
        return rows.length > {before} && !!text && !text.startsWith('Waiting for') }})()""", 90, "model reply")
    rec.hold(2.0)
    sent = leg.eval("""[...document.querySelectorAll('[data-role="user"]')].map(e => e.innerText)
        .filter(t => t.includes('review comments')).pop() ?? ''""")
    leg.record("sent_prompt", sent)
    leg.record("sent_has_math", str("src/math.ts:2" in sent).lower())
    leg.record("sent_has_held", str("docs/notes.md" in sent).lower())
    leg.record("reply", leg.eval("[...document.querySelectorAll('[data-role=\"assistant\"]')].pop()?.innerText ?? ''"))
    leg.record("notes_after_send", json.dumps(note_rows(leg)))
    leg.shot("sent")


def viewed_text(leg) -> str:
    """The pane's "N of M viewed" line; the line is hidden while nothing is viewed."""
    return leg.dom_text("[data-review-viewed-progress] span") if leg.eval(
        "!!document.querySelector('[data-review-viewed-progress] span')") else "none viewed"


def reload_list(leg, repo: Path) -> None:
    leg.eval(f"""(async () => {{ await (await import('/src/store/coding-status.ts')).refreshRepoStatus({json.dumps(str(repo))});
        const r = {REVIEW}; await r.refreshReview(); await r.refreshShipInfo(); return true }})()""")
    time.sleep(2.0)


def viewed_flow(leg, rec, repo: Path) -> None:
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "review edits")
    git(repo, "push", "-q", "origin", "feat/review-a")
    leg.eval(f"(async () => {{ const r = {REVIEW}; r.$reviewScope.set('branch'); return true }})()")
    reload_list(leg, repo)
    leg.wait_for(f"(async () => ({REVIEW}).$reviewFiles.get().length === 4)()", 30, "4 branch files")
    for rel in ("src/math.ts", "src/format.ts", "src/util.ts"):
        open_file(leg, rel)
        leg.wait_for("!document.querySelector('[data-review-viewed-toggle]')?.disabled", 10, f"{rel} viewed toggle")
        leg.click(selector="[data-review-viewed-toggle]")
        rec.hold(0.4)
    leg.record("viewed_before", viewed_text(leg))
    leg.shot("viewed-3")

    # Pane closed; someone amends format.ts and force-pushes; we fetch it and reopen.
    leg.eval(f"(async () => {{ ({REVIEW}).closeReview(); return true }})()")
    other = repo.parent / "other"
    shutil.rmtree(other, ignore_errors=True)
    subprocess.run(["git", "clone", "-q", "-b", "feat/review-a", str(repo.parent / "origin.git"), str(other)],
                   check=True, capture_output=True, timeout=60)
    (other / "src/format.ts").write_text(EDITS["src/format.ts"] + "export const SEP = ', '\n", encoding="utf-8")
    git(other, "commit", "-qam", "review edits (amended)", "--amend")
    git(other, "push", "-q", "--force", "origin", "feat/review-a")
    git(repo, "fetch", "-q", "origin")
    git(repo, "reset", "-q", "--hard", "origin/feat/review-a")
    rec.hold(0.5)
    leg.eval(f"(async () => {{ ({REVIEW}).revealReview({json.dumps(str(repo))}); return true }})()")
    leg.wait_for(f"(async () => ({REVIEW}).$reviewFiles.get().length === 4)()", 30, "4 branch files after force-push")
    reload_list(leg, repo)
    rec.hold(1.0)
    leg.record("viewed_after_force_push", viewed_text(leg))
    leg.record("viewed_paths", json.dumps(sorted(leg.eval(f"(async () => [...({REVIEW}).$reviewViewedPaths.get()])()"))))
    leg.shot("viewed-after-force-push")

    leg.click(selector="[data-review-viewed-progress] button")
    rec.hold(1.0)
    leg.record("next_unviewed", leg.eval(f"(async () => ({REVIEW}).$reviewSelectedPath.get())()"))

    # A viewed file moves: same content under a new path is flagged, the mark is not carried.
    git(repo, "mv", "src/util.ts", "src/identity.ts")
    git(repo, "commit", "-qm", "move util")
    reload_list(leg, repo)
    rec.hold(1.0)
    leg.record("renamed_flags", leg.eval("document.querySelectorAll('[data-review-viewed-renamed]').length"))
    leg.record("viewed_after_move", viewed_text(leg))
    leg.shot("viewed-rename")

    # Another branch (another PR) with identical content in the same worktree starts unread.
    git(repo, "checkout", "-q", "-b", "feat/review-b")
    reload_list(leg, repo)
    rec.hold(1.0)
    leg.record("viewed_other_branch", viewed_text(leg))
    leg.record("viewed_other_branch_count", leg.eval(f"(async () => ({REVIEW}).$reviewViewedPaths.get().size)()"))
    leg.shot("viewed-other-branch")
    git(repo, "checkout", "-q", "feat/review-a")
    reload_list(leg, repo)
    rec.hold(1.0)
    leg.record("viewed_back_on_branch", viewed_text(leg))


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
        r.clearReviewComments?.();
        try {{ (await import('/src/store/review-viewed.ts')).$reviewViewedMarks.set({{}}) }} catch {{}}
        r.revealReview({json.dumps(str(repo))}); return true }})()""")
    leg.wait_for(f"(async () => {{ const r = {REVIEW}; return r.$reviewFiles.get().length === 4 }})()", 30, "4 changed files")
    rec.hold(1.0)

    commentable = leg.eval(f"(async () => 'addReviewComment' in ({REVIEW}))()")
    leg.record("commentable", str(bool(commentable)).lower())
    if not commentable:
        open_file(leg, "src/math.ts")
        leg.shot("pane")
        leg.record("video", rec.stop(Path(leg.out_dir) / f"{leg.name}-review-flow.mp4"))
        return

    # Notes on an added line, a removed line in another file, and a 2-line range.
    comment(leg, "src/math.ts", "new:2", "Guard against NaN here.")
    comment(leg, "docs/notes.md", "old:3", "Why drop this line?")
    comment(leg, "src/format.ts", "new:1", "Return type, please.", extend_to="new:2")
    open_file(leg, "src/math.ts")
    rec.hold(1.0)
    leg.shot("notes")

    # The agent rewrites the commented line while the notes are pending.
    (repo / "src/math.ts").write_text(EDITS["src/math.ts"].replace("  return a + b", "  return Number(a) + Number(b)"),
                                    encoding="utf-8")
    refresh(leg)
    rec.hold(1.5)
    notes = note_rows(leg)
    leg.record("notes", json.dumps(notes))
    leg.record("note_stale", str(bool(notes and notes[0][3])).lower())
    leg.record("diff_shows_rewrite", str(bool(leg.eval(f"(async () => ({REVIEW}).$reviewDiff.get()"
                                                       f".includes('Number(a)'))()"))).lower())
    leg.record("outdated_badges", leg.eval("document.querySelectorAll('[data-review-comment-stale]').length"))
    leg.shot("after-rewrite")

    send_batch(leg, rec)

    has_viewed = leg.eval(f"(async () => 'toggleReviewViewed' in ({REVIEW}))()")
    leg.record("has_viewed", str(bool(has_viewed)).lower())
    if has_viewed:
        viewed_flow(leg, rec, repo)

    video = rec.stop(Path(leg.out_dir) / f"{leg.name}-review-flow.mp4")
    leg.record("video", video)
