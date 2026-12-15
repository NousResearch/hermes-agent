"""Review pane: hide whitespace-only changes in a reindented file.

Seeds a throwaway repo where ``guard.js`` is reindented AND has one condition changed, and
``spaces.js`` is only reindented. Opens Review on it, selects ``guard.js`` and shoots the raw diff.
Where the header offers "Hide whitespace changes" it then shoots the filtered diff (only the logic
edit), the per-file reveal, the whitespace-only file, and the reset.

    just desktop-rig shoot scripts/desktop_rig/scenarios/review_ignore_whitespace.py \\
        --expect "head.hidden_changed_lines=2" --expect "head.reset_changed_lines=8"

The repo lives under ``REVIEW_WS_REPO_DIR`` (default: a sibling of this run's shots), rebuilt per leg.
"""

import json
import os
import shutil
import subprocess
import time
from pathlib import Path

BEFORE = "function guard(x) {\n  if (x > 0) {\n    return x\n  }\n  return 0\n}\n"
AFTER = "function guard(x) {\n    if (x >= 0) {\n        return x\n    }\n    return 0\n}\n"

STORE = "await import('/src/store/review.ts')"


def seed_repo(root: Path) -> Path:
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    env = {**os.environ, "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull}

    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, env=env, timeout=60)

    git("init", "-q", "-b", "main")
    git("config", "user.name", "Rig")
    git("config", "user.email", "rig@example.invalid")
    (root / "guard.js").write_text(BEFORE, encoding="utf-8")
    (root / "spaces.js").write_text(BEFORE, encoding="utf-8")
    git("add", "-A")
    git("commit", "-q", "-m", "init")
    (root / "guard.js").write_text(AFTER, encoding="utf-8")
    (root / "spaces.js").write_text(BEFORE.replace("  ", "\t"), encoding="utf-8")
    return root


def changed_lines(leg) -> int:
    return leg.eval(f"""(async () => {{ const s = {STORE};
      return (s.$reviewDiff.get() || '').split('\\n').filter(l => /^[+-](?![+-])/.test(l)).length }})()""")


def select(leg, path: str) -> None:
    leg.eval(f"""(async () => {{ const s = {STORE};
      const f = s.$reviewFiles.get().find(f => f.path === {json.dumps(path)}); await s.selectReviewFile(f); return true }})()""")
    leg.wait_for(f"(async () => {{ const s = {STORE}; return !s.$reviewDiffLoading.get() }})()", 30, "diff loaded")
    time.sleep(0.8)


def run(leg):
    leg.switch_machine(None)
    leg.dismiss_first_run()
    leg.goto("/")
    leg.dismiss_first_run()
    base = Path(os.environ.get("REVIEW_WS_REPO_DIR") or leg.out_dir.parent / "review-ws-repos")
    repo = seed_repo(base / leg.name / "demo-repo")

    # Start from the pane-wide default (off) whatever a previous shoot left persisted.
    leg.eval(f"""(async () => {{ const s = {STORE};
      if (s.$reviewIgnoreWhitespace) s.$reviewIgnoreWhitespace.set(false);
      s.clearReviewSelection(); s.revealReview({json.dumps(str(repo))}); return true }})()""")
    leg.wait_for(f"(async () => {{ const s = {STORE}; return s.$reviewFiles.get().length >= 2 }})()", 60, "review files")
    select(leg, "guard.js")
    leg.wait_text("x >= 0")
    leg.record("raw_changed_lines", changed_lines(leg))
    leg.record("diff_counts", leg.dom_text('[data-slot="review-diff"] [data-slot="diff-count"]')
               or leg.eval("""(() => { const d = document.querySelector('[data-slot="review-diff"]');
                 return d ? d.innerText.split('\\n')[0] : null })()"""))
    leg.shot("1-raw")

    toggle = '[data-slot="review-ignore-whitespace"]'
    present = leg.eval(f"!!document.querySelector({json.dumps(toggle)})")
    leg.record("toggle_present", present)
    if not present:
        return

    leg.click(selector=toggle)
    leg.wait_for(f"(async () => {{ const s = {STORE}; return s.$reviewDiffWhitespaceHidden.get() && !s.$reviewDiffLoading.get() }})()",
                 30, "whitespace-hidden diff")
    time.sleep(0.8)
    leg.record("hidden_changed_lines", changed_lines(leg))
    leg.record("chip", leg.dom_text('[data-slot="review-whitespace-chip"]'))
    leg.shot("2-hidden")

    leg.click(selector='[data-slot="review-whitespace-chip"]')
    leg.wait_for(f"(async () => {{ const s = {STORE}; return !s.$reviewDiffWhitespaceHidden.get() && !s.$reviewDiffLoading.get() }})()",
                 30, "per-file reveal")
    time.sleep(0.8)
    leg.record("revealed_changed_lines", changed_lines(leg))
    leg.record("revealed_chip", leg.dom_text('[data-slot="review-whitespace-chip"]'))
    leg.shot("3-revealed")

    select(leg, "spaces.js")
    leg.record("only_whitespace", leg.dom_text('[data-slot="review-diff-empty"]'))
    leg.shot("4-only-whitespace")

    select(leg, "guard.js")
    leg.click(selector=toggle)
    leg.wait_for(f"(async () => {{ const s = {STORE}; return !s.$reviewIgnoreWhitespace.get() && !s.$reviewDiffLoading.get() }})()",
                 30, "reset")
    time.sleep(0.8)
    leg.record("reset_changed_lines", changed_lines(leg))
    leg.record("reset_chip", leg.dom_text('[data-slot="review-whitespace-chip"]'))
    leg.shot("5-reset")
