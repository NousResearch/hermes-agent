"""``/implement`` — carry out a saved ``/plan`` file as the next normal turn.

Same pattern as ``/plan``: no engine, no model-tool footprint, and the prompt is a normal user turn
(system prompt and history untouched, prompt-cache safe). The agent opens the plan with its own file
tools, exactly as ``/plan`` saved it: those already work in the session's directory and on its backend
(local, ssh, docker, ...). Resolving the file here instead would read this host's disk.
"""

from __future__ import annotations

_IMPLEMENT_RULES = """\
For this turn, you are in IMPLEMENT MODE: carry out a saved plan the user approved.

- The plan is the user's approved spec. Follow its steps in order; do not
  re-plan, widen scope, or skip its verification steps.
- Work step by step. After each step, run the step's own verification
  command and check the result before moving on.
- If a step is impossible as written (a path moved, a command fails for a
  reason the plan did not anticipate), make the smallest change that keeps
  the plan's intent, and say what you changed and why.
- Stop and ask the user before anything the plan does not cover that is
  destructive or leaves the workspace (deleting data, pushing, deploying,
  sending messages, spending money).
- Finish with a short report: each step done or not, the verification
  output that proves it, and anything left open.
"""

_OPEN_THE_PLAN = """\
Open the plan with your file tools before anything else:
- If the user named a file path, read that file.
- If the user named part of a file name, use the newest matching plan in
  `.hermes/plans/`.
- If the user named nothing, use the plan last saved in this conversation;
  if there is none, the newest one in `.hermes/plans/` (names start with a
  timestamp).

Pass `.hermes/plans` to `search_files` as that relative path, never expanded:
it resolves in the directory the session is in now, which may differ from the
launch directory in your system prompt. Carry the plan out in that directory.

Read all of it (page through a long file) and tell the user which file you
are implementing before the first step. If there is no such plan, say so and
suggest `/plan <task>`; do not improvise one.
"""


def build_implement_prompt(plan: str = "") -> str:
    """Build the implement-mode prompt; ``plan`` is the path or name fragment typed after ``/implement``."""
    plan = (plan or "").strip()
    named = f"Plan to implement:\n{plan}\n" if plan else "No plan was named with /implement.\n"
    return "[/implement — implement mode]\n\n" + _IMPLEMENT_RULES + "\n" + named + "\n" + _OPEN_THE_PLAN
