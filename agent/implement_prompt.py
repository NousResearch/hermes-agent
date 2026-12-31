"""``/implement`` — carry out a saved ``/plan`` file as the next normal turn.

Same pattern as ``/plan``: no engine, no model-tool footprint, and the prompt is a normal user turn
(system prompt and history untouched, prompt-cache safe). The agent opens the plan with its own file
tools, exactly as ``/plan`` saved it: those already work in the session's directory and on its backend
(local, ssh, docker, ...). Resolving the file here instead would read this host's disk.
"""

from __future__ import annotations

_IMPLEMENT_RULES = """\
For this turn, you are in IMPLEMENT MODE: carry out a saved plan the user approved.

- An approved plan is the user's approved spec. Follow its steps in order; do not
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

_PICK_THE_PLAN = """\
First settle which plan to implement. Take the first case that fits:
1. The user typed a file path or a complete file name: they chose that file.
   It is approved.
2. A plan was saved earlier in this conversation (and its name contains what
   the user typed, if anything): the last such plan is approved.
3. Otherwise look in `.hermes/plans/` for the newest file, or the newest whose
   name contains what the user typed (names start with a timestamp). Other
   chats and people can save plans there, so this one is NOT approved. Do not
   open it or describe it. Reply with its full path, ask whether to implement
   that file, and end your turn: no step, no other tool call. Implement it
   under these rules only after the user says yes in a later message.
If nothing fits, say so and suggest `/plan <task>`; do not improvise a plan.

Pass `.hermes/plans` to `search_files` as that relative path, never expanded:
it resolves in the directory the session is in now, which may differ from the
launch directory in your system prompt.

Once a plan is approved, read all of it with your file tools (page through a
long file) and tell the user which file you are implementing before the first
step. Work in the directory that contains its `.hermes/plans/`; for a plan
stored elsewhere, in the directory the session is in now.
"""


def build_implement_prompt(plan: str = "") -> str:
    """Build the implement-mode prompt; ``plan`` is the path or name fragment typed after ``/implement``."""
    plan = (plan or "").strip()
    named = f"Plan to implement:\n{plan}\n" if plan else "No plan was named with /implement.\n"
    return "[/implement — implement mode]\n\n" + _IMPLEMENT_RULES + "\n" + named + "\n" + _PICK_THE_PLAN
