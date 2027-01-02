---
title: "Swarm Scripts"
description: "Run many agents from a Python script, in the background, and resume after a crash without redoing finished work"
---

# Swarm Scripts

A swarm script is a plain Python file that starts agents. Hermes runs it in the background, writes every finished
step to disk, and can go on after a crash or a stop without asking for finished steps again. Use it when a job has
more parts than one chat can hold: audit 200 files, check every row of a table, try an idea on each of 50 pages.

The plan and the results stay in the script and on disk. The chat that started the run gets one short report.

:::caution
The script runs with **your own rights**, like any script you or the agent start in a terminal. It is not a sandbox.
Read a script before you run it if you did not write it.
:::

## A first script

```python title="audit.py"
from pathlib import Path
from agent.swarm import agent, map_items

plan = agent("Read README.md and list the three riskiest kinds of bug in this project.", label="plan")

files = sorted(str(p) for p in Path("src").rglob("*.py"))
reviews = map_items("Review {item}. Look for these problems:\n" + plan.text, files, label="review")

found = "\n\n".join(r.text for r in reviews if r.ok)
report = agent("Merge these reviews into one list, worst first:\n" + found, label="report")
print(report.text)
```

```bash
hermes swarm run audit.py
```

Or ask in a chat: *"Write a swarm script that audits every file in src. Run it with
`hermes swarm run audit.py --wait` in the background with a notice, then read its first lines and tell me the resume
command."* The agent uses its terminal tool. The chat gets one message when the run ends.

Ask for the resume command at the start, because a background command does not show its output in the chat until it
ends. If the gateway restarts or you start a new chat with `/new`, the background command ends, and with it the run.
Hermes sends no message about that. Finished steps are kept, and the resume command goes on from there.

## Functions

| Function | What it does |
|---|---|
| `agent(prompt, label=, schema=, cwd=, toolsets=)` | Runs one agent and waits for it. |
| `map_items(template, items, pilot=3, limit=, label=, schema=, cwd=, toolsets=)` | Runs one agent per item. `{item}` is replaced by the item; when an item is a dict, `{name}` is replaced by that key. |
| `parallel([function, ...], limit=)` | Calls functions at the same time. Each may run several agents in a row, so a slow item does not hold up the others. |

Each agent returns a run with these fields:

- `ok`: whether it finished.
- `text`: its answer.
- `data`: the parsed JSON, when you passed a JSON Schema as `schema`.
- `status` and `error`: what went wrong, if anything did.
- `checks`: the commands it ran to check its work, and how they ended.
- `child_id`: the id of the agent.

A failed agent does not raise an error and does not stop the others. Check `ok` before you use an answer.

## Commands

| Command | What it does |
|---|---|
| `hermes swarm run FILE [ARGS]` | Starts a run. Put `--wait` before the file to stay until it ends. Put `--` before script arguments that start with a dash. |
| `hermes swarm status [ID]` | Shows one run, or the newest 20. `--json` for scripts. |
| `hermes swarm wait ID` | Waits for the end and prints the short report. |
| `hermes swarm stop ID` | Stops the run and every agent in it. Finished steps are kept. |
| `hermes swarm resume ID` | Goes on with the run. |

`run --wait` and `wait` exit with 0 only when the script reached its end. Failed items are listed in the report and do
not change the exit code.

Closing the CLI or TUI does not end a run. Ctrl+C during `--wait` in your shell ends only the waiting. `/stop` or `/new` in the chat
ends a run that the agent started with `--wait` in the background, because both end the chat's background processes.

## Resume

`hermes swarm resume ID` runs the script again from the top. A finished step answers at once from the record. Steps
that failed, were cut off, or never started run now.

- **If you changed the script or its input**, the first step that differs runs again, and so does everything after it.
  The report names that step.
- **If a function in a `parallel` raised an error**, the agents it had already finished keep their results.
- **If you removed a step** inside a `parallel`, everything after that `parallel` runs again.
- **If you changed a list** given to `map_items`, the items that are still in it keep their results. Only new or
  changed items run, then everything after the list.
- **A failed step counts as not finished.** It runs again, and so does everything after it.
- **A step that was cut off may already have changed files.** The report lists those steps.
- **Keep the code between steps repeatable.** It runs again on every resume. A prompt that contains the current time
  or a random number is a different prompt each time, so that step and everything after it run again.
- **Only the prompt, the options and the working folder are compared.** If an agent read a file that has changed since, its recorded
  answer is still used. Start a new run to read everything afresh.

## The pilot

`map_items` runs the first 3 items alone. If any of them fails, the run pauses and nothing else is started, so a
mistake in the template costs 3 agents and not 300. Fix the script and resume, or resume with `--skip-pilot` to run
the whole list anyway. Set the size with `pilot=`; `pilot=0` turns it off.

## Limits and approvals

Your [delegation settings](delegation.md) apply, because every agent in a run is an ordinary subagent:

- `delegation.max_concurrent_children` is the most agents the script itself has working at a time. Longer lists wait
  their turn. `limit=` in the script can only lower it.
- That number is not a limit for everything under the run. As for any subagent, it counts per parent: if your settings
  let the agents delegate, each of them can start that many subagents of its own. Two runs at once also count
  separately. Keep `delegation.max_spawn_depth` at 1 if agents must not start others.
- The agents get the tools of the place the run was started from: the `platform_toolsets` of that messaging platform
  for a chat there, of `cli` for a terminal, the TUI or Desktop. A resume keeps them, wherever you resume. A chat or
  channel with fewer tools than its platform's setting is not recognized: its run gets the platform's tools.
- `delegation.subagent_auto_approve` decides about dangerous commands. By default they are denied. Nobody is asked,
  because a run has no chat to ask in.
- A run started where nobody can approve (a cron job, `hermes chat -q`, a webhook or the API server) keeps the
  [approval rules](../security.md) of that place, whatever `subagent_auto_approve` says. A person who resumes it from a
  terminal does not change that.
- `delegation.model` and `delegation.provider` choose the model, if you set them.
- A subagent cannot start a swarm, and `hermes pause` keeps new agents from starting.

Python files beside the script can be imported. One named like a part of Hermes (`utils.py`, `tools.py`, `cron.py`)
is not found, because Hermes's own module of that name comes first. Give it another name.

## Files

Each run has a folder, `~/.hermes/swarm/ID/` (inside the agent's own home when you use several agents):

| File | Content |
|---|---|
| `results/` | One file per step, named by its place in the script. |
| `summary.md` | The short report. |
| `output.txt` | What the script printed. |
| `journal.jsonl` | The record that resume reads. |

If you use several profiles, a run belongs to the one it was started in. The commands that Hermes prints name that
profile when they need to, for example `hermes -p default swarm resume ID`.

Hermes does not delete these folders. Remove one when you no longer need it.

## When to use something else

- A few agents in one chat: [subagent delegation](delegation.md).
- Work that people and agents share over days: the [kanban board](kanban.md).
- The same prompt on a schedule: [cron](cron.md).
