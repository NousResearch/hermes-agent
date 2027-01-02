---
title: "Score Races"
description: "Let fresh agents try to beat one score. Hermes runs the score itself and keeps the best result."
---

# Score Races (`hermes swarm race`)

Use a race when you can measure what you want: a benchmark time, an eval score, a file size, a test that must pass. Agents make attempts, Hermes measures each one with your command, and the best result that holds up is left on a git branch for you.

```bash
cd my-project
hermes swarm race "Make parse() faster without changing its output" \
  --score "python3 bench.py" --lower --lanes 2 --rounds 4
```

```
Race 3f2a91. Lanes: 2. Rounds in each lane: 4. Scoreboard: hermes swarm race --board 3f2a91
Attempts may not change: bench.py
Start: 97.1 / 96.4
#2, lane 2: new best. Score: 41.9 / 42.3. cached the compiled pattern
#1, lane 1: rejected. Score: -. lowered the input size | changed protected files: bench.py
```

## The score command

The command must do one of these:

| Flag | The command must |
|---|---|
| `--higher` | Print a number on its last line. Higher is better. |
| `--lower` | The same, but lower is better. |
| `--pass` | Exit with code 0 when it passes. The race ends at the first pass that repeats. |

The last line may have words or a unit around the number (`score: 41.9 ms`), but only one number. Exit with another code when the result is wrong. A fast function that returns wrong answers then gets no score. Hermes runs the command twice on your starting point before any agent starts, and does not start if it gets no score.

Commit the score script first. Hermes runs it from the folder you started in, in a fresh checkout of each attempt, so files that git ignores are missing there. List the ones it needs (a data file, `node_modules`) in [`.worktreeinclude`](../configuration.mdx). Files that git tracks always come from git, even when they are on that list.

:::caution
The checkout is a clean copy only if `.worktreeinclude` lists no folders. A listed file is copied. A listed **folder is a link to your own folder**, in every attempt and every measurement. What the score command or an agent writes there changes your files, and the next attempt sees it. The race prints these folders when it starts. Let the score command write its output somewhere else, such as a temporary folder.
:::

The command gets the same environment as the agent's terminal: API keys are held back unless you allow them with `terminal.env_passthrough`.

## What an attempt may not change

Every file of the repository that the score command names is protected, and the race prints the list before it starts. This works for the usual forms: `python3 bench.py; echo done`, `pytest tests/test_speed.py::test_fast`, `python3 -m tools.bench`, `tests/test_*.py`, `cd bench && python3 run.py`. Hermes cannot see what a named script, `make` target or `npm` script calls in turn: name those files with `--protect PATH`, as well as test data.

The race does not start when the command names a repository file by its full path, because that would score your own copy and not the attempt's: write the path relative to the folder you are in. It also does not start when Hermes sees the name of a repository file but cannot tell which one runs.

A folder the command works in (`cd bench`, `pytest tests`) is protected as a whole. To let attempts change it, add `--editable bench`; files the command names in it stay protected.

An attempt that changes a protected file is rejected and stays on the scoreboard as rejected.

If the command names the file you want improved, as in `--score "python3 slow.py"`, add `--editable slow.py`.

This catches an agent that edits the scorer. It does not catch every trick: code under test runs inside your score command, so let the script check the result too, not only the time.

## Lanes and rounds

- **Rounds** run one after another. Each starts a new agent with no memory of the earlier conversations. It gets your goal, the files of the best result so far, and one line for each earlier attempt with its score.
- **Lanes** run at the same time. A lane does not wait for a slower one. It takes the best result of any lane as its next start.

One lane is a good first choice, and the right one when you measure time: agents working in other lanes load the same computer. More lanes give you more different ideas in the same time and use more tokens. In one [published comparison](https://www.paradigm3.org/research/swarms/) on one family of tasks, a single agent restarted eight times scored higher than a team of eight and than one long session, at the same token budget. Your task may behave differently.

## When a result counts as better

Scores are noisy, so Hermes measures a promising attempt a second time. Both readings must beat every reading of the best so far. The scoreboard shows both. An attempt that wins once and loses once is listed as "not confirmed". A real gain smaller than the noise is missed for the same reason; make the score steadier, for example by taking the fastest of several runs. If the first run of a new version is always slow (a cold start), warm up inside the score command and report the later reading: otherwise the rule misses most real gains.

With `--pass`, a check that passes once and fails once on your starting point is refused before any agent starts.

## When it stops

A race ends when one of these happens, and it says which:

- a confirmed result reaches `--target NUMBER`
- every lane has used its `--rounds` (default 5)
- `--patience` rounds passed without a better result (default 3)
- you press Ctrl-C, close the terminal (unless it was started with `nohup`), or end the process. That stops every agent and the running score, and removes their worktrees.

Each time the best result so far is kept.

If the process ends with no chance to clean up (`SIGKILL`, a power cut), up to two worktrees per lane stay in `.worktrees/`, named `subagent-race-ID-…`. The [worktree sweep](../git-worktrees.md#stale-worktree-sweep-and-restore) removes them once they have been idle for 24 hours. It runs every 6 hours while the gateway runs, and when you start `hermes -w` in that repository. Unfinished work is archived first.

## The result

The best result is the branch `hermes-race/ID`. Each attempt is one commit on top of the result it started from, made by Hermes from the files the agent left. Ignored files and untracked entries of `.worktreeinclude` are never in it, so a merge leaves those of yours alone. Hermes does not merge it and does not touch the branch you are on. Every other attempt that changed something keeps its own branch, named on the scoreboard. Delete them when you no longer need them:

```bash
git diff main hermes-race/3f2a91      # look
git merge hermes-race/3f2a91          # take it
git branch --list '*race-3f2a91*' --format='%(refname:short)' | xargs git branch -D
```

`hermes swarm race --board` prints the scoreboard of the newest race from any terminal, while it runs or later. `--board ID` prints an older one. The exit code is 0 when there is a better result and 1 when there is none.

## From a chat

In the terminal, in Desktop or on a messaging app, ask the agent to run `hermes swarm race` with your goal and score command, in the background. It can read the scoreboard for you while the race runs. A subagent cannot start a race.

## Good to know

- It needs git and the local terminal backend, because each attempt is a worktree on this computer.
- The agents are [subagents](./delegation.md): the same model route, tools and limits apply. No one is there to approve a risky command, so it is denied unless you set `delegation.subagent_auto_approve`.
- The agents get the tools of the place the race was started from: the `platform_toolsets` of that messaging platform for a chat there, of `cli` for a terminal, the TUI or Desktop.
- No more agents run at once than `delegation.max_concurrent_children` allows.
- Your uncommitted changes are not in the race. It starts from your last commit.
- Hermes adds `.worktrees/` to the repository's `.gitignore` if it is missing.

## Options

| Option | Default | Meaning |
|---|---|---|
| `--score COMMAND` | required | The command that measures an attempt |
| `--higher`, `--lower`, `--pass` | one is required | What a better result is |
| `--lanes N` | 1 | Agents at the same time |
| `--rounds N` | 5 | Attempts in each lane |
| `--patience N` | 3 | Rounds without a better result before it stops |
| `--target NUMBER` | none | Stop when a confirmed score reaches this |
| `--protect PATH` | none | A file or folder no attempt may change. Repeat for more |
| `--editable PATH` | none | A file named in the score command that attempts may change. Repeat for more |
| `--score-timeout SECONDS` | 1800 | The longest one measurement may take |
| `--board [ID]` | newest | Print a scoreboard and exit |
