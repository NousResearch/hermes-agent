---
sidebar_position: 3
sidebar_label: "Git Worktrees"
title: "Git Worktrees"
description: "Run multiple Hermes agents safely on the same repository using git worktrees and isolated checkouts"
---

# Git Worktrees

Hermes Agent is often used on large, long‑lived repositories. When you want to:

- Run **multiple agents in parallel** on the same project, or
- Keep experimental refactors isolated from your main branch,

Git **worktrees** are the safest way to give each agent its own checkout without duplicating the entire repository.

This page shows how to combine worktrees with Hermes so each session has a clean, isolated working directory.

## Why Use Worktrees with Hermes?

Hermes treats the **current working directory** as the project root:

- CLI: the directory where you run `hermes` or `hermes chat`
- Messaging gateways: the directory set by `terminal.cwd` in `~/.hermes/config.yaml`

If you run multiple agents in the **same checkout**, their changes can interfere with each other:

- One agent may delete or rewrite files the other is using.
- It becomes harder to understand which changes belong to which experiment.

With worktrees, each agent gets:

- Its **own branch and working directory**
- Its **own Checkpoint Manager history** for `/rollback`

See also: [Checkpoints and /rollback](./checkpoints-and-rollback.md).

## Quick Start: Creating a Worktree

### From inside a session: `/worktree new`

The fastest path (inspired by Copilot CLI's `/worktree new`): from an
interactive CLI session, run

```
/worktree new my-experiment
```

Hermes creates `.worktrees/my-experiment/` inside the repo (branch
`hermes/my-experiment`, based on the freshly-fetched remote tip unless
`worktree_sync: false`), and retargets the session's terminal and file tools
into it — no restart needed. Omit the name to get a random `hermes-<id>`
tree. `/worktree` alone shows the active tree; `/worktree list` lists all of
them. On exit a clean, pushed tree is removed; a tree with uncommitted changes
or unpushed commits triggers the same keep / archive / remove question as
`hermes -w`. On a nearly full disk it refuses instead (see
[When the disk is nearly full](#when-the-disk-is-nearly-full)); `/worktree new --anyway [name]` creates the tree regardless.

### Manually with git

From your main repository (containing `.git/`), create a new worktree for a feature branch:

```bash
# From the main repo root
cd /path/to/your/repo

# Create a new branch and worktree in ../repo-feature
git worktree add ../repo-feature feature/hermes-experiment
```

This creates:

- A new directory: `../repo-feature`
- A new branch: `feature/hermes-experiment` checked out in that directory

Now you can `cd` into the new worktree and run Hermes there:

```bash
cd ../repo-feature

# Start Hermes in the worktree
hermes
```

Hermes will:

- See `../repo-feature` as the project root.
- Use that directory for context files, code edits, and tools.
- Use a **separate checkpoint history** for `/rollback` scoped to this worktree.

## Running Multiple Agents in Parallel

You can create multiple worktrees, each with its own branch:

```bash
cd /path/to/your/repo

git worktree add ../repo-experiment-a feature/hermes-a
git worktree add ../repo-experiment-b feature/hermes-b
```

In separate terminals:

```bash
# Terminal 1
cd ../repo-experiment-a
hermes

# Terminal 2
cd ../repo-experiment-b
hermes
```

Each Hermes process:

- Works on its own branch (`feature/hermes-a` vs `feature/hermes-b`).
- Writes checkpoints under a different shadow repo hash (derived from the worktree path).
- Can use `/rollback` independently without affecting the other.

This is especially useful when:

- Running batch refactors.
- Trying different approaches to the same task.
- Pairing CLI + gateway sessions against the same upstream repo.

## Cleaning Up Worktrees Safely

When you are done with an experiment:

1. Decide whether to keep or discard the work.
2. If you want to keep it:
   - Merge the branch into your main branch as usual.
3. Remove the worktree:

```bash
cd /path/to/your/repo

# Remove the worktree directory and its reference
git worktree remove ../repo-feature
```

Notes:

- `git worktree remove` will refuse to remove a worktree with uncommitted changes unless you force it.
- Removing a worktree does **not** automatically delete the branch; you can delete or keep the branch using normal `git branch` commands.
- Hermes checkpoint data under `~/.hermes/checkpoints/` is not automatically pruned when you remove a worktree, but it is usually very small.

## Best Practices

- **One worktree per Hermes experiment**
  - Create a dedicated branch/worktree for each substantial change.
  - This keeps diffs focused and PRs small and reviewable.
- **Name branches after the experiment**
  - e.g. `feature/hermes-checkpoints-docs`, `feature/hermes-refactor-tests`.
- **Commit frequently**
  - Use git commits for high‑level milestones.
  - Use [checkpoints and /rollback](./checkpoints-and-rollback.md) as a safety net for tool‑driven edits in between.
- **Avoid running Hermes from the bare repo root when using worktrees**
  - Prefer the worktree directories instead, so each agent has a clear scope.

## Using `hermes -w` (Automatic Worktree Mode)

Hermes has a built‑in `-w` flag that **automatically creates a disposable git worktree** with its own branch. You don't need to set up worktrees manually — just `cd` into your repo and run:

```bash
cd /path/to/your/repo
hermes -w
```

Hermes will:

- Create a temporary worktree under `.worktrees/` inside your repo.
- Check out an isolated branch (e.g. `hermes/hermes-<hash>`).
- Run the full CLI session inside that worktree.

Hermes checks the worktree out without running the repository's own git configuration: its hooks, `core.fsmonitor` and clean/smudge filters are off for that checkout, as they are for the worktrees Hermes creates for kanban tasks and subagents. A repository that stores files through Git LFS gets pointer files there; run `git lfs pull` inside the worktree if the session needs their contents.

This is the easiest way to get worktree isolation. You can also combine it with a single query:

```bash
hermes -w -z "Fix issue #123"
```

For parallel agents, open multiple terminals and run `hermes -w` in each — every invocation gets its own worktree and branch automatically.

### When the disk is nearly full

Hermes does not create a new worktree when the disk holding `.worktrees/` would be left with less
than `worktree_min_free_gb` (default 2 GB) free plus twice the checkout's size. It says how much is
free and what a new tree needs, then lists the ways past it. Measuring downloads nothing: in a
partial clone (`--filter=blob:none`) a file whose contents were never fetched is counted at the
average size of the files that were. Below `worktree_min_free_gb` alone it refuses without
measuring.

- `hermes -w` and `hermes --tui -w` on a terminal ask what to do: **[1] Free space now** runs
  `hermes worktree prune --emergency` (below) and measures again, **[2] Create the worktree anyway**
  (this time only), **[3] Cancel** (also Enter, Ctrl-C and end of input). Without a terminal the
  launch prints the refusal and exits with status 1.
- A resume that recreates a `-w` tree a quit removed (`hermes --resume`, `-c`) goes through the
  same check and the same choice on a terminal; without one it prints the refusal and the `git
  worktree add` command that recreates the tree by hand, and the session resumes without it.
- The check measures the branch the new tree checks out (an existing branch, or the base a new
  branch starts from), not the current one.
- `/worktree new` inside a session prints the refusal; `/worktree new --anyway [name]` creates the
  tree regardless.
- A subagent asked for its own worktree runs in the parent's directory instead, and a warning is
  logged.

`hermes config set worktree_min_free_gb 0` turns the check off; a smaller number lowers the margin.

### Leaving a session with unfinished work

When an interactive `hermes -w` session (classic CLI or `--tui`) exits and its
worktree has uncommitted changes or unpushed commits, Hermes asks:

- **Keep the worktree** (default, also what Enter/Esc picks) — nothing changes.
- **Archive and remove it** — the full working state is archived (see below)
  and the tree is removed before the session finishes exiting, so a large tree
  is never cut short; Hermes prints the `hermes worktree restore` command. If
  the archive fails, the tree is kept.
- **Remove it and discard the changes** — only when you pick it explicitly.

One-shot runs (`-q`, `-z`), cron jobs, gateway sessions and any exit without a
terminal never ask: the tree is kept and the stale-worktree sweep handles it
later. A clean tree whose commits are pushed is removed without asking.

## Stale worktree sweep and restore

Every repository Hermes creates a worktree in (`hermes -w`, `/worktree new`,
subagent worktree isolation, the desktop app's git pane) is recorded in
`<HERMES_HOME>/worktree_repos.json` for the active agent. At `hermes -w`
startup and every 6 hours from the cron ticker, Hermes sweeps each of those
repositories' `.worktrees/`:

| Tree | Decision |
|---|---|
| Idle past its tier (`hermes-*`/`subagent-*` 24 h, named trees 72 h), clean and merged or pushed | removed |
| Idle past its tier with uncommitted changes or unpushed commits | **archived, then removed** |
| A live hermes lock owner, or any live process whose cwd (Linux: or an open file) is inside | never touched |
| File, `HEAD` or reflog activity younger than its tier (a deleted file counts through its folder) | never touched |
| Kanban task trees (`t_<hex>`) | never touched (the Kanban GC owns them) |
| Any submodule: a gitlink in the index, or a submodule repository kept under the tree's `modules/` (even after `git submodule deinit`) | kept (`keep-submodule-work`: an archive records only the submodule pointer). A clean merged tree is removed only if its submodules were never initialized |
| An embedded repository anywhere inside, gitignored or not (e.g. `build/tool/.git`) | kept (`keep-unarchivable`) |
| A commit held only by a per-worktree ref (`refs/worktree/*`, `refs/bisect/*`, `refs/rewritten/*`) | kept (`keep-worktree-refs`: those refs are deleted with the tree) |
| An untracked file larger than `worktrees.archive_max_file_mb` | kept (`keep-large-untracked`) |

**Ignored files.** Ignored files (`.env` copies, caches, build and test output)
are not archived and are deleted with the tree. A nested git repository inside
an ignored folder is the one exception: it keeps the tree, also inside `node_modules` or
`.venv` (`pip install -e git+...` clones into `.venv/src/<pkg>`). A folder too big to search
fully (over 200,000 entries) or one that cannot be read keeps the tree too.

The same checks run on clean merged trees, and every dirty check counts files
that `status.showUntrackedFiles=no` would hide and skip-worktree /
assume-unchanged files whose bytes differ from the index.

An archive is a commit stored at `refs/hermes/archive/<tree>` holding the
tree's `HEAD`, staged changes, unstaged changes and untracked files (files your
`.gitignore` excludes, such as `node_modules/` or `.venv/`, are not captured).
It is built with a temporary index, so the tree itself is never modified; if
the archive cannot be built, the tree is kept. If the tree is entered or its
staged changes move (`git add`, `git apply --cached`) while the archive is
being built, the archive is saved and the tree is kept too. File bytes are stored and
restored exactly: no `.gitattributes`, `info/attributes`, `core.attributesFile`
line-ending or filter rule is applied. Untracked files larger than
`worktrees.archive_max_file_mb` are left out and listed in the archive, and the
tree is then kept: exit **Archive** and the subagent result say so. A
branch that exists on a remote (an open PR) is kept; otherwise the archive
holds its commits and the local branch is deleted.

```bash
hermes worktree list                 # trees plus archives (name, age, branch, reason)
hermes worktree prune --dry-run      # every archive/remove/skip decision and why; changes nothing
hermes worktree restore lane-x       # recreate .worktrees/lane-x with its branch, staged and untracked files
hermes worktree restore lane-x --path ../lane-x-review
```

| Command | Options |
|---------|---------|
| `hermes worktree list` (aliases `ls`, `audit`; also the default when you run `hermes worktree` alone) | `--repo <path>` audits another repository instead of the current one. `--json` prints machine-readable output (trees, external trees, branches). `--older-than DAYS` reports trees younger than DAYS as keep. |
| `hermes worktree prune` | `--repo <path>` and `--json` as above. `--dry-run` shows the plan without changing anything. `--older-than DAYS` only reaps trees idle for at least DAYS days (the safety gates still apply). `--trees-only` removes worktrees and leaves local branches alone; `--branches-only` deletes merged local branches and leaves worktrees alone. `--emergency` is described [below](#emergency-reclaim-on-a-full-disk). |
| `hermes worktree land [BRANCH ...] --check CMD` | `--subagents`, `--base <ref>`, `--check-timeout <seconds>`, `--json` and `--repo <path>`: see [Landing finished branches](#landing-finished-branches). |
| `hermes worktree restore <name>` | `--path <dir>` restores somewhere other than the original path. `--repo <path>` picks the repository. |

Restore puts the branch back when it is missing or still points at the
archived `HEAD`; otherwise the tree comes back detached at that commit.
Archives older than `worktrees.archive_retention_days` are deleted by the
sweep.

Run from inside one of the trees (`cd .worktrees/lane-x`), `hermes worktree`,
`/worktree` and `hermes -w` work on the main checkout's `.worktrees/`, as if you
had run them from the repository root. A new tree still starts from the branch of
the tree you are standing in, and that tree is always kept.

```yaml
worktrees:
  archive_dirty: true          # false = never remove dirty/unpushed trees (the old behaviour)
  archive_max_file_mb: 50      # untracked files above this are not archived; their tree is kept
  archive_retention_days: 30   # 0 keeps archives forever
  max_total_gb: 0              # optional budget for idle trees; oldest are archived + removed first
  install_state_retention_days: 14  # dependency state of a missing checkout outside .worktrees/ and
                               # the data root, unused this long, is reclaimed; 0 keeps it forever.
                               # Read from the root profile's config: its profiles share installs/
```

There is no limit on how many trees may exist: hundreds of parallel subagents
each keep their tree for as long as they work in it. `max_total_gb` only ever
evicts idle trees past their tier.

Subagent worktrees (`delegation.worktree_isolation: true`) follow the same
rule when the child finishes: a clean tree is removed, and a tree with commits
or edits is archived and removed with its branch kept for the parent to merge or
[land](#landing-finished-branches).

### Landing finished branches

Each branch can pass its tests alone and still break the others: two branches
add migration `0002`, or one renames a function the other calls.
`hermes worktree land` merges finished branches one at a time on a new branch
and runs your check after each one:

```bash
hermes worktree land docs-fix users-table orders-table --check "npm ci && npm test"
hermes worktree land --subagents --check "npm ci && npm test"   # in a chat: its subagents' finished worktrees
```

```text
On hermes-land/45dc6a510271: 2 of 4 branches. `npm ci && npm test` passed after each one:
  ✓ docs-fix
  ✓ users-table
  ✗ orders-table: passes alone, but not together with users-table (exit 1)
      FAILED: migration number used twice: 0002
  ✗ timeout-10: conflicts with docs-fix in app/config.py
Checks run: 7
Nothing else was changed. Look: git log --oneline 6c83351fd0c2..hermes-land/45dc6a510271 · Take it: git merge hermes-land/45dc6a510271
```

A branch that conflicts or turns the check red is taken back out, and the rest
go on. `kind` is the value in `--json`:

| `kind` | Meaning |
|--------|---------|
| `conflict` | Git cannot merge it after the branches that already landed. `files` and `clashes_with` say where and with which. |
| `together` | The check passes on this branch alone and fails on the combination. One name in `clashes_with`: the check also fails on just those two. Several: it takes all of them together. |
| `red` | The check fails on this branch alone. |
| `stale_base` | It started from an older base: it conflicts with the current one, or passes only on the old one. |
| `unfinished`, `uncommitted`, `gone` | Only with `--subagents`: the subagent did not complete, left edits but no commit, or its branch was deleted. |

`output` is the end of the failing check's output, and `subagent_id` the child
to send a branch back to (`delegate_task` with `action="continue"`).

- The base is the `HEAD` of the checkout you are in; `--base REF` picks another.
  If the check already fails there, that is the whole report, and no branch is
  blamed.
- Your checkout, your branch and every remote are never changed, conflicts are
  never resolved for you, and no branch is deleted. The result is one
  `hermes-land/<commit>` branch to look at and merge.
- The check runs in a temporary, clean checkout outside your repository, in the
  Hermes cache folder, with nothing linked to your files. Put the install step
  into it, as CI does:

  ```bash
  hermes worktree land a b --check "npm ci && npm test"
  hermes worktree land a b --check "python3 -m venv .venv && .venv/bin/pip install -e . pytest && .venv/bin/pytest"
  ```

  It finds tools in the order of your own shell: your active virtualenv, `nvm` or
  `pyenv` version comes first, and Hermes' own Node and Python are only a fallback.
  Single files listed in `.worktreeinclude` (such as `.env`) are copied in,
  unless git tracks that file. Folders listed there (such as
  `node_modules`) are not; when the base fails, the report names them.
- If a run is killed or the machine goes down, no branch was made. Run the same
  command again: it checks the base afresh, takes over the checks that had
  passed (`checks_reused`) and clears up the old checkout. A run that ended,
  also by Ctrl+C, leaves nothing to take over.
- A check over `--check-timeout` (default 1800 seconds) counts as failed. From a
  chat, run slow checks as a background command.
- The exit code is 0 only when every branch is in. Git 2.38 or newer is required.

### Emergency reclaim on a full disk

Every worktree carries its own `node_modules`, `.venv` and caches, so worktrees are usually
where the space went. Archiving a tree needs free space, which a full disk does not have, so
the emergency mode starts with what can simply be deleted:

```bash
hermes worktree prune --emergency --dry-run   # what would go, with sizes; changes nothing
hermes worktree prune --emergency
```

1. In every repository Hermes has made a worktree in (not only the one you are standing in),
   it deletes the git-ignored dependency directories of each idle tree: `node_modules`,
   `.venv`, `venv`, `__pycache__`, `.pytest_cache`, `.mypy_cache`, `.ruff_cache`, `.tox`,
   `.next`, `.turbo`, `.cache` and `.gradle`. A reinstall or the next run rebuilds them.
   One that holds a git repository (an editable install's clone, say) is kept and listed,
   as is one that cannot be searched fully.
   Tracked files, untracked files and every other ignored file are left alone, so no work
   is touched, whatever the tree's age.
2. With that space back, it runs the regular tree prune described above, as `--trees-only`:
   trees are removed exactly as in a regular prune (a merged tree's branch goes with it);
   only the separate sweep of merged local branches is skipped. There is no `--json` output.

Trees in use are skipped: one whose session is still running, one a live process is working
in (including the shell you run the command from), one a resumable subagent owns, and Kanban
`t_<hex>` trees. A dependency directory that is a symlink into the main checkout is never
followed. When the disk is completely full, Hermes first deletes its
[emergency disk reserve](./configuration.mdx#emergency-disk-reserve) so this command has room to run.

## Putting It All Together

- Use **git worktrees** to give each Hermes session its own clean checkout.
- Use **branches** to capture the high‑level history of your experiments.
- Use **checkpoints + `/rollback`** to recover from mistakes inside each worktree.

This combination gives you:

- Strong guarantees that different agents and experiments do not step on each other.
- Fast iteration cycles with easy recovery from bad edits.
- Clean, reviewable pull requests.

## Developing the UI surfaces across worktrees

The TypeScript surfaces (`ui-tui/`, `apps/desktop/`) each need a `node_modules`, which a fresh `pnpm install` per worktree repeats for every branch. If you hack on the TUI or desktop app from multiple worktrees, see [TUI & Desktop from Worktrees](../developer-guide/worktree-ui-dev.md) for the `htui` / `hgui` helpers that share one install by symlink.
