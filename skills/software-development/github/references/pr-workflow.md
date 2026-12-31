# GitHub Pull Request Workflow

Complete guide for managing the PR lifecycle. Each section shows the `gh` way first, then the `git` + `curl` fallback for machines without `gh`.

## Prerequisites

- Authenticated with GitHub (see `references/auth.md` in this skill)
- Inside a git repository with a GitHub remote

### Quick Auth Detection

```bash
# Determine which method to use throughout this workflow
if command -v gh &>/dev/null && { gh auth status || gh api user --silent; } &>/dev/null; then
  AUTH="gh"
else
  AUTH="git"
  # Ensure we have a token for API calls
  if [ -z "$GITHUB_TOKEN" ]; then
    if _hermes_env="${HERMES_HOME:-$HOME/.hermes}/.env"; [ -f "$_hermes_env" ] && grep -q "^GITHUB_TOKEN=" "$_hermes_env"; then
      GITHUB_TOKEN=$(grep "^GITHUB_TOKEN=" "$_hermes_env" | head -1 | cut -d= -f2 | tr -d '\n\r')
    elif grep -q "github.com" ~/.git-credentials 2>/dev/null; then
      GITHUB_TOKEN=$(uv run python "${HERMES_HOME:-$HOME/.hermes}/skills/software-development/github/scripts/git-credential-token.py")
    fi
  fi
fi
echo "Using: $AUTH"
```

### Extracting Owner/Repo from the Git Remote

Many `curl` commands need `owner/repo`. Extract it from the git remote:

```bash
# Works for both HTTPS and SSH remote URLs
REMOTE_URL=$(git remote get-url origin)
OWNER_REPO=$(echo "$REMOTE_URL" | sed -E 's|.*github\.com[:/]||; s|\.git$||')
OWNER=$(echo "$OWNER_REPO" | cut -d/ -f1)
REPO=$(echo "$OWNER_REPO" | cut -d/ -f2)
echo "Owner: $OWNER, Repo: $REPO"
```

---

## 1. Branch Creation

### 1.0 Preflight the checkout BEFORE branching

The recipe below assumes you are on a branch. Confirm it, and confirm the base
is current, because both mistakes surface late — after the commit exists:

```bash
git rev-parse --abbrev-ref HEAD          # "HEAD" means DETACHED, not a branch
git rev-list --count HEAD..origin/main   # how far the base is behind
git status --porcelain                   # unrelated churn already in the tree
```

**A detached checkout is not a branch.** `git rev-parse --abbrev-ref HEAD`
returning `HEAD` means the tree is parked on a commit — often a tag or a
release snapshot — with no branch to carry a commit. A commit made there is
unreferenced and will not reach the remote. Branch from `origin/main`, not
from the detached commit: a detached base can be thousands of commits behind,
so the tree you audited is not the tree the PR will be judged against.

```bash
git fetch origin
git checkout -b <type>/<description> origin/main
```

**A local branch that is far behind `origin/main` is a stale base.** Measure
the divergence first (`git rev-list --count <local>..origin/main`) and branch
from `origin/main` when it is non-trivial — a PR opened against a base that
is thousands of commits old carries a diff the reviewer cannot read.

**Unrelated churn in the working tree is not yours to commit.** A modified
lockfile or workspace manifest belongs to other work; note it, leave it
unstaged, and stage only your own paths (`git add <path> …`, never `git add -A`).

This part is pure `git` — identical either way:

```bash
# Make sure you're up to date
git fetch origin
git checkout main && git pull origin main

# Create and switch to a new branch
git checkout -b feat/add-user-authentication
```

Branch naming conventions:
- `feat/description` — new features
- `fix/description` — bug fixes
- `refactor/description` — code restructuring
- `docs/description` — documentation
- `ci/description` — CI/CD changes

## 2. Making Commits

Use the agent's file tools (`write_file`, `patch`) to make changes, then commit:

```bash
# Stage specific files
git add src/auth.py src/models/user.py tests/test_auth.py

# Commit with a conventional commit message
git commit -m "feat: add JWT-based user authentication

- Add login/register endpoints
- Add User model with password hashing
- Add auth middleware for protected routes
- Add unit tests for auth flow"
```

Commit message format (Conventional Commits):
```
type(scope): short description

Longer explanation if needed. Wrap at 72 characters.
```

Types: `feat`, `fix`, `refactor`, `docs`, `test`, `ci`, `chore`, `perf`

## 3. Pushing and Creating a PR

### Push the Branch (same either way)

```bash
git push -u origin HEAD
```

### Check push access BEFORE promising a PR

`git push` failing at the end of a completed task means the work is done but
unreachable. Find out BEFORE the work, not after:

```bash
gh api repos/<owner>/<repo> --jq '.permissions.push'   # true = you can push
gh repo view <owner>/<repo> --json parent --jq '.parent.nameWithOwner'  # fork state
```

Authenticated is not the same as authorized: a valid token on a repo you
cannot write to still fails at push time. If push access is absent and no
fork of the target exists, say so and offer to create one — creating a PUBLIC
fork is a side effect the user should choose, not one to perform silently.
A local commit on a branch is still the deliverable even when the push cannot
happen; report it that way.

### Create the Fork, Then Push To It

When the target repo is not yours, fork it, push the branch to the FORK, and
open the PR against the UPSTREAM:

```bash
gh repo fork <owner>/<repo> --clone=false   # fork only; no local clone
git remote add fork https://github.com/<you>/<repo>.git
git push -u fork <branch>
gh pr create --repo <owner>/<repo> --head <you>:<branch> --base main
```

`gh repo fork` REJECTS the `--remote` flag when a repository argument is
given (`the --remote flag is unsupported when a repository argument is
provided`). That is a FLAG-PARSING error, not an auth or permission error -
read it as such instead of re-authenticating. Pass `--clone=false` to fork
without touching the working tree, and wire the remote yourself as a separate
step.

### The Push Gate Is Not The Commit Gate

`git push` runs the repo's PRE-PUSH hook, which is a different gate set from
the pre-commit hook - often stricter, and often the same checks CI runs
(type checks, generated-file drift, lint configs pre-commit does not apply).
A commit that hooks cleanly therefore proves nothing about the push: run the
repo's own push gate, or the push fails on a finding you already had in
front of you.

### A Push That Touches a Workflow File Can Be Refused For A Missing OAuth Scope

GitHub's OAuth tokens carry an explicit `workflow` scope, and a push whose
tree adds or modifies `.github/workflows/**` is REJECTED without it. The
refusal names the scope rather than the file, so it reads like an
authentication problem when it is a permission one - and re-authenticating
with the same scopes fails the same way.

Switch TRANSPORT instead of editing the tree. An SSH key carries no OAuth
scope, so the SAME branch and the SAME commit push unchanged:

```bash
git remote add ssh git@github.com:<owner>/<repo>.git
git push -u ssh <branch>
```

Do not drop the workflow file from the commit to make the push legal: that
removes content from the change to work around a transport limit. If no SSH
key is configured, that is a separate setup step - state it rather than
rewriting the branch to fit the token.

### Hooks May Require an Activated Dev Environment

Some repos' hooks refuse to run outside their dev environment and say so
("run 'source ./activate' at the checkout root, then retry"). Source the
repo's activation script in the SAME shell that runs the git command, or
run the hook command through that activated shell.

### A Gate That Fails On The Interpreter Is Not A Gate That Fails On The Content

The same activation requirement applies to the repo's own check scripts,
and it fails in a way that reads exactly like a content failure. A
`scripts/check` whose shebang is `#!/usr/bin/env python3` picks up
whatever `python3` the ambient shell resolves — often the system
interpreter, older than the repo requires. It then reports only

    scripts/check needs Python 3.11+, this is 3.9.6

and exits, having judged NOTHING. Run from an activated shell the very
same command reports `17 checks, ok`.

The tell is in the message: a version complaint about the INTERPRETER is
never a verdict about your change. Distinguish the two before you touch
the content — `python3 --version` in the same shell you ran the gate
from answers it in one command. The repo's own hint is the fix: run it
with the repo's virtualenv (`.venv/bin/python scripts/check`), or source
the activation script and run it there.

Do not "fix" a change because a gate said so when the gate never ran.
The two cases look the same from the outside, and only the message
distinguishes them.

### A Port That Is Settled Is Settled BY CONTENT, Not By Name

When a pipeline copies lessons from one place to another and then reports
them as done, the record of "done" must be a FINGERPRINT of the content,
not the file's name. A name says only that the file was once handled; a
fingerprint says that THIS content was handled. The difference matters the
moment the source is edited again: with a name, the edited file still
reads as done and the new lesson is never carried across — the queue
reports empty while the work is undone.

Record the fingerprint at the moment the content is COPIED, not at the
moment the queue is updated. Copying and queue-updating are two separate
moments, and the source can change in between; recording the later
content claims that an edit reached the destination when only the earlier
one was carried.

Derive the pending list rather than storing it. A stored pending list
outlives the rule that produced it: a target that is skipped in a cycle
keeps its old list, and one stale entry there keeps the file queued for
ever — reported on every cycle, retired by nobody, because the target
that would retire it does not own the file. Compute every target's
pending list from the ownership rule and the live fingerprints, and take
the queue to be the union of those.

### Splitting One PR Into Two (carve a subset into its own branch)

When a PR carries two separable bodies of work and the user wants them
apart, the SUBSET becomes a second branch off the same base, and the
original branch is rewritten to carry only what stayed:

```bash
# 1. A second worktree off the base — never a second checkout of one tree
git worktree add ../<name> -b <type>/<subset> origin/main

# 2. Apply ONLY the subset there (copy the files in, git rm what it removes)
# 3. Gate and push it, then open the second PR
git -C ../<name> push -u fork <type>/<subset>
gh pr create --repo <owner>/<repo> --head <you>:<type>/<subset> --base main \
  --body-file "${TMPDIR:-/tmp}/body.md"
```

Then, in the ORIGINAL worktree, drop the subset from the branch's last
commit:

```bash
git reset --soft HEAD~1          # the commit's changes stay in the index
git restore --staged -- <subset paths>
git checkout -- <subset paths>   # those paths revert to the parent commit
rm <files the subset ADDED>     # see below
git commit -m "<the work that stayed>"
```

`git reset --soft` keeps the commit's changes in the INDEX, so the
subset's paths can be unstaged and reverted without re-deriving them. New
files the subset ADDED are not tracked by the parent commit, so `checkout
--` leaves them on disk — delete them explicitly or they come back in the
next commit.

**A fresh worktree has no project environment, because `.venv` is
git-ignored.** Its test suite then fails at COLLECTION on a missing
module: the error names the module, not the absent environment, so it
reads as a broken test rather than a missing venv. Create the environment
before gating — `cd ../<name> && uv sync --frozen` — and re-run.

**Rewriting a pushed branch is a destructive action and needs the user's
explicit consent.** Prepare the WHOLE rewrite locally first — the reset,
the commit, the gates, the push command ready to run — then ask. When the
approval does not arrive, hand back the prepared branch and name the one
command that remains; do not push a rewritten branch and report it
afterwards. Use `--force-with-lease` so a concurrent push to the same
branch is not silently overwritten.

**THE LEASE ONLY BINDS IN ONE SPELLING: `--force-with-lease=<ref>:<sha>`
WITH AN `=` AND A QUALIFIED REFNAME.** Two silent traps hide here, and
both fail loudly in the wrong way.

*Missing the `=` turns the lease value into a REPOSITORY NAME.*
`git push --force-with-lease <remote>/<branch>:<sha> <remote> <refspec>`
makes git read `<remote>/<branch>:<sha>` as the URL to push to, and it
dies with `does not appear to be a git repository` — an error about the
REMOTE, which sends you hunting for SSH keys or access rights when the
real mistake is one character in the flag.

*An unqualified refname leaves the lease UNBOUND.* With
`--force-with-lease=<remote>/<branch>:<sha>` the expect-value is not
checked: git pushes anyway, so a branch someone else moved in the
meantime is overwritten and the lease you thought you had protects
nothing. Only the fully qualified `--force-with-lease=refs/heads/<branch>:<sha>`
binds. Verify it before trusting it: push the same command twice with a
deliberately WRONG sha and confirm the second attempt is refused with
`stale info`. A lease that accepts a wrong sha is not a lease.

Read the expect-value as the sha you last saw on the REMOTE, not as the
local head: the two differ exactly when the branch was rewritten, which
is the case a lease exists to protect.

### Rebasing an Open PR Onto a Moved Base

A PR left open long enough for the base to move carries a diff the
reviewer can no longer read, and its merge state is measured against a
base that no longer exists. Rebase the branch, then re-push it:

```bash
git fetch origin
git rebase origin/main          # or the PR's real base branch
```

**A rebase is a BRANCH REWRITE, so it needs the user's explicit consent
before the push.** Prepare the whole thing locally — the rebase, the
conflict resolution, the gates, the push command ready to run — then ask.
When the approval does not arrive, hand back the rebased branch and name
the one command that remains. Push with `--force-with-lease` rather than a
bare `--force`: the lease refuses to overwrite a branch someone else pushed
in the meantime, so a concurrent update is reported instead of discarded.

**A CONSENT PROMPT THAT TIMES OUT IS NOT CONSENT, AND RE-ISSUING THE SAME
COMMAND IS NOT THE WAY TO GET IT.** When a destructive command is gated
behind an approval prompt, a timeout means the command did not run — not
that it ran, and not that the answer will differ next time. Re-running the
identical command hoping for a second approval is itself a violation of the
gate: the gate is there precisely because the outcome is irreversible, so a
session that cannot obtain consent must leave the prepared state intact and
report it, not keep re-asking until something answers. The same rule covers
rephrasing the same destructive action — a different flag order, a
different remote, or a wrapper around the same effect is the same outcome
reached by another route, and the gate covers the outcome rather than the
spelling. **Stop at the first unconsented destructive action, and hand back
the prepared branch, its local head, the remote head it diverges from, and
the one command that remains.**

**Re-run every gate AFTER the rebase, not before it.** The base moved, so
the branch now sits on different code: each gate layer measures against
the new base, and a rebase can invalidate files the repo DERIVES from its
sources — generated docs pages, indexes, lockfiles. Regenerate them and
confirm the regeneration produced no diff beyond your own change; a rebase
that silently drops a regenerated file leaves the branch failing a check
it passed before.

**Prove the rebase changed the BASE, not the CONTRIBUTION.** Compare the
branch's diff against the base before and after: the file set and the
inserted line count must be unchanged. A rebase that silently drops a
commit — a skipped cherry-pick, a conflict resolved by taking the base
side — shows up as a smaller diff, and the PR then reads as ready while
carrying less than it did.

**Refresh the PR body after the rebase**, in the same pass, from the
branch rather than the worktree.

### Create the PR

**With gh:**

```bash
gh pr create \
  --title "feat: add JWT-based user authentication" \
  --body "## Summary
- Adds login and register API endpoints
- JWT token generation and validation

## Test Plan
- [ ] Unit tests pass

Closes #42"
```

Options: `--draft`, `--reviewer user1,user2`, `--label "enhancement"`, `--base develop`

**With git + curl:**

```bash
BRANCH=$(git branch --show-current)

curl -s -X POST \
  -H "Authorization: token $GITHUB_TOKEN" \
  -H "Accept: application/vnd.github.v3+json" \
  https://api.github.com/repos/$OWNER/$REPO/pulls \
  -d "{
    \"title\": \"feat: add JWT-based user authentication\",
    \"body\": \"## Summary\nAdds login and register API endpoints.\n\nCloses #42\",
    \"head\": \"$BRANCH\",
    \"base\": \"main\"
  }"
```

The response JSON includes the PR `number` — save it for later commands.

To create as a draft, add `"draft": true` to the JSON body.

## 4. Monitoring CI Status

### Check CI Status

**With gh:**

```bash
# One-shot check
gh pr checks

# Watch until all checks finish (polls every 10s)
gh pr checks --watch
```

**With git + curl:**

```bash
# Get the latest commit SHA on the current branch
SHA=$(git rev-parse HEAD)

# Query the combined status
curl -s \
  -H "Authorization: token $GITHUB_TOKEN" \
  https://api.github.com/repos/$OWNER/$REPO/commits/$SHA/status \
  | python -c "
import sys, json
data = json.load(sys.stdin)
print(f\"Overall: {data['state']}\")
for s in data.get('statuses', []):
    print(f\"  {s['context']}: {s['state']} - {s.get('description', '')}\")"

# Also check GitHub Actions check runs (separate endpoint)
curl -s \
  -H "Authorization: token $GITHUB_TOKEN" \
  https://api.github.com/repos/$OWNER/$REPO/commits/$SHA/check-runs \
  | python -c "
import sys, json
data = json.load(sys.stdin)
for cr in data.get('check_runs', []):
    print(f\"  {cr['name']}: {cr['status']} / {cr['conclusion'] or 'pending'}\")"
```

### A Fork PR's CI Is Not "Pending" — It Is `action_required`

A PR opened from a fork into an upstream repo runs under GitHub's fork-PR
gate: the workflow runs are CREATED but do not execute until a maintainer
approves them. Every check then reports `conclusion: action_required`, and
`gh pr checks` may print nothing at all because no check has produced a
result yet.

**`action_required` is neither green nor a failure.** No test ran, so there
is nothing to debug and nothing to fix on your branch. Report it as "awaiting
maintainer approval of the fork PR's workflows" — do not describe the PR as
verified, green, or CI-passing, because the CI that would have verified it
has not executed.

Distinguish the states by reading the run list rather than inferring from an
empty `gh pr checks`:

```bash
gh run list --repo <upstream-repo> --branch <branch> \
  --json name,conclusion,status,headSha
```

- `action_required` — fork PR awaiting maintainer approval; nothing to fix.
- `queued` / `in_progress` — approved and running; poll as usual.
- `completed` with a failing conclusion — a real failure; read the logs.

**The runs live in the UPSTREAM repo, not your fork.** A `pull_request`
workflow executes in the BASE repository, so `gh run list` against your own
fork shows nothing even while the upstream's runs are waiting. Query the
repo you opened the PR against.

**`mergeable: MERGEABLE` with `mergeStateStatus: BLOCKED` means the content
merges but a required check has not passed.** A real conflict reports
`mergeable: CONFLICTING`. Do not read MERGEABLE as "ready to merge" while
the state is BLOCKED — for an `action_required` PR the blocker is the
approval gate, and clearing it is the maintainer's action, not yours.

**`mergeable: UNKNOWN` is a TRANSIENT computing state, not a verdict.**
GitHub computes mergeability asynchronously, so a query issued right after
a push can return UNKNOWN for a while before it settles to MERGEABLE or
CONFLICTING. Re-query it rather than reading UNKNOWN as a conflict — and
never report a PR's merge state from a single UNKNOWN reading, because the
number that matters (CONFLICTING) has not been established yet.

### A PR Body Describes the Branch's FINAL State

A PR body is a description of the diff a reviewer will read, so any later
commit that changes what the body describes leaves it inaccurate. After
amending, rebuilding, or re-basing content the body summarises, update the
body in the same pass — reviewers read the body first and treat a stale
description as a mismatch in the change itself.

**Refresh the body from the BRANCH, not from the working tree.** A body
refresh is only correct once the content it describes is actually on the
branch: an UNCOMMITTED rewrite makes the body describe bytes the reviewer
cannot fetch, which is worse than a stale body because it reads as accurate
and points at nothing. Before editing the body, confirm the work is pushed
(`git log --oneline HEAD..@{u}`, or compare the branch's SHA to
`gh pr view --json headRefOid`), and read the branch's CURRENT content — the
guide or file the body summarises — rather than the copy still sitting in
your worktree.

**Refresh the body AFTER the final commit, in the same pass.** The order is
commit → push → body. A body edited before the last commit describes the
previous generation, and the gap between the two is invisible to whoever
reads the PR next.

```bash
gh pr edit <N> --body-file /path/to/body.md   # or --body "..."
gh pr view <N> --json body --jq '.body'        # read it BACK and verify
```

Write the body to a FILE and pass `--body-file` rather than inlining it in
a shell string: a long body with backticks, quotes and newlines is mangled
by shell quoting, and the mangling is invisible until a reviewer reads it.
Read the body back from the API after editing — the edit reports success
whether or not the text arrived intact.

### You Cannot Approve Your Own Fork PR — Check Permissions Before Offering

Approving a fork PR's workflows needs write access to the UPSTREAM repo,
which a fork owner does not have. Verify before promising anything:

```bash
gh api repos/<upstream-repo> --jq '.permissions'   # push: false => cannot approve
gh api -X POST repos/<upstream-repo>/actions/runs/<RUN_ID>/approve   # 404 without write access
```

`permissions.push == false` and `admin`/`maintain` both false means the
approval is a maintainer's action and nothing you can do changes it. Report
that plainly, and offer the alternative that does not need it: trigger the
workflow on YOUR OWN FORK with `workflow_dispatch` against the same head
SHA, which runs without the upstream's approval gate. Say plainly that the
fork's run is not the upstream's verdict — it is the same checks on the same
commit, and it gives real signal while the upstream approval is pending.

### Poll Until Complete (git + curl)

```bash
# Simple polling loop — check every 30 seconds, up to 10 minutes
SHA=$(git rev-parse HEAD)
for i in $(seq 1 20); do
  STATUS=$(curl -s \
    -H "Authorization: token $GITHUB_TOKEN" \
    https://api.github.com/repos/$OWNER/$REPO/commits/$SHA/status \
    | python -c "import sys,json; print(json.load(sys.stdin)['state'])")
  echo "Check $i: $STATUS"
  if [ "$STATUS" = "success" ] || [ "$STATUS" = "failure" ] || [ "$STATUS" = "error" ]; then
    break
  fi
  sleep 30
done
```

## 5. Auto-Fixing CI Failures

When CI fails, diagnose and fix. This loop works with either auth method.

### Step 1: Get Failure Details

**With gh:**

```bash
# List recent workflow runs on this branch
gh run list --branch $(git branch --show-current) --limit 5

# View failed logs
gh run view <RUN_ID> --log-failed
```

**With git + curl:**

```bash
BRANCH=$(git branch --show-current)

# List workflow runs on this branch
curl -s \
  -H "Authorization: token $GITHUB_TOKEN" \
  "https://api.github.com/repos/$OWNER/$REPO/actions/runs?branch=$BRANCH&per_page=5" \
  | python -c "
import sys, json
runs = json.load(sys.stdin)['workflow_runs']
for r in runs:
    print(f\"Run {r['id']}: {r['name']} - {r['conclusion'] or r['status']}\")"

# Get failed job logs (download as zip, extract, read)
RUN_ID=<run_id>
curl -s -L \
  -H "Authorization: token $GITHUB_TOKEN" \
  https://api.github.com/repos/$OWNER/$REPO/actions/runs/$RUN_ID/logs \
  -o ~/.hermes/cache/scratch/ci-logs.zip
cd ~/.hermes/cache/scratch && unzip -o ci-logs.zip -d ci-logs
```

Then `read_file` the job logs under `ci-logs/` (`search_files` for `error|FAILED` there finds the failing step).

### Step 2: Fix and Push

After identifying the issue, use file tools (`patch`, `write_file`) to fix it:

```bash
git add -- <fixed_files>
git commit -m "fix: resolve CI failure in <check_name>" -- <fixed_files>
git push
```

During a merge, cherry-pick or rebase, stage the resolved files by name and finish with `git -c core.editor=true merge --continue` (or `cherry-pick` / `rebase`) instead: Git refuses named files on `git commit` there.

### Step 3: Verify

Re-check CI status using the commands from Section 4 above.

### Auto-Fix Loop Pattern

When asked to auto-fix CI, follow this loop:

1. Check CI status → identify failures
2. Read failure logs → understand the error
3. Use `read_file` + `patch`/`write_file` → fix the code
4. `git add -- <fixed_files> && git commit -m "fix: ..." -- <fixed_files> && git push` (only the files you fixed, never `git add .`)
5. Wait for CI → re-check status
6. Repeat if still failing (up to 3 attempts, then ask the user)

## 6. Merging

**With gh:**

```bash
# Squash merge + delete branch (cleanest for feature branches)
gh pr merge --squash --delete-branch

# Enable auto-merge (merges when all checks pass)
gh pr merge --auto --squash --delete-branch
```

**With git + curl:**

```bash
PR_NUMBER=<number>

# Merge the PR via API (squash)
curl -s -X PUT \
  -H "Authorization: token $GITHUB_TOKEN" \
  https://api.github.com/repos/$OWNER/$REPO/pulls/$PR_NUMBER/merge \
  -d "{
    \"merge_method\": \"squash\",
    \"commit_title\": \"feat: add user authentication (#$PR_NUMBER)\"
  }"

# Delete the remote branch after merge
BRANCH=$(git branch --show-current)
git push origin --delete $BRANCH

# Switch back to main locally
git checkout main && git pull origin main
git branch -d $BRANCH
```

Merge methods: `"merge"` (merge commit), `"squash"`, `"rebase"`

### Enable Auto-Merge (curl)

```bash
# Auto-merge requires the repo to have it enabled in settings.
# This uses the GraphQL API since REST doesn't support auto-merge.
PR_NODE_ID=$(curl -s \
  -H "Authorization: token $GITHUB_TOKEN" \
  https://api.github.com/repos/$OWNER/$REPO/pulls/$PR_NUMBER \
  | python -c "import sys,json; print(json.load(sys.stdin)['node_id'])")

curl -s -X POST \
  -H "Authorization: token $GITHUB_TOKEN" \
  https://api.github.com/graphql \
  -d "{\"query\": \"mutation { enablePullRequestAutoMerge(input: {pullRequestId: \\\"$PR_NODE_ID\\\", mergeMethod: SQUASH}) { clientMutationId } }\"}"
```

## 7. Complete Workflow Example

```bash
# 1. Start from clean main
git checkout main && git pull origin main

# 2. Branch
git checkout -b fix/login-redirect-bug

# 3. (Agent makes code changes with file tools)

# 4. Commit
git add src/auth/login.py tests/test_login.py
git commit -m "fix: correct redirect URL after login

Preserves the ?next= parameter instead of always redirecting to /dashboard."

# 5. Push
git push -u origin HEAD

# 6. Create PR (picks gh or curl based on what's available)
# ... (see Section 3)

# 7. Monitor CI (see Section 4)

# 8. Merge when green (see Section 6)
```

## Useful PR Commands Reference

| Action | gh | git + curl |
|--------|-----|-----------|
| List my PRs | `gh pr list --author @me` | `curl -s -H "Authorization: token $GITHUB_TOKEN" "https://api.github.com/repos/$OWNER/$REPO/pulls?state=open"` |
| View PR diff | `gh pr diff` | `git diff main...HEAD` (local) or `curl -H "Accept: application/vnd.github.diff" ...` |
| Add comment | `gh pr comment N --body "..."` | `curl -X POST .../issues/N/comments -d '{"body":"..."}'` |
| Request review | `gh pr edit N --add-reviewer user` | `curl -X POST .../pulls/N/requested_reviewers -d '{"reviewers":["user"]}'` |
| Close PR | `gh pr close N` | `curl -X PATCH .../pulls/N -d '{"state":"closed"}'` |
| Check out someone's PR | `gh pr checkout N` | `git fetch origin pull/N/head:pr-N && git checkout pr-N` |