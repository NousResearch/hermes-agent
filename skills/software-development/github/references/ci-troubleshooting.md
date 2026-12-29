# CI Troubleshooting Quick Reference

Common CI failure patterns and how to diagnose them from the logs.

## Reading CI Logs

```bash
# With gh
gh run view <RUN_ID> --log-failed

# With curl — download and extract
curl -sL -H "Authorization: token $GITHUB_TOKEN" \
  https://api.github.com/repos/$GH_OWNER/$GH_REPO/actions/runs/<RUN_ID>/logs \
  -o ~/.hermes/cache/scratch/ci-logs.zip && unzip -o ~/.hermes/cache/scratch/ci-logs.zip -d ~/.hermes/cache/scratch/ci-logs
```

## Common Failure Patterns

### Test Failures

**Signatures in logs:**
```
FAILED tests/test_foo.py::test_bar - AssertionError
E       assert 42 == 43
ERROR tests/test_foo.py - ModuleNotFoundError
```

**Diagnosis:**
1. Find the test file and line number from the traceback
2. Use `read_file` to read the failing test
3. Check if it's a logic error in the code or a stale test assertion
4. Look for `ModuleNotFoundError` — usually a missing dependency in CI

**Common fixes:**
- Update assertion to match new expected behavior
- Add missing dependency to requirements.txt / pyproject.toml
- Fix flaky test (add retry, mock external service, fix race condition)

---

### Lint / Formatting Failures

**Signatures in logs:**
```
src/auth.py:45:1: E302 expected 2 blank lines, got 1
src/models.py:12:80: E501 line too long (95 > 88 characters)
error: would reformat src/utils.py
```

**Diagnosis:**
1. Read the specific file:line numbers mentioned
2. Check which linter is complaining (flake8, ruff, black, isort, mypy)

**Common fixes:**
- Run the formatter locally: `black .`, `isort .`, `ruff check --fix .`
- Fix the specific style violation by editing the file
- If using `patch`, make sure to match existing indentation style

---

### Type Check Failures (mypy / pyright)

**Signatures in logs:**
```
src/api.py:23: error: Argument 1 to "process" has incompatible type "str"; expected "int"
src/models.py:45: error: Missing return statement
```

**Diagnosis:**
1. Read the file at the mentioned line
2. Check the function signature and what's being passed

**Common fixes:**
- Add type cast or conversion
- Fix the function signature
- Add `# type: ignore` comment as last resort (with explanation)

---

### Build / Compilation Failures

**Signatures in logs:**
```
ModuleNotFoundError: No module named 'some_package'
ERROR: Could not find a version that satisfies the requirement foo==1.2.3
npm ERR! Could not resolve dependency
```

**Diagnosis:**
1. Check requirements.txt / package.json for the missing or incompatible dependency
2. Compare local vs CI Python/Node version

**Common fixes:**
- Add missing dependency to requirements file
- Pin compatible version
- Update lockfile (`pip freeze`, `npm install`)

---

### Permission / Auth Failures

**Signatures in logs:**
```
fatal: could not read Username for 'https://github.com': No such device or address
Error: Resource not accessible by integration
403 Forbidden
```

**Diagnosis:**
1. Check if the workflow needs special permissions (token scopes)
2. Check if secrets are configured (missing `GITHUB_TOKEN` or custom secrets)

**Common fixes:**
- Add `permissions:` block to workflow YAML
- Verify secrets exist: `gh secret list` or check repo settings
- For fork PRs: some secrets aren't available by design

---

### Timeout Failures

**Signatures in logs:**
```
Error: The operation was canceled.
The job running on runner ... has exceeded the maximum execution time
```

**Diagnosis:**
1. Check which step timed out
2. Look for infinite loops, hung processes, or slow network calls

**Common fixes:**
- Add timeout to the specific step: `timeout-minutes: 10`
- Fix the underlying performance issue
- Split into parallel jobs

---

### Docker / Container Failures

**Signatures in logs:**
```
docker: Error response from daemon
failed to solve: ... not found
COPY failed: file not found in build context
```

**Diagnosis:**
1. Check Dockerfile for the failing step
2. Verify the referenced files exist in the repo

**Common fixes:**
- Fix path in COPY/ADD command
- Update base image tag
- Add missing file to `.dockerignore` exclusion or remove from it

---

---

## Not a Failure: Checks Stuck in `action_required`

A PR from a fork sits behind GitHub's fork-PR approval gate. The workflow
runs EXIST, `gh run list` shows them, and every one reports
`conclusion: action_required` until a maintainer approves them. Nothing has
executed, so there is no log to read and no fix to make on your branch.

```bash
gh run list --repo <upstream-repo> --branch <branch> \
  --json name,conclusion,status
```

Distinguish it from a real failure by the conclusion string: `action_required`
waits on a human, `completed` with a failing conclusion is yours.
`gh pr checks` printing nothing is consistent with BOTH (no check has
reported yet) and with a repo that has no CI configured — read the run list
to tell them apart.

These runs live in the UPSTREAM repo, not your fork: a `pull_request`
workflow executes in the BASE repository. Querying your own fork shows
nothing and can read as "CI never started" when it is in fact waiting.

The honest report is "CI awaits maintainer approval of the fork PR's
workflows" — not "green" (nothing ran) and not "failing" (nothing failed).

**Before you report the wait, establish that YOU cannot clear it.** Approval
requires write access on the upstream repo, which a fork owner does not
have:

```bash
gh api repos/<upstream-repo> --jq '.permissions'    # push:false => cannot approve
```

With `push`, `admin` and `maintain` all false, the approve endpoint is a
404 for your token and the wait is the maintainer's to end — say so instead
of retrying an approval that cannot succeed. Two things still make the
report useful rather than a dead end:

- **Name the pending runs and their head SHA**, so the maintainer approving
  them can see which commit they will run.
- **Offer the fork-side equivalent.** `workflow_dispatch` on your OWN fork
  against the same head SHA runs the same checks without the upstream's
  approval gate. Be explicit that it is not the upstream's verdict — it is
  the same workflow on the same commit, and it turns "waiting" into real
  signal.

**`gh pr checks` reporting nothing is NOT evidence that CI is healthy.**
It prints nothing both when no check has reported yet and when the repo has
no CI configured; the run list is what distinguishes them. A PR whose
`mergeStateStatus` is BLOCKED while `mergeable` is MERGEABLE is blocked on
a required check that has not reported — read the run list before calling
that a content problem.

---

## Auto-Fix Decision Tree

```
CI Failed
├── Test failure
│   ├── Assertion mismatch → update test or fix logic
│   └── Import/module error → add dependency
├── Lint failure → run formatter, fix style
├── Type error → fix types
├── Build failure
│   ├── Missing dep → add to requirements
│   └── Version conflict → update pins
├── Permission error → update workflow permissions (needs user)
└── Timeout → investigate perf (may need user input)
```

## Re-running After Fix

```bash
git add <fixed_files> && git commit -m "fix: resolve CI failure" && git push

# Then monitor
gh pr checks --watch 2>/dev/null || \
  echo "Poll with: curl -s -H 'Authorization: token ...' https://api.github.com/repos/.../commits/$(git rev-parse HEAD)/status"
```
