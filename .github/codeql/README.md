# CodeQL setup

Everything the CodeQL scan needs beyond GitHub's stock queries, and the checks that keep it
honest. The workflow is `.github/workflows/codeql.yml`.

| Path | What it is |
|---|---|
| `queries/hermes-python/` | Local queries that replace noisy stock ones, each with a help file |
| `extensions/hermes-path-validators/` | Model pack: tells CodeQL which functions validate a path |
| `suites/` | Extra stock queries selected by id, per language |
| `canaries/` | Code that is wrong on purpose, to test that the scan still catches it |
| `trusted-functions.json` | Hashes of the functions the queries trust by name |

## Checks on the setup

| Check | Runs | Fails when | What to do |
|---|---|---|---|
| Canaries (`codeql-canaries.yml`) | Weekly, and on pull requests that touch the setup | A canary that should alert is clean, or one that should be clean alerts | A query, model, suite or exclusion stopped working. Fix it, or fix the canary if the expectation was wrong. `canaries/README.md` |
| Trusted functions (step in `repo-guards.yml`) | Every pull request | The code of a pinned function changed, or the function is gone, or a same-named function appeared elsewhere for a helper the queries trust by name (`trusted_by_name`) | Confirm it still guarantees what `trusted_for` says, then run `python scripts/ci/check_codeql_trusted_functions.py --update` and commit the pin file; rename a lookalike |
| Alert-count drift (`drift` job in `codeql.yml`) | After each weekly scan | A query stopped running, or a count moved by 5 alerts and 25% (10 and 15% for a category total) | Find the cause. A large refactor or a deliberate setup change is fine; an exclusion or extractor problem is not |
| Count comparison (step in the canary run) | With the canaries | Never: advisory | Read the table in the run summary before approving a change to the setup |

A scheduled run that fails opens a new issue titled "CodeQL scan needs attention (date)". A
second failure within a day of an issue that is still open is added to it as a comment. Set the repository variable `CODEQL_NOTIFY_TEAM` to
`org/team-slug` to have the issue mention that team.

To test the notification, dispatch either workflow with `notify` on a branch where it will fail
(`gh workflow run codeql-canaries.yml --ref <branch> -f notify=true`).

## Changing the setup

- A change to a query, model, suite or to `paths-ignore` should come with a canary that fails
  without it.
- Path exclusions change results in code that is still scanned, because CodeQL follows data
  across files. Read the count comparison after changing one.
- The stock Python queries that local ones replace are switched off by id in
  `codeql.yml`. Switching one back on doubles its results; removing a local query without
  switching the stock one back on drops that coverage.
