---
sidebar_position: 12
sidebar_label: "Code Review in CI (GitHub Actions, GitLab)"
title: "Code Review in CI with GitHub Actions or GitLab CI"
description: "Run Hermes as a pinned, read-only CI job that reviews pull and merge requests, rechecks earlier findings on every push, and posts one comment from a separately trusted job"
---

# Code Review in CI with GitHub Actions or GitLab CI

Hermes ships a review job for CI. It runs where the pull request's code is untrusted, never executes
that code, and hands a JSON report to a second, trusted job that posts one review comment. On every
new push it rechecks the earlier findings, so the comment shows what was fixed, what is still open,
what is new, and what could not be verified.

Unlike the [webhook guide](./webhook-github-pr-review.md) and the [cron guide](./github-pr-review-agent.md),
there is no gateway, public endpoint or always-on machine: each review is one CI job.

## How it is split

| Job | Runs on | Has | Does |
|---|---|---|---|
| Review | `pull_request` (GitHub) / MR pipeline (GitLab) | read-only token, your provider key (not on forks) | diffs base...head, runs Hermes, writes `report.json` |
| Publish | `workflow_run` from the default branch (GitHub) / protected-variable job (GitLab) | write token | re-validates the report, re-reads the PR, upserts one comment |

What the review job guarantees:

- **The code under review never runs.** The diff is read with `git diff --no-ext-diff --no-textconv`
  and pasted into the prompt. Hermes runs with `--safe-mode` (no user config, AGENTS.md, plugins or
  MCP) and only the `clarify` toolset, so the model has no terminal, file or network tool.
- **Explicit provider and model.** Both are required inputs; nothing is auto-detected.
- **Bounded time.** `timeout-minutes` caps the review; going over kills Hermes and fails the job.
- **Version pinned.** The action installs Hermes from its own commit, so pinning the action to a
  commit SHA pins the reviewer too.
- **Fork pull requests get no secrets.** Without the provider key the review skips cleanly (exit 0,
  `status: skipped`) instead of failing.

What the publish job checks before it writes anything: the report's schema; that it names this
repository and exactly the head commit the triggering run built; that the pull request is still open
at that commit (a report for an older push is dropped as stale); and that the pull request is not from
a fork, unless you opt in. It only reads state back from comments its own identity wrote, so a comment
someone else crafts with the same marker is ignored.

## GitHub Actions

Add two workflows. Replace `<commit-sha>` with a full commit SHA of `NousResearch/hermes-agent`.

`.github/workflows/hermes-review.yml`:

```yaml
name: Hermes review

on:
  pull_request:
    types: [opened, synchronize, reopened, ready_for_review]

permissions:
  contents: read
  pull-requests: read

concurrency:
  group: hermes-review-${{ github.event.pull_request.number }}
  cancel-in-progress: true

jobs:
  review:
    if: ${{ !github.event.pull_request.draft }}
    runs-on: ubuntu-latest
    timeout-minutes: 20
    steps:
      - uses: NousResearch/hermes-agent/integrations/ci_review/github@<commit-sha>
        with:
          provider: openrouter
          model: nousresearch/hermes-4-405b
          key-var: OPENROUTER_API_KEY
          api-key: ${{ secrets.OPENROUTER_API_KEY }}
          timeout-minutes: 10
```

`.github/workflows/hermes-review-publish.yml`:

```yaml
name: Hermes review publish

on:
  workflow_run:
    workflows: [Hermes review]
    types: [completed]

permissions:
  actions: read
  pull-requests: write

jobs:
  publish:
    if: github.event.workflow_run.event == 'pull_request' && github.event.workflow_run.conclusion != 'cancelled'
    runs-on: ubuntu-latest
    timeout-minutes: 5
    environment: hermes-review
    steps:
      - uses: NousResearch/hermes-agent/integrations/ci_review/github/publish@<commit-sha>
```

`workflow_run` always runs the publish workflow as it exists on your default branch, so a pull request
cannot change what the publisher does. To make a maintainer approve each post, add required reviewers
to the `hermes-review` environment (repository **Settings → Environments**). Do not switch the review
workflow to `pull_request_target`: the action refuses any event other than `pull_request`.

### Review action inputs

| Input | Default | Meaning |
|---|---|---|
| `provider` | required | Inference provider, e.g. `openrouter`, `anthropic`, `custom` |
| `model` | required | Model id for that provider |
| `key-var` | required | Environment variable the provider reads its key from, e.g. `OPENROUTER_API_KEY` |
| `api-key` | `""` | The key, from a secret. Empty (forks) = skip |
| `base-url` | `""` | Endpoint for `provider: custom` |
| `timeout-minutes` | `10` | Wall-clock cap; exceeding it fails the job |
| `max-turns` | `8` | Model turn cap |
| `max-diff-bytes` | `200000` | Larger diffs are truncated and the report says so |
| `instructions` | `""` | Extra review instructions |

Outputs: `status` (`ok`, `skipped`, `failed`, `timeout`), `findings` (count) and `report` (path). The
report is also uploaded as the `hermes-review` artifact. Publish inputs: `allow-forks` (default
`false`), `trusted-author` (default `github-actions[bot]`; set it to your app's login when you pass a
GitHub App token).

## Rechecking findings on each push

The comment carries hidden state: the commit it reviewed and a fingerprint per finding (file path plus
normalized title, not the line number, so moved code keeps its identity). On the next push the review
job passes the earlier findings to the model and asks for a verdict on each; the publisher then decides:

| Section | When |
|---|---|
| **New** | Found now, not reported before |
| **Still outstanding** | Reported before and still present |
| **Resolved** | The reviewer says fixed **and** that file changed since the reviewed commit |
| **Unverified** | No verdict, or "fixed" for a file nobody touched |
| **Not carried over** | History was rewritten (force push): a full review replaces the old findings |

A review that fails or times out never marks anything resolved: the comment says the recheck did not
finish, keeps every earlier finding as unverified, and the reviewed commit stays where it was. The same
delivery arriving twice (a re-run, a duplicate event) writes nothing the second time.

## GitLab CI

Include the template, pinned to the same commit you set in `HERMES_REVIEW_REF`:

```yaml
include:
  - remote: https://raw.githubusercontent.com/NousResearch/hermes-agent/<commit-sha>/integrations/ci_review/gitlab/hermes-review.gitlab-ci.yml

variables:
  HERMES_REVIEW_REF: <commit-sha>
  HERMES_REVIEW_PROVIDER: openrouter
  HERMES_REVIEW_MODEL: nousresearch/hermes-4-405b
  HERMES_REVIEW_KEY_VAR: OPENROUTER_API_KEY
```

Then add two CI/CD variables (**Settings → CI/CD → Variables**):

- `HERMES_REVIEW_API_KEY`: masked. Pipelines of fork merge requests do not receive it and the review
  skips with a clear message.
- `HERMES_REVIEW_GITLAB_TOKEN`: masked **and protected**, a project access token with `api` scope. Only
  the `hermes-review-publish` job reads it, and its rule requires it, so in any pipeline without
  protected variables the write job does not exist.

The `hermes-review` job reviews the MR diff (`CI_MERGE_REQUEST_DIFF_BASE_SHA` to the source head),
uploads `hermes-review/report.json`, and publishes the findings as a Code Quality report, so they show
in the merge request widget even with no token. The publish job upserts one note; a maintainer re-running
the pipeline updates that note instead of adding another. Fork merge requests are not published unless
you set `HERMES_REVIEW_ALLOW_FORKS: "true"`; remember that a pipeline a maintainer runs for a fork uses
the fork's `.gitlab-ci.yml`, so read it first.

Set `HERMES_REVIEW_TIMEOUT_MINUTES` (default `10`) and `HERMES_REVIEW_BASE_URL` (for `custom`) as needed.

## Running the review anywhere else

Both halves are plain Python scripts with no dependencies beyond Hermes itself:

```bash
HERMES_REVIEW_API_KEY=... python integrations/ci_review/review_run.py \
  --repo-dir . --repo org/repo --number 42 --base "$BASE" --head "$HEAD" \
  --provider openrouter --model nousresearch/hermes-4-405b --key-var OPENROUTER_API_KEY \
  --timeout 600 --out report.json
```

Exit codes: `0` ok or skipped, `3` failed, `4` timed out. `review_publish.py publish` exits `0` when it
posted or deliberately skipped (stale head, fork, duplicate), `2` when it rejected the report, and `5` on
an API failure.
