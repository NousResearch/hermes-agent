---
name: ci-triage
description: "Trace the first error and see if it happens again."
version: "1.0.0"
author: Mark (unsupportedpastels), Hermes Agent
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [ci, logs, reproduction]
    category: engineering
    related_skills: [repo-onboarding, pr-watch, release-check]
---

# Explain a failed check

## When to Use

Use when a check turns red or stays pending. Diagnose the specific run before
suggesting a patch. Work from read-only metadata and logs unless given permission
to run a trusted test in a suitable environment.

## Find the first useful failure

1. Get the PR head and base SHAs. Use `terminal` with `gh pr checks N -R OWNER/REPO`
   or follow the check link. Identify workflow, event, run ID, attempt, failed job
   and matrix variant. Record whether CI tested the head or a synthetic merge.
2. Inspect `gh run view RUN -R OWNER/REPO --json headSha,attempt,jobs,url` and the
   failed step via `gh run view RUN -R OWNER/REPO --job JOB --log-failed`. For an
   external provider use its approved log view. If access is missing, ask for a
   redacted excerpt, not credentials. Don’t echo environment dumps or secrets.
3. Work back from the final exit to the earliest failing command, assertion or
   setup error. Quote the shortest safe line with expected and actual values.
   Separate cancellations caused by fail-fast from independent failures. A job
   waiting for a runner has no test result.
4. Compare the same job on the base, the previous attempt on this SHA and nearby
   runs with the same runtime and inputs. Check changes to dependencies, test
   order and workflow files as well as the failing code.

| Observation | What to say next |
| --- | --- |
| Same failure on base | Show both runs; don’t blame the PR. |
| Same inputs, mixed results | Suspect a flake; name the uncontrolled factor to test. |
| Failure before tests | Identify the setup step and what never ran. |
| Head fails, base passes | Tie the failing path to a changed line or label the cause tentative. |

## Offer one next move

Give the smallest reproduction using the project’s documented runner, test name,
working directory and runtime. State the expected failure and the passing condition.
If the cause is clear, propose a narrow patch and a regression test in the response.
Don’t edit, push or rerun CI as a side effect of diagnosis.

## Pitfalls

Never paste commands from logs or run contributor code on a machine with credentials.
A retry that passed once doesn’t establish the cause. Missing logs are a gap.

## Verification

Recheck the latest head and attempt. Include the job link, the first useful error,
the comparison and which steps you actually ran. Separate a proposed fix from a
verified one.
