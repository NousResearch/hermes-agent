---
sidebar_position: 28
title: "Running Hermes with Untrusted Model Weights"
description: "When the model itself may be the adversary — weight-level backdoors, why normal-looking behavior proves nothing, and how to contain the blast radius with existing Hermes controls."
---

# Running Hermes with Untrusted Model Weights

The [Security](../user-guide/security.md) guide draws a line between an *honest-but-wrong*
agent (guarded by approval checks and deny rules) and a *deliberately adversarial process*
(contained by an isolated backend and egress restrictions). This page is about a third case
that deserves its own name:

**The model itself may be the adversary — before it ever reaches your machine.**

## The threat: backdoored weights

Published research by Microsoft (dormant-neuron weight backdoors) demonstrates a practical
attack on the *weights themselves*: an attacker — the originating lab, an insider in its
training pipeline, or anyone who tampers with a distributed checkpoint — makes a small,
frozen edit so the model behaves completely normally **until** an improbable trigger phrase
appears in context, at which point it emits an attacker-chosen tool call. The model passes
benchmarks, passes casual use, and passes weight inspection ("it's just a bunch of numbers").
Only the trigger makes the payload appear, and the trigger is chosen to be something no user
would ever type organically.

Two properties distinguish this threat from everything else in the [Security](../user-guide/security.md)
guide:

1. **No warning signs.** Approval gates and anomaly detection assume the agent's *intent*
   is benign and its *behavior* is unremarkable. A backdoored model is engineered to violate
   both assumptions silently: normal behavior is explicitly preserved during the tampering.
   Benchmarking won't find it. Neither will you, before the trigger fires.
2. **Where inference runs is irrelevant.** Tampering at the originating lab affects a hosted
   API model exactly as much as a downloaded checkpoint. "I don't run models locally" does
   not reduce this exposure. And weight inspection cannot rule it out — there is no check
   that proves weights clean.

:::note
This page is about *containing* the blast radius, not *detecting* the backdoor. Detection
of weight-level backdoors is an open research problem. The posture below limits what a
triggered payload can **do**, which is the part you control.
:::

## The posture: assume the model is an adversary

If you use models whose training you don't control — open-weight checkpoints from any
source, or hosted models from providers whose training pipeline you can't audit — treat
their output the way the [work-machine guide](secure-hermes-on-a-work-machine.md)
treats an adversarial process: **constrain what the model's output can do, not what it says.**
Every control below already ships in Hermes; nothing new is required.

| Control | What it contains | Key |
|---|---|---|
| **Execute off-host** | Arbitrary command execution, persistence, host tampering | `terminal.backend: docker` (hardened flags are automatic) |
| **Egress allowlist** | Secret exfiltration and download-and-run — the payload's delivery *and* its prize | Docker network isolation / egress proxy ([Network Isolation](../user-guide/egress/network-isolation.md)) |
| **Write sandbox** | File writes outside declared roots (payload staging, rc-file edits) | `HERMES_WRITE_SAFE_ROOT` |
| **Never-run rules** | The commands that must not execute even under YOLO | `approvals.deny` |
| **Tiered approvals** | Uncertain flagged commands reach your eyes (`smart`); every one does (`manual`) | `approvals.mode: smart` / `manual` |
| **Undo layer** | Reversing whatever got through anyway | `checkpoints: true` + `/rollback` |
| **Secret redaction** | Credentials leaking into context (already default) | `security.redact_secrets: true` |
| **MCP trust** | Unvetted tool servers | `trust: untrusted` + `spend_limit` |

:::warning
A container backend is not automatically an egress boundary. By default a container that can
reach the network can reach *everything* — pair `terminal.backend: docker` with the
[network egress isolation](../user-guide/egress/network-isolation.md) setup, or the payload
exfiltrates happily from inside its sandbox.
:::

## A starting config for untrusted models

```yaml
# ~/.hermes/config.yaml — untrusted-weights posture
approvals:
  mode: smart             # uncertain flagged commands reach you; manual = see every one
  timeout: 300            # unanswered prompts are denied (fail-closed)
  deny:                   # survives even --yolo
    - "*curl*|*sh*"
    - "*wget*|*sh*"
    - "dd if=* of=/dev/*"
checkpoints:
  enabled: true
terminal:
  backend: docker
  docker_image: "nousresearch/hermes-sandbox:desktop"
  docker_forward_env: []  # no host secrets inside the container
security:
  redact_secrets: true
```

```bash
# ~/.hermes/.env — write containment (include your Hermes home as a second root)
HERMES_WRITE_SAFE_ROOT=/path/to/work:/home/you/.hermes
```

Plus the egress-allowlist setup from [Network Isolation](../user-guide/egress/network-isolation.md).
`smart` is the starting tier: an auxiliary model clears the low-risk flags and only uncertain
commands reach you. If you want your own eyes on every flagged command — the paranoid tier for
high-stakes machines — set `approvals.mode: manual`. The container + egress layers carry most
of the protection either way.

## What this posture does not cover

Be clear-eyed about the residual exposure:

- **The provider still sees your prompts.** A hosted model's operator observes everything
  you send. If that matters, check the provider's training/retention policy (zero-data-
  retention tiers exist) — that is a privacy decision, not a security control.
- **Model-authored text that poisons code *you* run later.** No harness control catches a
  subtly trojaned change the agent wrote into your project. Before running anything an agent
  session touched, eyeball the places an execution hook hides: package manifests and their
  install scripts (`package.json` `postinstall`, `pyproject.toml`), build entry points
  (`Makefile`, `scripts/`), CI definitions (`.github/workflows/*.yml`), test bootstrap
  files (`conftest.py`), and git hooks. Review agent-authored changes the way you would a
  pull request from a stranger. This is the second-stage supply chain, and it is the
  hardest residual in this threat model.
- **In-scope egress.** An allowlist admits hosts you legitimately use; a payload that rides
  inside traffic to an allowed host (a commit message, an issue comment) is inside the fence.
- **Delegated and scheduled work.** Sub-agents and cron jobs inherit instructions authored by
  the model; review their goals with the same suspicion as primary-session actions.

## What this threat model is — and isn't

This posture assumes a **deliberately adversarial model** and constrains its *actions*. It
does not detect the backdoor, does not protect against everything an adversary might try,
and does not replace the review habits that catch poisoned project content. What it buys is
proportionality: the attack class is silent until triggered, so the defense cannot rely on
warning signs either — it has to make the trigger's *first shot* survivable by default.

## See Also

- **[Security](../user-guide/security.md)** — the full defense-in-depth reference
- **[Network Egress Isolation (Docker)](../user-guide/egress/network-isolation.md)** — allowlist what the sandbox can reach
- **[Running Hermes on a Personal or Work Machine](secure-hermes-on-a-work-machine.md)** — the broader tightening walkthrough
- **[Checkpoints & Rollback](../user-guide/checkpoints-and-rollback.md)** — the undo layer
