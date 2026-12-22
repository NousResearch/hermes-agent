---
title: "Workflow internals"
---

# Workflow internals

A workflow definition belongs to one Hermes profile. Every run holds a copy of
its definition and input. Webhook and schedule admissions snapshot the saved
definition. An editor test can snapshot an unsaved draft.
See the [workflow setup guide](../user-guide/messaging/webhooks.mdx#route-a-signed-webhook-to-a-workflow)
for operator configuration.

## Follow an event through the code

| Area | Source | Responsibility |
| --- | --- | --- |
| Shared editor | `apps/shared/src/workflows` | `page.tsx` owns the draft and test fixtures. `step-test.tsx` edits pins and reads step results. `run-panel.tsx` controls saved runs and opens agent chats. |
| Desktop and Webapp | `apps/desktop/src/plugins/workflows/page.tsx` | Supplies plugin connections, CodeMirror, toasts, and navigation to the shared editor. |
| Standalone Dashboard | `web/src/pages/WorkflowsPage.tsx` | Supplies profile-scoped REST, browser editing controls, and the native Dashboard session route. |
| Dashboard API | `hermes_cli/web_routers/workflows.py` | Resolves the authenticated request's profile and handles definitions, run controls, and schedules. |
| Webhook | `gateway/platforms/webhook.py` | Authenticates and filters the event, applies the optional route transform, and acknowledges after admission commits. |
| Cron | `hermes_cli/workflows/schedule.py` | Installs a launcher for an ordinary no-agent job. Each fire admits a run and puts its ID in the cron output. |
| Graph | `hermes_cli/workflows/graph.py` | Validates version 1 definitions, output handles, and the acyclic execution order. Uses deterministic predicates. |
| Storage and execution | `hermes_cli/workflows/store.py`, `runner.py`, `steps.py` | Persists state, advances ready steps, and runs local scripts or submits turns to the canonical gateway. |

The editor keys queries by connection and profile. The standalone Dashboard
reads `dashboard.workflows` from the launch profile at startup and uses its
existing authenticated REST session for script authoring. The run panel renders the
definition saved with the selected run. An Agent node records the destination
profile and session ID, so **Open session** opens the chat on the same connection
even if the workflow belongs to a different profile.

## Toolbar and script editing

The shared canvas groups catalog entries by kind. An enabled plugin supplies
an optional icon name. Each host maps allowed names to its own glyphs. A drop
resolves the block ID, kind and version against the current profile's catalog.
A removed or incompatible registration cannot create a step from stale drag data.
The workflow stores the block reference and title, leaving icons out of the run contract.

Both editor sizes use the same CodeMirror view. **Format code** loads the
selected formatter on demand and applies the result as a single undoable edit.
The Python formatter uses a bundled Ruff WebAssembly module. JavaScript uses
Prettier with its Babel and ESTree plugins. The action skips stale results after
edits, editor changes, and read-only transitions. It leaves invalid scripts
and outputs above the 64 KiB source limit unchanged.

## Run ownership and checkpoints

1. `Store.admit()` writes the definition snapshot and a queued run together.
   A webhook or plugin trigger with the same delivery key and source returns the prior run on retry.
   Manual runs and cron fires get fresh IDs. The run records the selected
   trigger and marks the other trigger roots skipped. A scheduled launcher
   binds a particular node ID and a signed webhook matches its gateway route
   name. Existing single-trigger definitions still accept their old sources.
2. `runner.advance()` takes the run's cross-process file lock. The worker saves
   a node's running checkpoint before executing external work. Store writes
   use short transactions, so operator controls can update the run while the
   worker is waiting on a script or agent.
3. `runner._choose()` waits for all incoming predecessors to finish or skip.
   Each completed predecessor activates the edges whose `sourceHandle` matches
   its recorded output port. A node with zero live incoming edges is skipped.
   Independent ready branches can progress while another branch waits.
4. `runner._run_one()` rechecks controls when it commits the outcome. A confirmed
   cancel stops the graph. If an agent, script or plugin action already returned successfully,
   the cancelled node records `execution_outcome: completed_before_settlement`
   alongside any session or admission reference. The result payload is discarded.
   An unknown external outcome remains interrupted. After restart, recovery can
   continue completed checkpoints and due waits. A lost worker that left an
   active node is recorded as interrupted for operator review.

The store keeps the current run status, the next wake time, and the JSON
checkpoint in one SQLite transaction. Approval decisions write the
`approved` or `rejected` output to the node. A pending agent approval or
clarification is separately indicated on its run node, with the response
handled by the original chat. Wait nodes persist their deadline and resume
when the gateway's profile maintenance pass finds it due.

## Loop checkpoints

`graph.py` keeps item branches acyclic and assigns their nodes to one Loop.
`loops.py` opens each item through the Loop node and archives the body
checkpoints after they settle. The runner can resume a parked item after a
restart. Each Agent submission and Approval decision carries its iteration,
so they cannot overlap with the same step from a previous item. Completed item
history is bounded to 8 MiB per run and the Done result uses the ordinary
1 MiB node output limit. If either cap is exceeded, the run fails with its
already completed checkpoints available for inspection.

Agent requests and plugin handlers share `loops.occurrence_id()`. It hashes
the run ID and step ID using the existing agent encoding. A loop body adds
its owning loop ID and zero-based iteration index. Nested loops use the
full index path in place of the single index. The saved checkpoint contains
all of these fields, so recovery can identify an occurrence without reading
the event payload or repeating the action.

## Editor tests

`POST /api/workflows/{workflow}/test-runs` creates a durable test run. Supplying a
draft requires the same host execution access as the inline Script editor. When
a target is selected, `Store.admit_test()` finds the target's ancestors and records
every other step as outside the test scope. The regular runner follows the same
connection rules over the remaining steps.

The run stores test pins separately from its definition. Each pin names a step
output handle and a JSON value. When a pinned step would run, the runner records
the pinned result without starting that step's script, agent turn, timer, or approval.
Every other admission path uses the saved definition without test pins. Desktop
reconstructs a tested step's JSON input from the run payload and recorded live
parents, which avoids persisting a copy of every ancestor output at each step.

## Step inputs and profile access

Script and Agent steps receive `payload`, `inputs`, and `outputs`. Direct live
predecessors appear in `inputs`. `outputs` follows recorded live parents back
through the graph, so it can refer to a script result across an intervening
branch or approval node. Graph conditions use the same data envelope.

The workflow owner's home owns definitions, referenced script files, and run
history. Inline source is part of the saved definition and each admitted run
snapshot. At execution it is staged privately in the owner's scripts directory
so relative imports resolve from the same place as legacy scripts. Script
authoring and copying an existing file use the gateway's Desktop or Webapp host
execution access. The import route accepts only a reference from a saved step.

Agent nodes targeting another profile check that profile's `workflows.allow_from`
before opening a gateway connection. The destination gateway owns the session,
its tools, and its credential scope. Workflow history keeps the session
reference and a signal when the chat needs input.

## Sending a message from a workflow

Add a **Channel** step and connect the branch that should send a message.
For a single report after a list loop, connect the loop's **Done** output.
Connecting **Item** sends a message for each item.

Choose a messaging channel configured on the workflow owner's profile.
Email takes one address, an optional subject and a plain-text message.
SMS (Twilio) takes an international phone number such as `+12025550123`
and a message. Other adapters use their normal chat, room or recipient ID.

Each field accepts a **Fixed value** or a **From workflow** path. For example,
set a fixed address and select `inputs.summary.text` for the message from
a directly connected Summary step with ID `summary`. Use a trusted source for
dynamic recipients. Anyone who controls that field can direct the message.
Missing recipients fail the step without falling back to a home channel.

Editor tests check the resolved fields and channel availability without sending.
Live runs use the existing outbound adapter and treat the body as text, including
any `MEDIA:` lines. The step returns `platform` and `sent`. If delivery is
unconfirmed, check the destination before starting another run.

## Tests

- `tests/hermes_cli/test_workflows.py` covers graph behavior, script execution,
  controls across processes, draft tests, pinned output, and the dashboard and cron entry points.
- `tests/hermes_cli/test_workflow_blocks.py` covers plugin registration, delivery
  retries, distinct occurrences for identical items in serial and nested loops,
  and recovery after a worker stops during an action.
- `tests/gateway/test_workflow_webhook.py` covers signed admission and delivery
  retries.
- `tests/e2e/core/workflows/test_workflow_agent_profiles.py` exercises profile
  consent and a real gateway session with a loopback test provider.
- `apps/desktop/src/plugins/workflows/page.test.tsx` exercises graph authoring,
  testing unsaved changes, and approvals in the renderer.
