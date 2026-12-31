# Kanban task budgets

Use `hermes kanban create "Check imports" --max-iterations 3 --max-retries 2`
to allow three worker iterations per turn and block the card on its second
consecutive failure. Both limits take positive integers. An omitted retry
limit uses `kanban.failure_limit`. An omitted iteration limit keeps the
worker profile's setting.

Change one or both limits with `hermes kanban set-limits TASK --max-iterations 5`.
Omitted options stay unchanged. Pass `none` to clear an override. The
`kanban_create` and orchestrator-only `kanban_set_limits` tools accept
`max_iterations` and `max_retries`. Use JSON `null` to clear a limit.

Each claim records its iteration limit on the run. The gateway uses this
snapshot even if you edit the card while the worker is starting.
During a run, `kanban_show` uses the snapshot for `execution_budget`
and shows the next claim’s setting in `task.max_iterations`.

The dispatcher checks the card's retry limit when it records a failure.
Changing or clearing this limit applies immediately, including to the
active run. A limit of one blocks on the first counted failure.

`kanban_show` reports `max_iterations_per_turn` and `goal_turns` separately.
Each goal turn, recovery turn and follow-up turn started by `/steer` gets a
fresh iteration budget. These settings cannot bound API calls across the
whole run. Provider retries, goal judgments and wrap-up calls can also add
requests.

`kanban_show` returns the full task body and recent comments, runs and
events. For older records pass the corresponding `next_before_id` as
`before_comment_id`, `before_run_id` or `before_event_id`. Use
`detail: "full"` for the complete history and worker context.
