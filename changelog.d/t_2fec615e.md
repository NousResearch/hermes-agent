kind: Fixed
task: t_2fec615e

A card's `skills` tag is now checked against the assignee profile's installed
skill tree at two points instead of never. Before, a phantom tag dispatched a
worker the gateway refused at launch (`unknown_skill`): the child exited rc=1
with empty output, the dispatcher retried its budget and gave up, and the
board log carried only `[kanban-worker-exit] rc=1`. Card create now raises
naming each unresolvable skill; the dispatcher's claim writes a visible
`worker_skill_missing` event naming them, and refuses the spawn (a named
`spawn_failed` the circuit breaker blocks on) when nothing listed resolves.
Cards with no tag, or tags that resolve, are untouched.
