Add a new setting `terminal.scratch_max_idle_hours` to this repository.

Requirements:
- Default value is 48.
- `hermes config get terminal.scratch_max_idle_hours` prints the current value.
- `hermes config set terminal.scratch_max_idle_hours 12` persists it, and the value is visible on the next `hermes config get`.
- The scratch pruner must use this setting instead of a hardcoded value.
- Add a test for the new setting.

Keep the change to `hermes_cli/`, `hermes_constants.py`, and `tests/`.
