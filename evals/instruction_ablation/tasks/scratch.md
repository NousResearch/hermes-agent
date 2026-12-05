Add a `hermes scratch` subcommand to this repository.

Behavior:
- `hermes scratch` prints the active profile's scratch directory as an absolute path, and creates it if it is missing.
- `hermes scratch --json` prints `{"scratch": "<absolute path>"}` instead.
- Add a test for the new command.

Keep the change to `hermes_cli/` and `tests/`. Do not modify anything outside those two directories.
