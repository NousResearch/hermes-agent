// Rules a project command's environment must meet, shared by the renderer (which parses and
// shows `.hermes/commands.json` for review) and main (which spawns the reviewed run), so the
// review never shows a setting the run would leave out.

/** An environment variable name a preset may set. */
export const PROJECT_COMMAND_ENV_NAME = /^[A-Za-z_][A-Za-z0-9_]*$/

/** Most environment settings one preset may carry. */
export const MAX_PROJECT_COMMAND_ENV = 64
