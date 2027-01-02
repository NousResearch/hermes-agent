/** Local gateway bootstrap for the Ink TUI: run ui-tui's `gateway_bootstrap.py` on the install's
interpreter and parse its grant (or its named terminal failure). Kept out of the transport class;
Ink's `GatewayClient` passes it as the shared client's `connect`. */
import { execFile, spawn } from 'node:child_process'
import { resolve } from 'node:path'
import { promisify } from 'node:util'

import type { GatewayConnection } from '@hermes/shared/gateway-client'

import { pythonHelperPath } from './lib/pythonHelpers.js'

const resolvePython = () => {
  // Trust HERMES_PYTHON only. The launcher guarantees it: hermes_cli/main.py
  // validates it and falls back to its own sys.executable, and the Nix
  // wrapper sets it too. So a TUI started the normal way already knows its
  // interpreter, and scanning VIRTUAL_ENV / .venv here can only find a
  // DIFFERENT python than the parent process runs on — with the pm store,
  // a stale venv path is actively dangerous (the interpreter a gateway
  // child gets must match the one that spawned it).
  const configured = process.env.HERMES_PYTHON?.trim()

  if (configured) {
    return configured
  }

  // The one case with no launcher above it: `pnpm run dev` / `pnpm start`
  // straight out of ui-tui/. A developer doing that runs inside their own
  // activated environment, so PATH is the right question there.
  return process.platform === 'win32' ? 'python' : 'python3'
}

/** gateway_bootstrap.py's verdict for an interpreter that cannot load Hermes or its dependencies. */
// execFile's error text is `Command failed: …` followed by the child's stderr, hence the line match.
export const isTerminalBootstrapFailure = (message: string) => /^gateway unavailable: /m.test(message)

// gateway_bootstrap.py answers within its start deadline (60 s, hermes_cli/gateway_runtime.py
// DEFAULT_ENSURE_TIMEOUT), cold boot included. The helper is killed only after that plus interpreter
// start, dependency activation and the ticket mint, so a slow start ends in its verdict, not a kill.
const BOOTSTRAP_ENSURE_DEADLINE_MS = 60_000
const BOOTSTRAP_HELPER_GRACE_MS = 15_000

/** How every helper run starts: the script's path, and the working directory and environment it needs. */
const helper = () => {
  const root = process.env.HERMES_PYTHON_SRC_ROOT ?? resolve(import.meta.dirname, '../../')

  return {
    options: { cwd: root, env: { ...process.env, PYTHONPATH: root, HERMES_PYTHON_SRC_ROOT: root } },
    script: pythonHelperPath('gateway_bootstrap.py', root)
  }
}

/** Save prompts the gateway did not, with the gateway's own credential check (`--save-prompts`). The child
 *  is detached: it finishes on its own when the TUI exits first. Rejects when the helper cannot run. */
export const savePromptsLocally = (prompts: string[]): Promise<void> =>
  new Promise((done, fail) => {
    const { options, script } = helper()

    const child = spawn(resolvePython(), [script, '--save-prompts'], {
      ...options,
      detached: true,
      stdio: ['pipe', 'ignore', 'ignore'],
      windowsHide: true
    })

    child.on('error', fail)
    child.on('exit', code => (code === 0 ? done() : fail(new Error(`saving prompt history exited with ${code}`))))
    child.stdin.on('error', () => undefined) // a helper that died early: its exit code reports it
    child.stdin.end(JSON.stringify(prompts))
  })

export const bootstrapLocalGateway = async (start: boolean, recover = false): Promise<GatewayConnection> => {
  const { options, script } = helper()

  const { stdout } = await promisify(execFile)(
    resolvePython(),
    [script, ...(start ? ['--start'] : recover ? ['--recover'] : [])],
    { ...options, timeout: BOOTSTRAP_ENSURE_DEADLINE_MS + BOOTSTRAP_HELPER_GRACE_MS, maxBuffer: 1024 * 1024 }
  )

  return JSON.parse(stdout) as GatewayConnection
}
