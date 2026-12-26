// Tell the user, once, when Hermes recovered from something they did not ask for.
//
// Two cases end in an app that looks fine but quietly lost state, with nothing
// on screen explaining why:
// - the window's renderer process died (Chromium reason `crashed`, `oom`,
//   `killed`) and the lifecycle reloaded it — the chat just blinks back;
// - the previous run never reached a normal quit (crash, force-quit, power
//   loss) — the next launch looks like any other. An OS shutdown signal is not
//   in that set on Linux: the tracker records SIGTERM/SIGHUP exits as intended
//   before the process dies, so a reboot does not read as a crash.
//
// This module only RECORDS those facts and hands them to the renderer once.
// It never uploads anything and never claims a cause it cannot know: Chromium's
// `killed` says something outside the window ended it, not that memory ran out.

import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import path from 'node:path'
import process from 'node:process'

export const RUN_STATE_FILENAME = 'desktop-run-state.json'

export type CrashRecoveryNotice =
  | { kind: 'renderer-recovered'; reason: string; at: number }
  | { kind: 'previous-run-unclean'; startedAt: number | null; version: string | null }

interface RunState {
  state: 'running' | 'clean'
  startedAt?: number
  version?: string
}

export interface RunStateStore {
  read(): string | null
  write(text: string): void
}

/** `userDataDir` is read per call: Electron's userData path can be overridden before ready. */
export function fileRunStateStore(userDataDir: () => string): RunStateStore {
  const file = () => path.join(userDataDir(), RUN_STATE_FILENAME)

  return {
    read: () => {
      try {
        return readFileSync(file(), 'utf8')
      } catch {
        return null
      }
    },
    write: text => {
      mkdirSync(userDataDir(), { recursive: true })
      writeFileSync(file(), text, 'utf8')
    }
  }
}

function parseRunState(text: string | null): RunState | null {
  if (!text) {
    return null
  }

  try {
    const value = JSON.parse(text) as Partial<RunState> | null

    if (value && (value.state === 'running' || value.state === 'clean')) {
      return value as RunState
    }
  } catch {
    // A torn or foreign file proves nothing about the last run.
  }

  return null
}

// Reasons the lifecycle reloads for; anything else either never reloads or is a
// deliberate teardown (`clean-exit`) and gets no notice.
const RECOVERED_REASONS = new Set(['crashed', 'oom', 'killed', 'abnormal-exit', 'integrity-failure'])

export interface CrashRecoveryTracker {
  /** Primary instance only: read the last run's state, then mark this run as running. */
  beginRun(): void
  /** Every intentional exit path: quit, in-app relaunch, update handoff. */
  markCleanExit(): void
  /** A live window's renderer died; recorded only for reasons the app recovers from. */
  recordRendererGone(reason: unknown): void
  /** One-shot: the renderer asks once per load and clears the queue. */
  take(): CrashRecoveryNotice[]
}

export function createCrashRecoveryTracker(options: {
  store: RunStateStore
  version: string
  now?: () => number
  log?: (line: string) => void
  /** Test seams for the Linux shutdown-signal wiring; default to the live process. */
  platform?: string
  onSignal?: (signal: string, listener: () => void) => void
  exitProcess?: (code: number) => void
}): CrashRecoveryTracker {
  const now = options.now ?? Date.now
  const log = options.log ?? (() => undefined)
  let pending: CrashRecoveryNotice[] = []
  let runStarted = false
  let signalsArmed = false

  const write = (state: RunState) => {
    try {
      options.store.write(`${JSON.stringify(state)}\n`)
    } catch (error) {
      log(`[crash-notice] could not write run state: ${error instanceof Error ? error.message : String(error)}`)
    }
  }

  return {
    beginRun() {
      const previous = parseRunState(options.store.read())

      if (previous?.state === 'running') {
        log('[crash-notice] previous run did not reach a normal quit; will tell the user once')
        pending.push({
          kind: 'previous-run-unclean',
          startedAt: typeof previous.startedAt === 'number' ? previous.startedAt : null,
          version: typeof previous.version === 'string' ? previous.version : null
        })
      }

      // A Linux shutdown or logout ends the app with SIGTERM/SIGHUP without any
      // quit path running, which would otherwise leave the marker at `running`
      // and read as a crash on the next launch. Registering listeners takes over
      // the default terminate, so the handler writes the marker itself (already
      // synchronous) and exits; hard kills still leave the marker for the notice.
      if (!signalsArmed && (options.platform ?? process.platform) === 'linux') {
        signalsArmed = true
        for (const signal of ['SIGTERM', 'SIGHUP'] as const) {
          const arm = options.onSignal ?? ((name, listener) => process.on(name as NodeJS.Signals, listener))
          arm(signal, () => {
            write({ state: 'clean', version: options.version })
            ;(options.exitProcess ?? (code => process.exit(code)))(0)
          })
        }
      }

      runStarted = true
      write({ state: 'running', startedAt: now(), version: options.version })
    },
    markCleanExit() {
      // A pre-ready relaunch must leave the previous run’s marker for its successor.
      if (runStarted) {
        write({ state: 'clean', version: options.version })
      }
    },
    recordRendererGone(reason) {
      const value = typeof reason === 'string' ? reason : 'unknown'

      if (!RECOVERED_REASONS.has(value)) {
        return
      }

      // One notice per load is enough; a burst of crashes ends on the recovery page anyway.
      pending = pending.filter(notice => notice.kind !== 'renderer-recovered')
      pending.push({ kind: 'renderer-recovered', reason: value, at: now() })
    },
    take() {
      const notices = pending
      pending = []

      return notices
    }
  }
}
