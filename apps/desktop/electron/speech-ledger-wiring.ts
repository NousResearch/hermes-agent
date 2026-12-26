/**
 * The SpeechLedger IPC GATE.
 *
 * The ledger's single writer lives in the MAIN process; the renderer reaches it
 * through the `hermes:speech:ledger:*` handlers and the `speechLedger` preload
 * bridge. Those are three separate wirings that must agree:
 *
 *   1. `ipcMain.handle` for cursor / commit / bind / claim / release
 *   2. a synchronous "is it wired?" answer the preload can read
 *   3. `contextBridge` exposing `speechLedger` ONLY when (1) is true
 *
 * Wiring (1) with `ipcMain.handle` calls one by one is not atomic: if the third
 * throws (a duplicate channel from a hot reload, a bad listener), the first two
 * stay registered. The renderer then calls the ledger over IPC, the call
 * REJECTS, `rendererSpeechLedger()` swallows it and degrades to the IN-MEMORY
 * ledger — the app believes it is durable while nothing is persisted. That is
 * the half-wired state this module exists to make unrepresentable.
 *
 * `wireSpeechLedger` is all-or-nothing: every handler registers, or every
 * handler that had registered is removed again and the gate reports `false`
 * (so preload omits `speechLedger`, and the renderer's documented in-memory
 * fallback is an honest degradation instead of a lie).
 */

import type { SpeechLedger } from './speech-ledger'

/** Raw electron `ipcMain` surface this gate needs (narrowed so tests can fake it). */
export interface LedgerIpc {
  handle(channel: string, listener: (event: unknown, arg?: unknown) => unknown): void
  removeHandler(channel: string): void
  on(channel: string, listener: (event: { returnValue?: unknown }) => void): void
}

/** Preload reads this synchronously before exposing `speechLedger`. */
export const SPEECH_LEDGER_AVAILABLE_CHANNEL = 'hermes:speech:ledger:available'

export const CURSOR_CHANNEL = 'hermes:speech:ledger:cursor'
export const COMMIT_CHANNEL = 'hermes:speech:ledger:commit'
export const BIND_CHANNEL = 'hermes:speech:ledger:bind'
export const CLAIM_CHANNEL = 'hermes:speech:ledger:claim'
export const RELEASE_CHANNEL = 'hermes:speech:ledger:release'
export const HALT_CHANNEL = 'hermes:speech:ledger:halt'
export const ORPHANS_CHANNEL = 'hermes:speech:ledger:orphans'
export const PLAYED_CHANNEL = 'hermes:speech:ledger:played'

export const SPEECH_LEDGER_CHANNELS = [
  CURSOR_CHANNEL,
  COMMIT_CHANNEL,
  BIND_CHANNEL,
  CLAIM_CHANNEL,
  RELEASE_CHANNEL,
  HALT_CHANNEL,
  ORPHANS_CHANNEL,
  PLAYED_CHANNEL
] as const

/** The part of a page's `webContents` that says when the page is gone. */
interface PageLifetime {
  on(event: string, listener: () => void): unknown
}

/** A reload, a crash and a closed window all end the page without a word from it. */
const PAGE_GONE = ['did-navigate', 'render-process-gone', 'destroyed'] as const

/** Remembers which claimants live in which page, and releases their claims when that page is gone:
 *  the page that replaces it would otherwise wait out the claim's lifetime. */
function claimantTracker(ledger: SpeechLedger) {
  const byPage = new WeakMap<object, Set<string>>()

  return (sender: PageLifetime | undefined, windowId: string): void => {
    if (!sender) {
      return
    }

    const known = byPage.get(sender)

    if (known) {
      known.add(windowId)

      return
    }

    const claimants = new Set([windowId])

    byPage.set(sender, claimants)

    for (const event of PAGE_GONE) {
      sender.on(event, () => {
        for (const claimant of claimants) {
          void ledger.release?.(claimant)
        }

        claimants.clear()
      })
    }
  }
}

/**
 * Register every ledger handler, atomically.
 *
 * @returns true when ALL channels are registered; false when none are (the
 *          partial registrations were rolled back).
 */
export function wireSpeechLedger(
  ipc: LedgerIpc,
  ledger: SpeechLedger,
  warn: (message: string) => void = () => undefined
): boolean {
  // The availability answer must exist BEFORE any handler: a preload that asks
  // early must be told the truth (false), never left with no answer at all.
  let wired = false

  ipc.on(SPEECH_LEDGER_AVAILABLE_CHANNEL, event => {
    event.returnValue = wired
  })

  const track = claimantTracker(ledger)

  const handlers: Array<[string, (event: unknown, arg?: unknown) => unknown]> = [
    [CURSOR_CHANNEL, (_event, turnId) => ledger.cursor(String(turnId ?? ''))],
    [
      COMMIT_CHANNEL,
      async (_event, entry) => {
        if (!entry || typeof entry !== 'object') {
          return { ok: false }
        }

        await ledger.commit(entry as Parameters<typeof ledger.commit>[0])

        return { ok: true }
      }
    ],
    [
      BIND_CHANNEL,
      async (_event, request) => {
        const pendingTurnId = String((request as { pendingTurnId?: unknown })?.pendingTurnId ?? '')
        const turnId = String((request as { turnId?: unknown })?.turnId ?? '')

        await ledger.bind(pendingTurnId, turnId)

        return { ok: true }
      }
    ],
    [
      CLAIM_CHANNEL,
      (event, request) => {
        const turnId = String((request as { turnId?: unknown })?.turnId ?? '')
        const windowId = String((request as { windowId?: unknown })?.windowId ?? '')

        track((event as { sender?: PageLifetime } | undefined)?.sender, windowId)

        return ledger.claim(turnId, windowId)
      }
    ],
    [
      RELEASE_CHANNEL,
      async (_event, request) => {
        const turnId = String((request as { turnId?: unknown })?.turnId ?? '')
        const windowId = String((request as { windowId?: unknown })?.windowId ?? '')

        await ledger.release?.(windowId, turnId)

        return { ok: true }
      }
    ],
    [
      HALT_CHANNEL,
      async (_event, turnId) => {
        await ledger.halt(String(turnId ?? ''))

        return { ok: true }
      }
    ],
    [ORPHANS_CHANNEL, (_event, withinMs) => ledger.orphans?.(Number(withinMs) || 0) ?? []],
    [PLAYED_CHANNEL, (_event, withinMs) => ledger.played?.(Number(withinMs) || 0) ?? []]
  ]

  const registered: string[] = []

  try {
    for (const [channel, listener] of handlers) {
      ipc.handle(channel, listener)
      registered.push(channel)
    }
  } catch (error) {
    for (const channel of registered) {
      try {
        ipc.removeHandler(channel)
      } catch {
        // Best effort: the gate still reports false, so preload stays closed.
      }
    }

    warn(
      `speech ledger IPC NOT wired (rolled back ${registered.length}/${SPEECH_LEDGER_CHANNELS.length}): ` +
        `${error instanceof Error ? error.message : String(error)}`
    )

    return false
  }

  wired = true

  return true
}
