import { describe, expect, it, vi } from 'vitest'

import type { SpeechLedger } from './speech-ledger'
import type { LedgerIpc } from './speech-ledger-wiring'
import { BIND_CHANNEL, HALT_CHANNEL, SPEECH_LEDGER_AVAILABLE_CHANNEL, SPEECH_LEDGER_CHANNELS, wireSpeechLedger } from './speech-ledger-wiring'

function stubLedger(): SpeechLedger {
  return {
    bind: vi.fn(async () => undefined),
    claim: vi.fn(async () => true),
    commit: vi.fn(async () => undefined),
    cursor: vi.fn(async () => ({ committedCharEnd: 0, committedSpans: 0 })),
    halt: vi.fn(async () => undefined)
  } as unknown as SpeechLedger
}

/**
 * A minimal stand-in for `ipcMain`. `failOn` makes `handle()` throw for one
 * channel, which is how a half-wiring would arise in the real process (a
 * duplicate registration from a hot reload, an invalid listener).
 */
function fakeIpc(failOn?: string) {
  const handled = new Map<string, (event: unknown, arg?: unknown) => unknown>()
  const removed: string[] = []
  let availability: ((event: { returnValue?: unknown }) => void) | undefined

  const ipc: LedgerIpc = {
    handle(channel, listener) {
      if (channel === failOn) {
        throw new Error(`duplicate channel ${channel}`)
      }

      handled.set(channel, listener)
    },
    on(channel, listener) {
      if (channel === SPEECH_LEDGER_AVAILABLE_CHANNEL) {
        availability = listener
      }
    },
    removeHandler(channel) {
      removed.push(channel)
      handled.delete(channel)
    }
  }

  return {
    askAvailability: (): unknown => {
      const event: { returnValue?: unknown } = {}

      availability?.(event)

      return event.returnValue
    },
    handled,
    hasAvailabilityListener: (): boolean => availability !== undefined,
    ipc,
    removed
  }
}

describe('wireSpeechLedger (all-or-nothing IPC gate)', () => {
  it('registers every ledger channel and reports the ledger available', () => {
    const rig = fakeIpc()
    const warned: string[] = []

    expect(wireSpeechLedger(rig.ipc, stubLedger(), m => warned.push(m))).toBe(true)
    expect([...rig.handled.keys()].sort()).toEqual([...SPEECH_LEDGER_CHANNELS].sort())
    expect(rig.askAvailability()).toBe(true)
    expect(warned).toEqual([])
  })

  it('cannot leave a HALF-WIRED ledger: a mid-registration failure rolls every channel back', () => {
    const rig = fakeIpc(BIND_CHANNEL)
    const warned: string[] = []

    expect(wireSpeechLedger(rig.ipc, stubLedger(), m => warned.push(m))).toBe(false)

    // The load-bearing assertion: NOT one channel survives. A surviving handler
    // would answer IPC calls while the rest of the lane is absent.
    expect(rig.handled.size).toBe(0)
    expect(rig.removed).toContain('hermes:speech:ledger:cursor')
    expect(rig.removed).toContain('hermes:speech:ledger:commit')
    expect(warned).toHaveLength(1)
    expect(warned[0]).toContain(`rolled back 2/${SPEECH_LEDGER_CHANNELS.length}`)
  })

  it('answers the availability probe with FALSE when the wiring failed, so preload omits the bridge', () => {
    const rig = fakeIpc(BIND_CHANNEL)

    wireSpeechLedger(rig.ipc, stubLedger(), () => undefined)

    expect(rig.hasAvailabilityListener()).toBe(true)
    expect(rig.askAvailability()).toBe(false)
  })

  it('the availability listener exists even before wiring, so an early probe is never unanswered', () => {
    const rig = fakeIpc()

    expect(rig.hasAvailabilityListener()).toBe(false)

    const wired = wireSpeechLedger(rig.ipc, stubLedger(), () => undefined)

    expect(wired).toBe(true)
    expect(rig.hasAvailabilityListener()).toBe(true)
  })

  it('routes a Stop to the ledger, so the durable halt is reachable from the renderer', async () => {
    const rig = fakeIpc()
    const ledger = stubLedger()

    wireSpeechLedger(rig.ipc, ledger, () => undefined)
    await rig.handled.get(HALT_CHANNEL)?.({}, 'turn:42@local/default')

    expect(SPEECH_LEDGER_CHANNELS).toContain(HALT_CHANNEL)
    expect(ledger.halt).toHaveBeenCalledWith('turn:42@local/default')
  })
})
