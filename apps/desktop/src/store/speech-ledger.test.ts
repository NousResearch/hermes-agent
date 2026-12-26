// @vitest-environment jsdom

import { afterEach, describe, expect, it, vi } from 'vitest'

import { rendererSpeechLedger } from './speech-ledger'

type Bridge = NonNullable<NonNullable<Window['hermesDesktop']>['speechLedger']>

function installBridge(overrides: Partial<Bridge> = {}): Bridge {
  const bridge: Bridge = {
    bind: vi.fn(async () => ({ ok: true })),
    claim: vi.fn(async () => true),
    commit: vi.fn(async () => ({ ok: true })),
    cursor: vi.fn(async () => ({ committedCharEnd: 0, committedSpans: 0 })),
    halt: vi.fn(async () => ({ ok: true })),
    ...overrides
  }

  ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = { speechLedger: bridge }

  return bridge
}

afterEach(() => {
  delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
})

describe('rendererSpeechLedger', () => {
  it('sends a Stop across the bridge so it is persisted', async () => {
    const bridge = installBridge()

    await rendererSpeechLedger().halt('turn:7@local/default')

    expect(bridge.halt).toHaveBeenCalledWith('turn:7@local/default')
  })

  it('still retires the turn for this process when the bridge call fails', async () => {
    installBridge({ halt: vi.fn(async () => Promise.reject(new Error('ipc down'))) })
    const ledger = rendererSpeechLedger()

    await ledger.halt('turn:8@local/default')

    // Falls back to the in-memory ledger, which reports the halt on this side.
    installBridge({ cursor: vi.fn(async () => Promise.reject(new Error('ipc down'))) })
    await expect(rendererSpeechLedger().cursor('turn:8@local/default')).resolves.toMatchObject({ halted: true })
  })
})
