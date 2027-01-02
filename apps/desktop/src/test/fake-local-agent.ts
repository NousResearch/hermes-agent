import { vi } from 'vitest'

import type { LocalAgentAction, LocalAgentBridge, LocalAgentState } from '../../electron/local-agent/types'

export const MEGABYTE = 1024 ** 2

type Answers = Partial<Record<LocalAgentAction, Partial<LocalAgentState>>>

/** A main process that answers each command with `answers[command]` and announces it. */
export function fakeLocalAgent(initial: Partial<LocalAgentState> = {}, answers: Answers = {}) {
  const listeners = new Set<(state: LocalAgentState) => void>()
  let state: LocalAgentState = {
    borrowed: false,
    detail: null,
    error: null,
    installedSize: 2560 * MEGABYTE,
    received: 0,
    size: 750 * MEGABYTE,
    status: 'available',
    version: null,
    ...initial
  }
  const replies: Answers = {
    cancel: { status: 'available' },
    install: { status: 'downloading' },
    remove: { status: 'available' },
    repair: { status: 'downloading' },
    ...answers
  }

  const emit = (next: Partial<LocalAgentState>) => {
    state = { ...state, detail: null, error: null, ...next }
    listeners.forEach(listener => listener(state))
  }

  const act = vi.fn(async (action: LocalAgentAction) => {
    const reply = replies[action]

    if (reply) {
      emit(reply)
    }

    return state
  })

  const bridge = {
    act,
    autostart: vi.fn(async () => ({ available: true, enabled: false })),
    onChanged: vi.fn((listener: (state: LocalAgentState) => void) => {
      listeners.add(listener)

      return () => void listeners.delete(listener)
    }),
    setAutostart: vi.fn(async (enabled: boolean) => ({ available: true, enabled }))
  } satisfies LocalAgentBridge

  return {
    bridge,
    emit,
    replies,
    calls: (action: LocalAgentAction) => act.mock.calls.filter(([a]) => a === action).length
  }
}
