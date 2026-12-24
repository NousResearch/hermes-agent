// @vitest-environment jsdom
import type * as HermesSdk from '@hermes/plugin-sdk'
import { atom } from 'nanostores'
import { afterEach, describe, expect, it, vi } from 'vitest'

const gatewayState = atom<'closed' | 'open'>('closed')
const activeSessionId = atom<null | string>(null)
const focusedSessionId = atom<null | string>(null)
const focusedStoredSessionId = atom<null | string>(null)

const listPersistedSessions = vi.fn(async (_route: unknown, options: { profile: string }) => ({
  sessions: [{ id: `${options.profile}-bot`, profile: options.profile, started_at: 1, title: 'Bot Chat' }]
}))

const setPersistedSessionHidden = vi.fn(
  async (_route: unknown, _options: { hidden: boolean; profile: string; sessionId: string }) => ({
    hidden: true,
    ok: true
  })
)

const request = vi.fn(async (method: string) =>
  method === 'profiles.list' ? { profiles: [{ name: 'alpha' }, { name: 'beta' }] } : {}
)

vi.mock('@hermes/plugin-sdk', async importOriginal => {
  const sdk = await importOriginal<typeof HermesSdk>()

  return {
    ...sdk,
    host: {
      ...sdk.host,
      listPersistedSessions,
      onEvent: vi.fn(() => () => undefined),
      profileRoutes: vi.fn(async () => []),
      request,
      setPersistedSessionHidden,
      state: {
        ...sdk.host.state,
        activeSessionId,
        focusedSessionId,
        focusedStoredSessionId,
        gateway: gatewayState,
        profile: atom('default')
      }
    }
  }
})

const { createPluginContext } = await import('@/contrib/plugin')
const { $lastRoster } = await import('./data')
const { default: plugin } = await import('./plugin')
const { TITLE_SWEEP_QUIET_MS } = await import('./session-sweep')

const flushSweep = async () => {
  await vi.advanceTimersByTimeAsync(0)
  await Promise.resolve()
}

afterEach(() => {
  gatewayState.set('closed')
  activeSessionId.set(null)
  focusedSessionId.set(null)
  focusedStoredSessionId.set(null)
  $lastRoster.set([])
  window.localStorage.clear()
  vi.clearAllMocks()
  vi.useRealTimers()
})

describe('Bot Mode hidden-session reconciliation lifecycle', () => {
  it('runs the title sweep after 60 s quiet, ignores last_active roster churn and loaded-tile drafts, re-runs after reconnect, and stops with disposal', async () => {
    vi.useFakeTimers()
    const disposers: Array<() => void> = []

    // Loaded session tile in focus beside a fresh primary draft must not block cleanup.
    focusedStoredSessionId.set('tile-stored-1')
    focusedSessionId.set('tile-rt-1')
    activeSessionId.set(null)

    plugin.register(createPluginContext(plugin.id, dispose => disposers.push(dispose)))

    gatewayState.set('open')
    await flushSweep()
    // Does not run on immediate load before the quiet window elapses.
    expect(listPersistedSessions).not.toHaveBeenCalled()

    // Background last_active churn on the same roster identities must not reset the 60 s quiet timer.
    $lastRoster.set([{ last_active: 1, name: 'alpha' } as never])
    await vi.advanceTimersByTimeAsync(TITLE_SWEEP_QUIET_MS / 2)
    $lastRoster.set([{ last_active: 2, name: 'alpha' } as never])
    await vi.advanceTimersByTimeAsync(TITLE_SWEEP_QUIET_MS / 2)
    expect(listPersistedSessions.mock.calls.map(([, options]) => options.profile)).toEqual(['alpha'])
    expect(setPersistedSessionHidden).toHaveBeenCalledTimes(1)
    expect(setPersistedSessionHidden.mock.calls.map(([, options]) => options)).toEqual([
      expect.objectContaining({ hidden: true, profile: 'alpha', sessionId: 'alpha-bot' })
    ])
    expect(request.mock.calls.some(([method]) => method === 'session.list' || method === 'session.set_hidden')).toBe(
      false
    )

    // Subsequent reconnect clears scheduler-local swept keys so newly created Bot Chats are hidden.
    gatewayState.set('closed')
    gatewayState.set('open')
    await vi.advanceTimersByTimeAsync(TITLE_SWEEP_QUIET_MS)
    expect(listPersistedSessions).toHaveBeenCalledTimes(2)

    disposers.forEach(dispose => dispose())
    const readsAtDispose = listPersistedSessions.mock.calls.length

    gatewayState.set('closed')
    gatewayState.set('open')
    await vi.advanceTimersByTimeAsync(TITLE_SWEEP_QUIET_MS)

    expect(listPersistedSessions).toHaveBeenCalledTimes(readsAtDispose)
  })
})
