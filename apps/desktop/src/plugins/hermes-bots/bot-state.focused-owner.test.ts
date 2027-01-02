/**
 * The roster highlight and the Routines tile follow the chat the user is
 * LOOKING AT — the focused session's OWNER (profile + connection) — not the
 * gateway socket's home. Tab focus moves without swapping the socket, so
 * keying off `host.state.profile` highlighted the wrong bot whenever a focused
 * tab showed another profile's chat (community report: Newsanalyst chat open,
 * Hermes highlighted).
 */

import { beforeEach, describe, expect, it, vi } from 'vitest'

interface Store<T> {
  get: () => T
  listen: (listener: (value: T) => void) => () => void
}

const { state } = vi.hoisted(() => ({
  state: {
    connectionId: 'source-a',
    focusedOwner: null as null | { authoritative?: boolean; connectionId: string; profile: string },
    profile: 'default'
  }
}))

const store = <T>(read: () => T): Store<T> => ({ get: read, listen: () => () => undefined })

vi.mock('@hermes/plugin-sdk', async () => {
  const { atom } = await import('nanostores')

  return {
    atom,
    host: {
      state: {
        connectionId: store(() => state.connectionId),
        focusedSessionOwner: store(() => state.focusedOwner),
        profile: store(() => state.profile)
      }
    },
    queryClient: { invalidateQueries: vi.fn() },
    useQuery: vi.fn(),
    useValue: vi.fn()
  }
})

vi.mock('./shared', () => ({ getPluginCtx: () => null, ID: 'hermes-bots' }))

/** $focusedBotOwner binds to host.state at module load, so each topology needs
 *  a fresh graph. */
async function load() {
  vi.resetModules()

  const [botState, data] = await Promise.all([import('./bot-state'), import('./data')])

  return { ...botState, isActiveRosterBot: data.isActiveRosterBot }
}

beforeEach(() => {
  state.connectionId = 'source-a'
  state.focusedOwner = null
  state.profile = 'default'
})

describe('a desktop that publishes the complete focused owner', () => {
  it('distinguishes a cached remote default from local even without a remoteSource flag', async () => {
    const { isActiveRosterBot } = await load()
    const remote = { connectionId: 'harbor', name: 'default', sourceScoped: true }

    const local = { connectionId: 'local', name: 'default' }

    expect(isActiveRosterBot(remote, local)).toBe(false)
    expect(isActiveRosterBot({ name: 'default' }, local)).toBe(true)
    expect(isActiveRosterBot(remote, remote)).toBe(true)
    // A legacy remote that names no connection still finds its own row (chat header, routines).
    expect(isActiveRosterBot(remote, { connectionId: '', name: 'default' })).toBe(true)
  })

  it('uses it verbatim and treats it as authoritative', async () => {
    state.focusedOwner = { connectionId: 'source-b', profile: 'worker' }

    const { $focusedBotOwner, focusedRosterOwner, isActiveRosterBot } = await load()
    const owner = focusedRosterOwner($focusedBotOwner.get())

    expect(owner).toEqual({ authoritative: true, connectionId: 'source-b', name: 'worker' })
    expect(isActiveRosterBot({ connectionId: 'source-b', name: 'worker', remoteSource: true }, owner)).toBe(true)
    // Same name on ANOTHER machine is a different agent.
    expect(isActiveRosterBot({ connectionId: 'source-a', name: 'worker', remoteSource: true }, owner)).toBe(false)
  })
})

describe('focusedRosterOwner', () => {
  it('reports nothing for an owner with no profile', async () => {
    const { focusedRosterOwner } = await load()

    expect(focusedRosterOwner(null)).toBeNull()
    expect(focusedRosterOwner({ connectionId: 'source-a', profile: '  ' })).toBeNull()
  })
})
