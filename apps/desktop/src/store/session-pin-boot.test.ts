// @vitest-environment jsdom
import { beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import type { HermesConnection } from '@/global'
import type { SessionInfo } from '@/types/hermes'

// A cached pin is localStorage, not a click: replaying it at boot or after a
// connection rescope overwrote an unpin another client made meanwhile
// (#152798). Each case imports the stores fresh, so the pin set is seeded from
// storage exactly as a restarted app sees it.

const patch = vi.fn<(id: string, pinned: boolean, profile?: unknown) => Promise<{ ok: boolean }>>(() =>
  Promise.resolve({ ok: true })
)

const archive = vi.fn(() => Promise.resolve({ ok: true }))

vi.mock('@/hermes', () => ({
  setApiRequestProfile: () => {},
  setSessionArchived: () => archive(),
  setSessionPinnedRemote: (id: string, pinned: boolean, profile?: unknown) => patch(id, pinned, profile)
}))

const PIN_KEY = 'hermes.desktop.pinnedSessions'

const row = (id: string, extra: Partial<SessionInfo> = {}): SessionInfo =>
  ({ id, message_count: 1, source: 'cli', started_at: 0, title: id, ...extra }) as SessionInfo

const remote = (baseUrl: string): HermesConnection =>
  ({ baseUrl, mode: 'remote', profile: 'default', token: 't', wsUrl: 'ws://x' }) as unknown as HermesConnection

const flush = () => Promise.resolve()

const readIntents = (): Record<string, { pinned: boolean; profile: null | string }> =>
  JSON.parse(window.localStorage.getItem('hermes.desktop.pinIntents') ?? '{}')

async function bootWithCachedPins(pins: string[]) {
  window.localStorage.setItem(PIN_KEY, JSON.stringify(pins))
  vi.resetModules()

  const layout = await import('@/store/layout')
  const session = await import('@/store/session')
  const sync = await import('./session-pin-sync')

  sync.watchSessionPins()
  // The app publishes its (local, bare-key) connection after pin sync starts.
  session.setConnection({ mode: 'local' } as unknown as HermesConnection)
  await flush()

  return { ...layout, ...session }
}

async function archiveActions() {
  const { useArchiveActions } = await import('@/app/session/hooks/use-session-actions/archive-actions')
  const { createElement } = await import('react')
  const { renderToString } = await import('react-dom/server')
  let actions!: ReturnType<typeof useArchiveActions>

  const Harness = () => {
    actions = useArchiveActions({
      runtimeIdByStoredSessionIdRef: { current: new Map() },
      selectedStoredSessionIdRef: { current: null },
      sessionStateByRuntimeIdRef: { current: new Map() },
      startFreshSessionDraft: () => {}
    } as never)

    return null
  }

  renderToString(createElement(Harness))

  return actions
}

// The first import transforms the whole store graph; keep that cost out of
// the per-case timeout.
beforeAll(async () => {
  await import('./session-pin-sync')
}, 120_000)

beforeEach(() => {
  ;(globalThis as { window?: unknown }).window ??= {}
  ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = {}
  window.localStorage.clear()
  patch.mockReset()
  patch.mockResolvedValue({ ok: true })
  archive.mockReset()
  archive.mockResolvedValue({ ok: true })
})

describe('cached pins at boot (#152798)', () => {
  it('does not PATCH pinned=true for a cached pin another client unpinned', async () => {
    const { $pinnedSessionIds, $sessions } = await bootWithCachedPins(['stale'])

    expect($pinnedSessionIds.get()).toEqual(['stale'])

    $sessions.set([row('stale', { pinned: false, profile: 'work' })])
    await flush()

    expect(patch).not.toHaveBeenCalled()
    expect($pinnedSessionIds.get()).toEqual([])
  })

  it('waits for a live row before deciding whether to migrate a pin', async () => {
    const { $pinnedSessionIds, setSessions } = await bootWithCachedPins(['old', 'legacy'])
    const { hydrateSidebarSnapshot, saveSidebarSnapshot, sidebarSnapshotScopeKey } = await import('./sidebar-snapshot')
    const scope = sidebarSnapshotScopeKey('local', 'default')
    saveSidebarSnapshot(scope, [row('old'), row('legacy')])
    expect(hydrateSidebarSnapshot(scope)).toBe(2)
    // A local repaint doesn't turn a stored row into evidence about the gateway.
    setSessions(rows => rows.map(chat => ({ ...chat, title: 'Renamed' })))
    expect(patch).not.toHaveBeenCalled()

    setSessions([row('old', { pinned: false }), row('legacy')])
    await flush()
    expect(patch.mock.calls).toEqual([['legacy', true, undefined]])
    expect($pinnedSessionIds.get()).toEqual(['legacy'])
  })

  it('still pushes a pin the user makes before its row has loaded', async () => {
    const { $pinnedSessionIds, $sessions, pinSession } = await bootWithCachedPins([])

    pinSession('clicked')
    await flush()
    expect(patch).not.toHaveBeenCalled()

    // The first page predates the click.
    $sessions.set([row('clicked', { pinned: false })])
    await flush()

    expect(patch).toHaveBeenCalledWith('clicked', true, undefined)
    expect($pinnedSessionIds.get()).toEqual(['clicked'])
  })

  it('still pushes a pin made before a restart whose write never reached the gateway', async () => {
    const first = await bootWithCachedPins([])

    first.$sessions.set([row('offline', { pinned: false })])
    patch.mockImplementationOnce(() => Promise.reject(new Error('offline')))
    first.pinSession('offline')
    await flush()
    patch.mockClear()

    const { $pinnedSessionIds, $sessions } = await bootWithCachedPins(first.$pinnedSessionIds.get())

    $sessions.set([row('offline', { pinned: false })])
    await flush()

    expect(patch).toHaveBeenCalledWith('offline', true, { connectionId: null, pinnedRoute: true, profile: 'default' })
    expect($pinnedSessionIds.get()).toEqual(['offline'])
  })

  it('unpins a cached pin the user removes before its row loads', async () => {
    const { $pinnedSessionIds, $sessions, unpinSession } = await bootWithCachedPins(['gone'])

    unpinSession('gone')
    await flush()
    $sessions.set([row('gone', { pinned: true })])
    await flush()

    expect(patch).toHaveBeenCalledWith('gone', false, undefined)
    expect(patch).not.toHaveBeenCalledWith('gone', true, expect.anything())
    expect($pinnedSessionIds.get()).toEqual([])
  })

  it.each(['ambient page first', 'owner page first'])(
    "sends an unpin of another profile's cached pin to its owner once its row loads (%s)",
    async order => {
      // #155582: unpinned before any row named its owner, the write went to the ambient profile, locked
      // there, and that profile's not_found settled it, so the owner kept the pin and the pull re-adopted it.
      const { $pinnedSessionIds, $sessions, unpinSession } = await bootWithCachedPins(['work-chat'])
      patch.mockImplementation((_id, _pinned, scope) =>
        scope === 'work' ? Promise.resolve({ ok: true }) : Promise.reject(new Error('404: {"detail":"not_found"}'))
      )

      unpinSession('work-chat')
      await flush()
      expect(patch).not.toHaveBeenCalled()

      const ambient = row('default-chat', { pinned: false, profile: 'default' })
      const owner = row('work-chat', { pinned: true, profile: 'work' })
      const pages = order === 'ambient page first' ? [[ambient], [ambient, owner]] : [[owner], [owner, ambient]]

      $sessions.set(pages[0])
      await flush()

      if (order === 'ambient page first') {
        expect(patch).not.toHaveBeenCalled()
        expect(readIntents()['work-chat']).toMatchObject({ pinned: false, profile: null })
      }

      $sessions.set(pages[1])
      await flush()
      await flush()

      expect(patch.mock.calls).toEqual([['work-chat', false, 'work']])
      expect(readIntents()['work-chat']).toBeUndefined()
      $sessions.set([ambient, { ...owner, pinned: false }])
      await flush()
      expect($pinnedSessionIds.get()).toEqual([])
      expect(patch.mock.calls).toHaveLength(1)
    }
  )
})

describe('cached pin bookkeeping survives prune and out-of-band writes', () => {
  it('forgetPinSyncState drops a cached pin so the prune unpin does not PATCH the dead id', async () => {
    const { $pinnedSessionIds, unpinSession } = await bootWithCachedPins(['dead'])
    const { forgetPinSyncState } = await import('./session-pin-sync')

    forgetPinSyncState('dead')
    unpinSession('dead')
    await flush()

    expect(patch).not.toHaveBeenCalled()
    expect($pinnedSessionIds.get()).toEqual([])
  })

  it('writes one unpin, not two, for an id tracked as both mirrored and cached', async () => {
    const { $pinnedSessionIds, $sessions, unpinSession } = await bootWithCachedPins(['dup'])
    const { settleRemotePinWrite } = await import('./session-pin-sync')

    settleRemotePinWrite(row('dup', { pinned: true }), true)
    await flush()
    patch.mockClear()

    unpinSession('dup')
    await flush()
    // No row has named the chat's owner yet: the unpin waits for one (#155582), then is written once.
    $sessions.set([row('dup', { pinned: true })])
    await flush()

    expect(patch.mock.calls.filter(([id, pinned]) => id === 'dup' && pinned === false)).toHaveLength(1)
    expect($pinnedSessionIds.get()).toEqual([])
  })
})

describe('cached pins after a connection rescope (#152798, #157222)', () => {
  it('does not PATCH the new gateway with its stale cached pins', async () => {
    window.localStorage.setItem(`${PIN_KEY}.remote.${encodeURIComponent('https://gw-b.example')}`, '["stale-b"]')

    const { $pinnedSessionIds, $sessions, setConnection } = await bootWithCachedPins([])

    setConnection(remote('https://gw-a.example'))
    await flush()
    setConnection(remote('https://gw-b.example'))
    await flush()
    expect($pinnedSessionIds.get()).toEqual(['stale-b'])

    $sessions.set([row('stale-b', { pinned: false })])
    await flush()

    expect(patch).not.toHaveBeenCalledWith('stale-b', true, expect.anything())
    expect($pinnedSessionIds.get()).toEqual([])
  })

  it('does not PATCH pinned=false to the new gateway for the previous scope cache', async () => {
    window.localStorage.setItem(`${PIN_KEY}.remote.${encodeURIComponent('https://gw-b.example')}`, '["b-pin"]')

    const { $pinnedSessionIds, setConnection } = await bootWithCachedPins(['local-only'])

    setConnection(remote('https://gw-b.example'))
    await flush()

    expect($pinnedSessionIds.get()).toEqual(['b-pin'])
    expect(patch).not.toHaveBeenCalled()
  })

  it("keeps the new gateway's rows out of the previous scope's list while the switch is in flight", async () => {
    // The Webapp's connection is always remote, so every boot rescopes; the
    // sidebar snapshot hydrates the new gateway's rows from a $connection
    // listener, before the pin list is repainted from the new scope.
    const { $connection, $pinnedSessionIds, $sessions, setConnection } = await bootWithCachedPins([])
    $connection.listen(() => $sessions.set([row('b-pinned', { pinned: true })]))

    setConnection(remote('https://gw-b.example'))
    await flush()

    expect(JSON.parse(window.localStorage.getItem(PIN_KEY) ?? '[]')).toEqual([])
    expect($pinnedSessionIds.get()).toEqual(['b-pinned'])
  })

  it('does not re-pin a chat unpinned elsewhere when a switch back repaints inside a batch', async () => {
    // Returning to the primary republishes it inside batch(): the connection listener seeds the
    // repainted pins first, and the queued pin listener then sees the old scope's list as `previous`.
    const { $pinnedSessionIds, $sessions, setConnection } = await bootWithCachedPins(['stale'])
    setConnection(remote('https://gw-b.example'))
    await flush()

    const { batch } = await import('nanostores')
    batch(() => setConnection({ mode: 'local' } as unknown as HermesConnection))
    $sessions.set([row('stale', { pinned: false })])
    await flush()

    expect(patch).not.toHaveBeenCalled()
    expect($pinnedSessionIds.get()).toEqual([])
  })

  it("keeps the previous gateway's late pin result away from the new gateway's pins", async () => {
    const { $sessions, pinSession, setConnection } = await bootWithCachedPins([])
    $sessions.set([row('a', { pinned: false })])
    let fail: (reason: Error) => void = () => undefined
    patch.mockImplementationOnce(() => new Promise((_, reject) => (fail = reject)))
    pinSession('a')
    $sessions.set([])
    setConnection({ ...remote('https://gw-b.example'), connectionId: 'box' } as HermesConnection)
    patch.mockClear()

    fail(new Error('offline'))
    await flush()
    await flush()
    $sessions.set([row('b', { pinned: false })])

    expect(patch).not.toHaveBeenCalled()
  })
})

describe('pin and unpin intent survives a restart', () => {
  it.each([true, false])(
    'keeps retrying pinned=%s on the original primary route when a remote owner hint appears later',
    async pinned => {
      const first = await bootWithCachedPins([])
      const { setApiRequestConnection, setSessionOwnerResolver } = await import('@/api/client')
      setApiRequestConnection(null)
      setSessionOwnerResolver(null)
      first.setSessions([row('primary-only', { pinned: !pinned })])
      patch.mockRejectedValueOnce(new Error('offline'))
      const toggle = pinned ? first.pinSession : first.unpinSession
      toggle('primary-only')
      await flush()
      await flush()
      patch.mockClear()

      const second = await bootWithCachedPins([])
      const secondClient = await import('@/api/client')
      secondClient.setApiRequestConnection(null)
      secondClient.setSessionOwnerResolver(id =>
        id === 'primary-only' ? { connectionId: 'remote-box', profile: 'default', targetProfile: 'remote-work' } : null
      )
      second.setSessions([row('primary-only', { pinned: !pinned })])
      await flush()
      expect(patch.mock.calls).toEqual([
        ['primary-only', pinned, { connectionId: null, pinnedRoute: true, profile: 'default' }]
      ])
    }
  )

  it.each([true, false])(
    'retries pinned=%s on the resolved owner route after the owner hint disappears',
    async pinned => {
      const first = await bootWithCachedPins([])
      const { setApiRequestConnection, setSessionOwnerResolver } = await import('@/api/client')
      setApiRequestConnection(null)
      setSessionOwnerResolver(id =>
        id === 'routed' ? { connectionId: 'remote-box', profile: 'default', targetProfile: 'remote-work' } : null
      )
      first.setSessions([row('routed', { pinned: !pinned })])
      patch.mockRejectedValueOnce(new Error('offline'))
      const toggle = pinned ? first.pinSession : first.unpinSession
      toggle('routed')
      await flush()
      await flush()
      patch.mockClear()

      const second = await bootWithCachedPins([])
      const secondClient = await import('@/api/client')
      secondClient.setApiRequestConnection(null)
      secondClient.setSessionOwnerResolver(null)
      second.setSessions([row('routed', { pinned: !pinned })])
      await flush()
      expect(patch.mock.calls).toEqual([['routed', pinned, { connectionId: 'remote-box', profile: 'remote-work' }]])
      expect(second.$sessions.get()[0].pinned).toBe(!pinned)
    }
  )

  it.each([true, false])('retries pinned=%s on the original profile when the row had no profile tag', async pinned => {
    const connection = { ...remote('https://gateway.example'), connectionId: 'local' }
    const first = await bootWithCachedPins([])
    first.setConnection(connection)
    first.setSessions([row('shared', { pinned: !pinned })])
    patch.mockRejectedValueOnce(new Error('offline'))
    const toggle = pinned ? first.pinSession : first.unpinSession
    toggle('shared')
    await flush()
    await flush()
    const expected = [['shared', pinned, { connectionId: 'local', profile: 'default' }]]
    expect(patch.mock.calls).toEqual(expected)
    patch.mockClear()

    const second = await bootWithCachedPins([])
    const { $activeGatewayProfile } = await import('./profile')
    $activeGatewayProfile.set('work')
    second.setConnection({ ...connection, profile: 'work' })
    second.setSessions([row('shared', { pinned: !pinned, profile: 'work' })])
    await flush()
    expect(patch.mock.calls).toEqual(expected)
    expect(second.$sessions.get()[0].pinned).toBe(!pinned)
  })

  it('sends an unpin made offline once the app is back, instead of re-adopting the old pin', async () => {
    const first = await bootWithCachedPins(['a'])
    first.$sessions.set([row('a', { pinned: true })])
    patch.mockRejectedValueOnce(new Error('offline'))
    first.unpinSession('a')
    await flush()
    await flush()
    patch.mockClear()

    const second = await bootWithCachedPins(first.$pinnedSessionIds.get())
    second.$sessions.set([row('a', { pinned: true })])
    await flush()

    expect(patch).toHaveBeenCalledWith('a', false, { connectionId: null, pinnedRoute: true, profile: 'default' })
    expect(second.$pinnedSessionIds.get()).toEqual([])
  })

  it('never replays a pin or unpin the app only adopted from the server', async () => {
    for (const pinned of [true, false]) {
      window.localStorage.clear()
      const first = await bootWithCachedPins(pinned ? [] : ['a'])
      first.$sessions.set([row('a', { pinned })])
      await flush()
      patch.mockClear()

      // Another client flips it before this app restarts.
      const second = await bootWithCachedPins(first.$pinnedSessionIds.get())
      second.$sessions.set([row('a', { pinned: !pinned })])
      await flush()

      expect(patch).not.toHaveBeenCalled()
      expect(second.$pinnedSessionIds.get()).toEqual(pinned ? [] : ['a'])
    }
  })

  it("keeps another window's unsent re-pin when this window's server row says unpinned", async () => {
    // X pinned it itself, and the server confirmed it.
    const x = await bootWithCachedPins([])
    const y = await bootWithCachedPins([])
    x.$sessions.set([row('a', { pinned: false })])
    x.pinSession('a')
    await flush()
    await flush()
    x.$sessions.set([row('a', { pinned: true })])
    y.$sessions.set([row('a', { pinned: true })])
    y.unpinSession('a')
    await flush()
    await flush()
    patch.mockImplementationOnce(() => Promise.reject(new Error('offline')))
    y.pinSession('a')
    await flush()
    await flush()
    patch.mockClear()

    // X still mirrors the old pin and now reads the server's unpin.
    x.$sessions.set([row('a', { pinned: false })])
    const restarted = await bootWithCachedPins(x.$pinnedSessionIds.get())
    restarted.$sessions.set([row('a', { pinned: false })])
    await flush()

    expect(patch).toHaveBeenCalledWith('a', true, { connectionId: null, pinnedRoute: true, profile: 'default' })
  })

  it.each([['default'], [undefined]])(
    'an archive (owner %s) settles a pin whose own write never reached the gateway',
    async owner => {
      const { $sessions, pinSession } = await bootWithCachedPins([])
      const chat = row('a', { pinned: false, profile: owner })
      $sessions.set([chat])
      patch.mockImplementationOnce(() => Promise.reject(new Error('offline')))
      pinSession('a')
      await flush()
      await flush()
      patch.mockClear()

      const actions = await archiveActions()

      // The archive carries pinned=false; restoring the chat must not write the older pin.
      // A default-profile chat reads as stamped or bare depending on the route that listed it.
      await actions.archiveSession('a', { ...chat, profile: 'default' })
      await actions.unarchiveSession('a', { ...chat, archived: true } as never)
      await flush()
      await flush()

      expect(patch.mock.calls.map(call => call[1])).not.toContain(true)
    }
  )

  it("archiving another profile's same-id chat keeps this chat's unsent pin", async () => {
    const { $sessions, pinSession } = await bootWithCachedPins([])
    const chat = row('a', { pinned: false, profile: 'default' })
    $sessions.set([chat])
    patch.mockImplementation(() => Promise.reject(new Error('offline')))
    pinSession('a')
    await flush()
    await flush()

    await (await archiveActions()).archiveSession('a', { ...chat, profile: 'research' })

    expect(JSON.parse(window.localStorage.getItem('hermes.desktop.pinIntents') ?? '{}').a?.profile).toBe('default')
  })

  it.each([undefined, 10])(
    'keeps a newer offline re-pin when an aliased archive acknowledgement arrives late (prior rev %s)',
    async priorRev => {
      const { $pinnedSessionIds, $sessions, adoptPinnedSession } = await bootWithCachedPins([])
      const { readPinIntents, updatePinIntent } = await import('./pinned-sessions')
      const { setSessionOwnerResolver } = await import('@/api/client')
      const actions = await archiveActions()
      const chat = row('aliased', { pinned: true, profile: 'default' })
      $sessions.set([chat])
      patch.mockRejectedValue(new Error('offline'))
      const newer = {
        connectionId: 'remote-box',
        pinned: true,
        profile: 'remote-work',
        rev: 42,
        routeLocked: true as const
      }
      if (priorRev !== undefined) {
        updatePinIntent(chat.id, { ...newer, rev: priorRev })
      }
      setSessionOwnerResolver(id =>
        id === chat.id ? { connectionId: 'remote-box', profile: 'default', targetProfile: 'remote-work' } : null
      )
      try {
        archive.mockImplementationOnce(async () => {
          // Another window restored the chat and re-pinned offline before this response arrived.
          updatePinIntent(chat.id, newer)
          adoptPinnedSession(chat.id)
          return { ok: true }
        })
        await actions.archiveSession(chat.id, chat)
        await flush()
        expect(readPinIntents()[chat.id]?.rev).toBe(newer.rev)
        expect($pinnedSessionIds.get()).toContain(chat.id)
      } finally {
        setSessionOwnerResolver(null)
      }
    }
  )

  it('clears unconfirmed pin bookkeeping when archiving a chat with no journaled intent', async () => {
    const { $sessions } = await bootWithCachedPins([])
    const { $unconfirmedPinWrites, settleRemotePinWrite } = await import('./session-pin-sync')
    const chat = row('settled', { pinned: true, profile: 'default' })
    $sessions.set([chat])
    settleRemotePinWrite(chat, true)
    expect($unconfirmedPinWrites.get().has(chat.id)).toBe(true)

    await (await archiveActions()).archiveSession(chat.id, chat)
    // A contradicting row still inside the 10s write-guard window only clears if the fence was dropped.
    $sessions.set([row(chat.id, { pinned: false, profile: 'default' })])

    expect($unconfirmedPinWrites.get().has(chat.id)).toBe(false)
  })

  it('archiving an aliased-owner chat settles its unsent pin frozen under targetProfile', async () => {
    const { $sessions, pinSession } = await bootWithCachedPins([])
    const actions = await archiveActions()
    const { setApiRequestConnection, setSessionOwnerResolver } = await import('@/api/client')
    setApiRequestConnection(null)
    setSessionOwnerResolver(id =>
      id === 'aliased' ? { connectionId: 'remote-box', profile: 'default', targetProfile: 'remote-work' } : null
    )
    const chat = row('aliased', { pinned: false, profile: 'default' })
    $sessions.set([chat])
    patch.mockRejectedValueOnce(new Error('offline'))
    pinSession('aliased')
    await flush()
    await flush()

    archive.mockImplementationOnce(async () => {
      setSessionOwnerResolver(null)
      return { ok: true }
    })
    await actions.archiveSession('aliased', chat)

    expect(JSON.parse(window.localStorage.getItem('hermes.desktop.pinIntents') ?? '{}').aliased).toBeUndefined()
  })

  it('archiving an unstamped row resolved to work settles work pin intent without clearing default', async () => {
    const { $sessions } = await bootWithCachedPins([])
    const { updatePinIntent } = await import('@/store/pinned-sessions')
    const utils = await import('@/app/session/hooks/use-session-actions/utils')
    const actions = await archiveActions()
    patch.mockRejectedValue(new Error('offline'))
    const unstamped = row('u', { pinned: false, profile: undefined })
    $sessions.set([unstamped])

    vi.spyOn(utils, 'resolveStoredSession').mockResolvedValueOnce(row('u', { pinned: false, profile: 'work' }))
    updatePinIntent('u', { connectionId: null, pinned: true, profile: 'work', rev: 1, routeLocked: true })
    await actions.archiveSession('u', unstamped)
    expect(JSON.parse(window.localStorage.getItem('hermes.desktop.pinIntents') ?? '{}').u).toBeUndefined()

    $sessions.set([unstamped])
    vi.spyOn(utils, 'resolveStoredSession').mockResolvedValueOnce(row('u', { pinned: false, profile: 'work' }))
    updatePinIntent('u', { connectionId: null, pinned: true, profile: 'default', rev: 2, routeLocked: true })
    await actions.archiveSession('u', unstamped)
    expect(JSON.parse(window.localStorage.getItem('hermes.desktop.pinIntents') ?? '{}').u?.profile).toBe('default')
  })
})
