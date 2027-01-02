// @vitest-environment jsdom
import { beforeEach, describe, expect, it, vi } from 'vitest'

import type { HermesConnection } from '@/global'

import { $activeGatewayProfile } from './profile'
import { $selectedStoredSessionId, setConnection } from './session'
import { $sessionTiles, openSessionTile } from './session-states'
import { $shellChoice } from './shell-variant'

const profile = 'connection-scope-regression'

const local = {
  baseUrl: 'http://127.0.0.1:8000',
  connectionId: 'local',
  mode: 'local',
  profile
} as unknown as HermesConnection

const remote = {
  baseUrl: 'https://homelab.example:8443',
  connectionId: 'homelab',
  mode: 'remote',
  profile
} as unknown as HermesConnection

const otherRemote = {
  baseUrl: 'https://other.example:8443',
  connectionId: 'other-remote',
  mode: 'remote',
  profile
} as unknown as HermesConnection

// One test's old copy of the app must not answer another's tab changes.
vi.hoisted(() => vi.stubGlobal('BroadcastChannel', undefined))

const TILES_KEY = 'hermes.desktop.sessionTiles.v2'

beforeEach(() => {
  window.localStorage.clear()
  window.sessionStorage.clear()
  // Classic keeps one tab set per backend; the redesign's window set is below.
  window.localStorage.setItem('hermes.desktop.agentShell.v1', 'false')
  $shellChoice.set(false)
  setConnection(local)
  $activeGatewayProfile.set(profile)
  $selectedStoredSessionId.set(null)
  $sessionTiles.set([])
})

describe('session tiles across registered backend switches (#120106)', () => {
  it('keeps each same-named profile on its own connection and restores its tabs on return', async () => {
    openSessionTile('stored-local', 'right', undefined, undefined, {
      workspaceMode: 'sessions',
      ownerRoute: { connectionId: 'local', profile }
    })
    expect($sessionTiles.get().map(tile => tile.storedSessionId)).toEqual(['stored-local'])

    setConnection(remote)
    expect($sessionTiles.get().map(tile => tile.storedSessionId)).toEqual([])

    openSessionTile('stored-remote', 'right', undefined, undefined, {
      workspaceMode: 'sessions',
      ownerRoute: { connectionId: 'homelab', profile }
    })
    expect($sessionTiles.get().map(tile => tile.storedSessionId)).toEqual(['stored-remote'])

    // A disconnect is not a source change; another remote with the same
    // profile is a different workspace.
    setConnection(null)
    expect($sessionTiles.get().map(tile => tile.storedSessionId)).toEqual(['stored-remote'])
    setConnection(otherRemote)
    expect($sessionTiles.get().map(tile => tile.storedSessionId)).toEqual([])
    setConnection(remote)
    expect($sessionTiles.get().map(tile => tile.storedSessionId)).toEqual(['stored-remote'])

    setConnection(local)
    expect($sessionTiles.get().map(tile => tile.storedSessionId)).toEqual(['stored-local'])
    expect($sessionTiles.get()[0]?.ownerRoute?.connectionId).toBe('local')

    setConnection(remote)
    expect($sessionTiles.get().map(tile => tile.storedSessionId)).toEqual(['stored-remote'])
    expect($sessionTiles.get()[0]?.ownerRoute?.connectionId).toBe('homelab')

    // A restart must keep the composite key; profile-only migration would
    // silently fold remote tabs back into the local bucket.
    const persisted = JSON.parse(window.localStorage.getItem(TILES_KEY) || '{}')
    expect(persisted[profile]?.map((tile: { storedSessionId: string }) => tile.storedSessionId)).toEqual([
      'stored-local'
    ])
    expect(
      persisted[`conn:homelab::${profile}`]?.map((tile: { storedSessionId: string }) => tile.storedSessionId)
    ).toEqual(['stored-remote'])

    vi.resetModules()
    const reloadedSession = await import('./session')
    const reloadedProfile = await import('./profile')
    const reloadedTiles = await import('./session-states')
    reloadedProfile.$activeGatewayProfile.set(profile)
    reloadedSession.setConnection(remote)
    expect(reloadedTiles.$sessionTiles.get().map(tile => tile.storedSessionId)).toEqual(['stored-remote'])
    reloadedSession.setConnection(local)
    expect(reloadedTiles.$sessionTiles.get().map(tile => tile.storedSessionId)).toEqual(['stored-local'])

    // A source-scoped deletion must leave the same-named local profile alone.
    reloadedTiles.dropTilesForProfile(profile, { connectionId: 'homelab', profile })
    reloadedSession.setConnection(remote)
    expect(reloadedTiles.$sessionTiles.get()).toEqual([])
    reloadedSession.setConnection(local)
    expect(reloadedTiles.$sessionTiles.get().map(tile => tile.storedSessionId)).toEqual(['stored-local'])
  })

  it('migrates legacy remote-owned tabs out of a profile-only bucket', async () => {
    // The copy `beforeEach` reset is the previous launch's.
    window.sessionStorage.clear()
    window.localStorage.setItem(
      TILES_KEY,
      JSON.stringify({
        [profile]: [
          { dir: 'right', ownerRoute: { connectionId: 'local', profile }, storedSessionId: 'legacy-local' },
          { dir: 'right', ownerRoute: { connectionId: 'homelab', profile }, storedSessionId: 'legacy-remote' },
          { dir: 'right', storedSessionId: 'legacy-unknown-owner' }
        ]
      })
    )
    vi.resetModules()
    const session = await import('./session')
    const gatewayProfile = await import('./profile')
    const tiles = await import('./session-states')
    gatewayProfile.$activeGatewayProfile.set(profile)

    session.setConnection(remote)
    expect(tiles.$sessionTiles.get().map(tile => tile.storedSessionId)).toEqual(['legacy-remote'])
    session.setConnection(local)
    expect(tiles.$sessionTiles.get().map(tile => tile.storedSessionId)).toEqual([
      'legacy-local',
      'legacy-unknown-owner'
    ])
  })
})

describe('redesign: the tab strip belongs to the window', () => {
  const homelab = { connectionId: 'homelab', profile: 'studio' }

  async function launch(stored?: object) {
    window.localStorage.clear()
    window.sessionStorage.clear()

    if (stored) {
      window.localStorage.setItem(TILES_KEY, JSON.stringify(stored))
    }

    vi.resetModules()
    const session = await import('./session')
    const gatewayProfile = await import('./profile')
    const tiles = await import('./session-states')
    gatewayProfile.$activeGatewayProfile.set(profile)
    session.setConnection(local)

    return { gatewayProfile, session, tiles, ids: () => tiles.$sessionTiles.get().map(tile => tile.storedSessionId) }
  }

  it('keeps every tab when a chat on another machine moves the active gateway', async () => {
    const { gatewayProfile, ids, session, tiles } = await launch()
    tiles.openSessionTile('stored-local', 'right', undefined, undefined, {
      workspaceMode: 'sessions',
      ownerRoute: { connectionId: 'local', profile }
    })

    // Opening a Studio box chat puts the active gateway on that machine and profile.
    session.setConnection(remote)
    gatewayProfile.$activeGatewayProfile.set(homelab.profile)
    tiles.openSessionTile('stored-remote', 'right', undefined, undefined, {
      workspaceMode: 'sessions',
      ownerRoute: homelab
    })
    expect(ids()).toEqual(['stored-local', 'stored-remote'])

    session.setConnection(local)
    gatewayProfile.$activeGatewayProfile.set(profile)
    expect(ids()).toEqual(['stored-local', 'stored-remote'])
    expect(tiles.$sessionTiles.get().map(tile => tile.ownerRoute?.connectionId)).toEqual(['local', 'homelab'])
  })

  it('keeps the tabs an older version stored per machine and profile', async () => {
    const bot = { ownerRoute: homelab, storedSessionId: 'bot', workspaceMode: 'bots' }

    const { ids } = await launch({
      [profile]: [{ storedSessionId: 'local-chat' }, { storedSessionId: 'both' }],
      [`conn:homelab::${homelab.profile}`]: [
        { ownerRoute: homelab, storedSessionId: 'remote-chat' },
        { ownerRoute: homelab, storedSessionId: 'both' }
      ],
      __bots_workspace__: [bot]
    })

    expect(ids()).toEqual(['local-chat', 'both', 'remote-chat', 'bot'])
    const persisted = JSON.parse(window.localStorage.getItem(TILES_KEY) || '{}')
    expect(Object.keys(persisted).sort()).toEqual(['__bots_workspace__', '__window__'])
    expect(persisted.__bots_workspace__).toEqual([bot])
  })

  it('does not bring back a tab closed in classic after returning from it', async () => {
    const { ids, tiles } = await launch()
    const shell = await import('./shell-variant')
    tiles.openSessionTile('closed-in-classic')

    shell.$shellChoice.set(false)
    tiles.discardSessionTile('closed-in-classic')
    shell.$shellChoice.set(null)

    expect(ids()).toEqual([])
  })
})
