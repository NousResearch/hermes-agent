// @vitest-environment jsdom
import { beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import type { HermesConnection } from '@/global'
import type { ProfileInfo } from '@/types/hermes'

// One test's old copy of the app must not answer another's tab changes.
vi.hoisted(() => vi.stubGlobal('BroadcastChannel', undefined))

const getSession = vi.fn()

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  getSession: (...args: unknown[]) => getSession(...args)
}))

const TILES_KEY = 'hermes.desktop.sessionTiles.v2'
const local = { connectionId: 'local', mode: 'local' } as HermesConnection
const homelab = { baseUrl: 'https://homelab:9119', connectionId: 'homelab', mode: 'remote' } as HermesConnection

async function launch() {
  vi.resetModules()
  const { $activeGatewayProfile, $profiles } = await import('./profile')
  const session = await import('./session')
  const tiles = await import('./session-states')

  const goTo = (connection: HermesConnection, profile: string) => {
    session.setConnection(connection)
    $activeGatewayProfile.set(profile)
  }

  return { $profiles, goTo, ids: () => tiles.$sessionTiles.get().map(tile => tile.storedSessionId), session, tiles }
}

/** The launch pass that retires a restored tab once every place it asked says the chat is gone. */
async function retireDeadTabs({ $profiles, session }: Awaited<ReturnType<typeof launch>>, profiles = ['default']) {
  const { startUnrestoredTileTitleBackfill } = await import('@/app/chat/session-tile')
  $profiles.set(profiles.map(name => ({ name })) as ProfileInfo[])
  const stop = startUnrestoredTileTitleBackfill()
  session.$gatewayState.set('open')
  await vi.waitFor(() => expect(getSession).toHaveBeenCalled())
  await new Promise(resolve => setTimeout(resolve, 0))
  stop()
}

// The chat screen's first load alone can outlast a test's time limit.
beforeAll(() => import('@/app/chat/session-tile'), 120_000)

beforeEach(() => {
  window.localStorage.clear()
  window.sessionStorage.clear()
  getSession.mockReset().mockRejectedValue(new Error('404: {"detail":"Session not found"}'))
})

describe('redesign tabs saved without an owner', () => {
  it('keeps a tab an older version saved on another machine when this machine does not know it', async () => {
    window.localStorage.setItem(
      TILES_KEY,
      JSON.stringify({ 'conn:homelab::studio': [{ storedSessionId: 'studio-chat' }] })
    )
    const app = await launch()
    app.goTo(local, 'default')
    await retireDeadTabs(app)
    expect(app.ids()).toEqual(['studio-chat'])
  })

  it('keeps a tab opened on another machine across a relaunch, and still retires a dead one from here', async () => {
    const before = await launch()
    before.goTo(homelab, 'studio')
    before.tiles.openSessionTile('studio-chat')
    before.goTo(local, 'default')
    before.tiles.openSessionTile('dead-chat')

    const after = await launch()
    after.goTo(local, 'default')
    await retireDeadTabs(after)
    expect(after.ids()).toEqual(['studio-chat'])
  })

  it('retires a dead tab from another agent only when the launch probe covered its machine and profile', async () => {
    const saved = {
      worker: [{ storedSessionId: 'gone' }],
      unlisted: [{ storedSessionId: 'unchecked' }],
      'conn:homelab::worker': [{ storedSessionId: 'remote' }]
    }
    window.localStorage.setItem(TILES_KEY, JSON.stringify(saved))
    const app = await launch()
    app.goTo(local, 'default')
    await retireDeadTabs(app, ['default', 'worker'])
    expect(getSession).toHaveBeenCalledWith('gone', 'worker')
    expect(app.ids()).toEqual(['unchecked', 'remote'])
    expect(window.localStorage.getItem(TILES_KEY)).not.toContain('"gone"')
  })

  it('still belongs to the machine it was opened on after being closed and reopened from another', async () => {
    const before = await launch()
    before.goTo(homelab, 'studio')
    before.tiles.openSessionTile('studio-chat')
    before.goTo(local, 'default')
    before.tiles.closeSessionTile('studio-chat')
    before.tiles.reopenLastClosedTile()

    const after = await launch()
    after.goTo(local, 'default')
    await retireDeadTabs(after)
    expect(after.ids()).toEqual(['studio-chat'])
  })

  it('goes with the agent it was opened on', async () => {
    const app = await launch()
    app.goTo(local, 'worker')
    app.tiles.openSessionTile('worker-chat')
    app.goTo(homelab, 'worker')
    app.tiles.openSessionTile('remote-worker-chat')
    app.goTo(local, 'default')
    app.tiles.dropTilesForProfile('worker')
    expect(app.ids()).toEqual(['remote-worker-chat'])
    expect(window.localStorage.getItem(TILES_KEY)).not.toContain('"worker-chat"')
  })
})

it("does not reopen a deleted agent's closed tab", async () => {
  const app = await launch()
  app.goTo(local, 'default')
  const scope = (profile: string) => ({
    ownerRoute: { connectionId: 'local', profile },
    workspaceMode: 'sessions' as const
  })
  app.tiles.openSessionTile('kept-chat', 'right', undefined, undefined, scope('default'))
  app.tiles.openSessionTile('worker-chat', 'right', undefined, undefined, scope('worker'))
  app.tiles.closeSessionTile('kept-chat')
  app.tiles.closeSessionTile('worker-chat')
  app.tiles.dropTilesForProfile('worker')
  app.tiles.reopenLastClosedTile()
  expect(app.ids()).toEqual(['kept-chat'])
})

it("reopens a renamed agent's closed tab under its new name", async () => {
  const app = await launch()
  app.goTo(local, 'default')
  app.tiles.openSessionTile('worker-chat', 'right', undefined, undefined, {
    ownerRoute: { connectionId: 'local', profile: 'worker' },
    workspaceMode: 'sessions'
  })
  app.tiles.closeSessionTile('worker-chat')
  await app.tiles.migrateTilesForProfile('worker', 'builder')
  app.tiles.reopenLastClosedTile()
  expect(app.tiles.$sessionTiles.get().map(tile => tile.ownerRoute?.profile)).toEqual(['builder'])
})

it('returns each tab to its own machine when the user goes back to classic', async () => {
  const app = await launch()
  const { $shellChoice } = await import('./shell-variant')
  app.goTo(local, 'default')
  app.tiles.openSessionTile('local-chat')
  app.goTo(homelab, 'studio')
  app.tiles.openSessionTile('studio-chat', 'right', undefined, undefined, {
    ownerRoute: { connectionId: 'homelab', profile: 'studio' },
    workspaceMode: 'sessions'
  })
  app.goTo(local, 'default')

  $shellChoice.set(false)
  expect(app.ids()).toEqual(['local-chat'])
  app.goTo(homelab, 'studio')
  expect(app.ids()).toEqual(['studio-chat'])
  $shellChoice.set(null)
  expect(app.ids().sort()).toEqual(['local-chat', 'studio-chat'])
})
