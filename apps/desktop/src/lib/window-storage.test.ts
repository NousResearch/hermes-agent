// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type * as DeletionOwner from '@/app/session/hooks/use-session-actions/deletion-owner'
import type * as SessionStates from '@/store/session-states'

import { readWindowKey, writeWindowKey } from './window-storage'

const KEY = 'hermes.desktop.sessionTiles.v2'

beforeEach(() => {
  window.localStorage.clear()
  window.sessionStorage.clear()
})

afterEach(() => window.history.replaceState(null, '', '/'))

describe('a window keeps its own tabs (#178649)', () => {
  it('a refresh brings back this window’s set, not the one another window saved after it', () => {
    writeWindowKey(KEY, 'mine')
    window.localStorage.setItem(KEY, 'another window')
    expect(readWindowKey(KEY)).toBe('mine')

    // Closing every tab is a set too.
    writeWindowKey(KEY, null)
    window.localStorage.setItem(KEY, 'another window')
    expect(readWindowKey(KEY)).toBeNull()

    // The next launch has no copy of its own: it opens with the saved set.
    window.sessionStorage.clear()
    expect(readWindowKey(KEY)).toBe('another window')
  })

  it.each(['?peer=1', '?win=hud', '?win=secondary'])('an extra window (%s) never replaces the saved set', search => {
    window.localStorage.setItem(KEY, 'main window')
    window.history.replaceState(null, '', `/${search}`)
    writeWindowKey(KEY, 'extra')

    expect(window.localStorage.getItem(KEY)).toBe('main window')
    expect(readWindowKey(KEY)).toBe('extra')
  })
  // Each surface as a window loads it, from a fresh module graph (a launch or a refresh).
  const surfaces = {
    'chat tabs': {
      key: KEY,
      open: async () => (await import('@/store/session-states')).$sessionTiles.get().map(tile => tile.storedSessionId),
      saved: (id: string): unknown => ({ __window__: [{ storedSessionId: id }] })
    },
    'page tabs': {
      key: 'hermes.desktop.routeTiles.v1',
      open: async () => (await import('@/store/route-tiles')).$routeTiles.get().map(tile => tile.path),
      saved: (id: string): unknown => [{ path: id }]
    },
    layout: {
      key: 'hermes.desktop.layoutTree.v2.portal',
      open: async () => {
        const { createLayoutPersistence, LAYOUT_KEYS } = await import('./layout-persistence')

        return createLayoutPersistence({ mode: 'advanced', shell: 'portal' }, true)
          .atom<string[]>(LAYOUT_KEYS.tree, () => [])
          .get()
      },
      saved: (id: string): unknown => [id]
    }
  }

  it.each(
    Object.entries(surfaces).flatMap(([name, surface]) => [
      { ...surface, before: ['mine'], name: `${name}, some open` },
      { ...surface, before: [], name: `${name}, none open` }
    ])
  )(
    'a window that changed nothing keeps what it opened with ($name)',
    async ({ before, key, open, saved }) => {
      const load = () => {
        vi.resetModules()

        return open()
      }

      const launchSet = before.length ? JSON.stringify(saved('mine')) : null

      if (launchSet) {
        window.localStorage.setItem(key, launchSet)
      }

      expect(await load()).toEqual(before)

      window.localStorage.setItem(key, JSON.stringify(saved('theirs')))
      const shared = window.localStorage.getItem(key)
      expect(await load()).toEqual(before)
      // Looking is not saving: the next launch still opens with the set saved last.
      expect(window.localStorage.getItem(key)).toBe(shared)

      // A new window has no copy of its own: it opens with that set.
      window.sessionStorage.clear()
      expect(await load()).toEqual(['theirs'])
    },
    60_000
  )
})

describe('a chat or agent that is gone, or renamed, changes in every window', () => {
  const route = (connectionId: string, profile: string) => ({ connectionId, profile, targetProfile: profile })
  const tab = (storedSessionId: string, connectionId: string, profile: string) => ({
    ownerRoute: route(connectionId, profile),
    storedSessionId
  })

  // Every window shares localStorage; each has its own address, sessionStorage and copy of the app.
  class AppWindow {
    static current: AppWindow
    static messages: (() => void)[] = []
    static channels: { name: string; onmessage: ((event: { data: unknown }) => void) | null; owner: AppWindow }[] = []

    copy: Record<string, string> = {}
    app!: typeof SessionStates
    deletion!: typeof DeletionOwner

    constructor(readonly search: string) {}

    enter() {
      if (AppWindow.current) {
        AppWindow.current.copy = { ...window.sessionStorage }
      }

      AppWindow.current = this
      window.sessionStorage.clear()
      Object.entries(this.copy).forEach(([key, value]) => window.sessionStorage.setItem(key, value))
      window.history.replaceState(null, '', `/${this.search}`)
    }

    async load() {
      this.enter()
      AppWindow.channels = AppWindow.channels.filter(channel => channel.owner !== this)
      vi.resetModules()
      this.app = await import('@/store/session-states')
      this.deletion = await import('@/app/session/hooks/use-session-actions/deletion-owner')

      return this
    }

    tabs() {
      return this.app.$sessionTiles.get().map(tile => `${tile.storedSessionId} ${tile.ownerRoute?.profile}`)
    }

    /** Do something here, then let the other windows hear about it. */
    async act(run: (window: AppWindow) => unknown) {
      this.enter()
      await run(this)
      AppWindow.messages.splice(0).forEach(deliver => deliver())
    }
  }

  const deleteChat = (id: string, connectionId: string, profile: string) => (at: AppWindow) =>
    at.deletion
      .sessionDeletionPolicy()
      .owner(route(connectionId, profile), profile, undefined, () => [])
      .cleanup({
        closingRuntimeId: null,
        mappedRuntimeId: undefined,
        mutationIds: [id],
        removedIds: [id],
        runtimeByStoredId: new Map(),
        statesByRuntimeId: new Map(),
        storedSessionId: id
      })

  const open = async () => {
    window.localStorage.setItem(
      KEY,
      JSON.stringify({
        __window__: [tab('x', 'local', 'alpha'), tab('keep', 'local', 'beta'), tab('far', 'homelab', 'alpha')]
      })
    )

    return { extra: await new AppWindow('?peer=1').load(), first: await new AppWindow('').load() }
  }

  const relaunch = async () => (await new AppWindow('').load()).tabs()

  beforeEach(() => {
    AppWindow.channels = []
    AppWindow.messages = []
    vi.stubGlobal(
      'BroadcastChannel',
      class {
        onmessage = null
        owner = AppWindow.current

        constructor(readonly name: string) {
          AppWindow.channels.push(this)
        }

        addEventListener() {}
        removeEventListener() {}
        close() {}

        postMessage(data: unknown) {
          for (const peer of AppWindow.channels) {
            if (peer.owner !== this.owner && peer.name === this.name) {
              AppWindow.messages.push(() => {
                peer.owner.enter()
                peer.onmessage?.({ data: structuredClone(data) })
              })
            }
          }
        }
      }
    )
  })

  afterEach(() => vi.unstubAllGlobals())

  const all = ['x alpha', 'keep beta', 'far alpha']

  // A same-named agent on another machine ('far') is another agent.
  const changes = {
    'an agent is deleted': {
      left: ['keep beta', 'far alpha'],
      run: ({ app }: AppWindow) => app.dropTilesForProfile('alpha', route('local', 'alpha'))
    },
    'an agent is renamed': {
      left: ['x renamed', 'keep beta', 'far alpha'],
      run: ({ app }: AppWindow) => app.migrateTilesForProfile('alpha', 'renamed')
    },
    'a chat is deleted': { left: ['keep beta', 'far alpha'], run: deleteChat('x', 'local', 'alpha') },
    'a chat’s saved id changes': {
      left: ['x2 alpha', 'keep beta', 'far alpha'],
      run: ({ app }: AppWindow) => app.rekeySessionTile('x', 'x2')
    },
    'another machine’s chat with the same id is deleted': { left: all, run: deleteChat('x', 'homelab', 'alpha') }
  }

  it.each(
    Object.entries(changes).flatMap(([name, change]) =>
      (['first', 'extra'] as const).map(actor => ({ ...change, actor, name }))
    )
  )(
    '$name in the $actor window',
    async ({ actor, left, run }) => {
      const windows = await open()
      const other = windows[actor === 'first' ? 'extra' : 'first']
      expect(other.tabs()).toEqual(all)

      await windows[actor].act(run)
      expect(windows[actor].tabs()).toEqual(left)
      expect(other.tabs()).toEqual(left)
      expect((await other.load()).tabs()).toEqual(left)
      expect(await relaunch()).toEqual(left)
    },
    60_000
  )

  it('an extra window left alone changes only that in the saved set, never its own list over it', async () => {
    const { extra, first } = await open()
    await first.act(({ app }) =>
      app.openSessionTile('new', 'right', undefined, null, {
        ownerRoute: route('local', 'beta'),
        workspaceMode: 'sessions'
      })
    )
    AppWindow.channels = AppWindow.channels.filter(channel => channel.owner !== first)
    await extra.act(changes['an agent is renamed'].run)

    expect(await relaunch()).toEqual(['x renamed', 'keep beta', 'far alpha', 'new beta'])
  }, 60_000)

  it('closing a tab stays private to its window', async () => {
    const { extra, first } = await open()
    await extra.act(({ app }) => app.closeSessionTile('x'))

    expect(extra.tabs()).toEqual(['keep beta', 'far alpha'])
    expect(first.tabs()).toEqual(all)
    expect((await first.load()).tabs()).toEqual(all)
    expect(await relaunch()).toEqual(all)
  }, 60_000)
})
