// @vitest-environment jsdom
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, describe, expect, it, vi } from 'vitest'

import { clearWebappSession, seedWebappSession } from '@/test/webapp-session'

import { parseUiPreferencesWrite, readUiPreferences, writeUiPreferences } from '../../../electron/ui-preferences'

import { bootRenderer } from './boot'
import { startUiPreferencesSync, type UiPreferencesBridge, type UiPreferencesSnapshot } from './sync'

const FAVORITES = 'hermes.desktop.favorite-models'
const DENSITY = 'hermes.desktop.sessionListDensity'
const dirs: string[] = []
const tick = (ms = 400) => new Promise(resolve => setTimeout(resolve, ms))

afterEach(() => {
  window.localStorage.clear()
  clearWebappSession()
  Reflect.deleteProperty(window, 'hermesDesktop')
  document.documentElement.removeAttribute('data-hermes-desktop-host')
  vi.useRealTimers()
  vi.unstubAllGlobals()
  vi.restoreAllMocks()

  for (const dir of dirs.splice(0)) {
    fs.rmSync(dir, { force: true, recursive: true })
  }
})

// The production chunk graph evaluates every shared chunk (where most stores
// live) before the entry body, so hydration must gate the app's module graph
// itself: a store that read localStorage first kept a stale value, and its
// next write replaced the host's favourites (#145536 review, finding 1).
it('no store module evaluates before the machine store hydrated, so its next write keeps the host’s values', async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-ui-boot-'))
  dirs.push(dir)
  const file = path.join(dir, 'ui-preferences.json')
  await writeUiPreferences(file, { values: { [FAVORITES]: '["host::A","host::B"]' } })

  const bridge: UiPreferencesBridge = {
    snapshot: readUiPreferences(file),
    read: async () => readUiPreferences(file),
    write: payload => writeUiPreferences(file, parseUiPreferencesWrite(payload))
  }

  window.hermesDesktop = { uiPreferences: bridge } as unknown as typeof window.hermesDesktop

  const favorites = await bootRenderer(() => import('@/store/favorite-models'))
  const stop = startUiPreferencesSync(bridge)
  await tick()
  favorites.toggleFavoriteModel('mine', 'C')
  await tick()
  stop()

  expect(JSON.parse(readUiPreferences(file).values[FAVORITES])).toEqual(['host::A', 'host::B', 'mine::C'])
})

describe('Webapp boot snapshot handoff', () => {
  function stubPreferencesApi(
    onGet: (call: number) => Promise<Response> | Response,
    onPatch?: (body: unknown) => Promise<Response> | Response
  ) {
    let getCalls = 0
    const patchBodies: unknown[] = []

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = input instanceof URL ? input : new URL(String(input), window.location.origin)

      if (url.pathname !== '/api/ui-preferences') {
        return new Response(JSON.stringify({}), { status: 200 })
      }

      const method = (init?.method || 'GET').toUpperCase()

      if (method === 'PATCH') {
        const body = init?.body ? JSON.parse(String(init.body)) : null
        patchBodies.push(body)

        return onPatch
          ? onPatch(body)
          : new Response(JSON.stringify({ exists: true, generation: 'g1', revision: 1, values: {} }), { status: 200 })
      }

      getCalls += 1

      return onGet(getCalls)
    })

    vi.stubGlobal('fetch', fetchMock)

    return {
      fetchMock,
      getCalls: () => getCalls,
      patchBodies
    }
  }

  it('reuses the fetched boot snapshot (with generation and revision) so startup fires one GET /api/ui-preferences', async () => {
    vi.resetModules()
    seedWebappSession('webapp-token')

    const bootSnap: UiPreferencesSnapshot = {
      exists: true,
      generation: 'gen-42',
      revision: 7,
      values: { [DENSITY]: 'compact', [FAVORITES]: '["host::A"]' }
    }

    const staleSnap: UiPreferencesSnapshot = {
      exists: true,
      generation: 'gen-42',
      revision: 6,
      values: { [DENSITY]: 'stale-value', [FAVORITES]: '["stale::Z"]' }
    }

    const api = stubPreferencesApi(
      call =>
        new Response(JSON.stringify(call === 1 ? bootSnap : staleSnap), {
          headers: { 'content-type': 'application/json' },
          status: 200
        })
    )

    const { bootRenderer: freshBoot } = await import('./boot')
    let stop: () => void = () => undefined

    try {
      const favorites = await freshBoot(async () => {
        const { installBrowserDesktopBridge } = await import('@/lib/browser-desktop-bridge')
        const { startUiPreferencesSync: freshStart } = await import('./sync')
        const fav = await import('@/store/favorite-models')

        expect(installBrowserDesktopBridge()).toBe(true)
        stop = freshStart(window.hermesDesktop?.uiPreferences)

        return fav
      })

      await tick()

      expect(api.getCalls()).toBe(1)
      expect(window.hermesDesktop?.uiPreferences?.snapshot).toEqual(bootSnap)
      expect(window.localStorage.getItem(DENSITY)).toBe('compact')
      expect(favorites.$favoriteModels.get()).toEqual(['host::A'])

      window.dispatchEvent(new Event('focus'))
      await tick()

      expect(api.getCalls()).toBe(2)
      expect(window.localStorage.getItem(DENSITY)).toBe('compact')
    } finally {
      stop()
    }
  })

  it('reuses an empty-store boot snapshot without a second GET and still seeds pre-existing local keys', async () => {
    vi.resetModules()
    seedWebappSession('webapp-token')
    window.localStorage.setItem(DENSITY, 'detailed')

    const emptySnap: UiPreferencesSnapshot = { exists: false, revision: 0, values: {} }

    const seededSnap: UiPreferencesSnapshot = {
      exists: true,
      generation: 'gen-new',
      revision: 1,
      values: { [DENSITY]: 'detailed' }
    }

    const api = stubPreferencesApi(
      () => new Response(JSON.stringify(emptySnap), { status: 200 }),
      () => new Response(JSON.stringify(seededSnap), { status: 200 })
    )

    const { bootRenderer: freshBoot } = await import('./boot')
    let stop: () => void = () => undefined

    try {
      await freshBoot(async () => {
        const { installBrowserDesktopBridge } = await import('@/lib/browser-desktop-bridge')
        const { startUiPreferencesSync: freshStart } = await import('./sync')

        expect(installBrowserDesktopBridge()).toBe(true)
        stop = freshStart(window.hermesDesktop?.uiPreferences)
      })

      await tick()

      expect(api.getCalls()).toBe(1)
      expect(window.hermesDesktop?.uiPreferences?.snapshot).toEqual(emptySnap)
      expect(api.patchBodies).toEqual([{ seed: true, values: { [DENSITY]: 'detailed' } }])
    } finally {
      stop()
    }
  })

  it('leaves bridge.snapshot unset on boot timeout so startUiPreferencesSync retries normally', async () => {
    vi.resetModules()
    vi.useFakeTimers()
    seedWebappSession('webapp-token')

    const recovered: UiPreferencesSnapshot = {
      exists: true,
      generation: 'gen-recovered',
      revision: 3,
      values: { [DENSITY]: 'comfortable' }
    }

    const api = stubPreferencesApi(call => {
      if (call === 1) {
        return new Promise<Response>(() => undefined)
      }

      return new Response(JSON.stringify(recovered), { status: 200 })
    })

    const { bootRenderer: freshBoot } = await import('./boot')
    let stop: () => void = () => undefined

    try {
      const bootPromise = freshBoot(async () => {
        const { installBrowserDesktopBridge } = await import('@/lib/browser-desktop-bridge')
        const { startUiPreferencesSync: freshStart } = await import('./sync')

        expect(installBrowserDesktopBridge()).toBe(true)
        expect(window.hermesDesktop?.uiPreferences?.snapshot).toBeUndefined()
        stop = freshStart(window.hermesDesktop?.uiPreferences)
      })

      await vi.advanceTimersByTimeAsync(1500)
      await bootPromise
      await vi.advanceTimersByTimeAsync(200)

      expect(api.getCalls()).toBe(2)
      expect(window.localStorage.getItem(DENSITY)).toBe('comfortable')
    } finally {
      stop()
    }
  })

  it.each([
    { label: 'HTTP 503 error', response: () => new Response('unavailable', { status: 503 }) },
    { label: 'empty 200 body', response: () => new Response('', { status: 200 }) },
    { label: 'malformed JSON object', response: () => new Response('{}', { status: 200 }) }
  ])('leaves bridge.snapshot unset on $label so startUiPreferencesSync still reads', async ({ response }) => {
    vi.resetModules()
    seedWebappSession('webapp-token')

    const recovered: UiPreferencesSnapshot = {
      exists: true,
      generation: 'gen-after-err',
      revision: 2,
      values: { [DENSITY]: 'compact' }
    }

    const api = stubPreferencesApi(call =>
      call === 1 ? response() : new Response(JSON.stringify(recovered), { status: 200 })
    )

    const { bootRenderer: freshBoot } = await import('./boot')
    let stop: () => void = () => undefined

    try {
      await freshBoot(async () => {
        const { installBrowserDesktopBridge } = await import('@/lib/browser-desktop-bridge')
        const { startUiPreferencesSync: freshStart } = await import('./sync')

        expect(installBrowserDesktopBridge()).toBe(true)
        expect(window.hermesDesktop?.uiPreferences?.snapshot).toBeUndefined()
        stop = freshStart(window.hermesDesktop?.uiPreferences)
      })

      await tick()

      expect(api.getCalls()).toBe(2)
      expect(window.localStorage.getItem(DENSITY)).toBe('compact')
    } finally {
      stop()
    }
  })

  it('rebases a change carried over a reload onto the store as it is at sync start, not the boot snapshot', async () => {
    vi.resetModules()
    seedWebappSession('webapp-token')
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-ui-boot-'))
    dirs.push(dir)
    const file = path.join(dir, 'ui-preferences.json')
    await writeUiPreferences(file, { values: { [FAVORITES]: '["host::A"]' } })
    // The previous load of this tab joined the store and added C, unsent.
    window.localStorage.setItem('hermes:ui-preferences:generation', readUiPreferences(file).generation ?? '')
    window.localStorage.setItem(FAVORITES, '["host::A","mine::C"]')
    window.sessionStorage.setItem('hermes:ui-preferences:tab', 'previous-load')
    window.localStorage.setItem(
      'hermes:ui-preferences:outbox:previous-load',
      JSON.stringify({
        bases: { [FAVORITES]: '["host::A"]' },
        beat: Date.now(),
        values: { [FAVORITES]: '["host::A","mine::C"]' }
      })
    )

    const json = (snapshot: UiPreferencesSnapshot) => new Response(JSON.stringify(snapshot), { status: 200 })

    stubPreferencesApi(
      () => json(readUiPreferences(file)),
      async body => json(await writeUiPreferences(file, parseUiPreferencesWrite(body)))
    )

    const { bootRenderer: freshBoot } = await import('./boot')
    let stop: () => void = () => undefined

    try {
      await freshBoot(async () => {
        // Another device adds B while the main bundle downloads.
        await writeUiPreferences(file, { values: { [FAVORITES]: '["host::A","peer::B"]' } })
        const { installBrowserDesktopBridge } = await import('@/lib/browser-desktop-bridge')
        const { startUiPreferencesSync: freshStart } = await import('./sync')

        expect(installBrowserDesktopBridge()).toBe(true)
        stop = freshStart(window.hermesDesktop?.uiPreferences)
      })

      await tick()

      expect(JSON.parse(readUiPreferences(file).values[FAVORITES]).sort()).toEqual(['host::A', 'mine::C', 'peer::B'])
    } finally {
      stop()
      window.sessionStorage.removeItem('hermes:ui-preferences:tab')
    }
  })

  it('rebases the first change made after mount onto the store as it is then, not the boot snapshot', async () => {
    vi.resetModules()
    seedWebappSession('webapp-token')
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-ui-boot-'))
    dirs.push(dir)
    const file = path.join(dir, 'ui-preferences.json')
    await writeUiPreferences(file, { values: { [FAVORITES]: '["host::A"]' } })
    window.localStorage.setItem('hermes:ui-preferences:generation', readUiPreferences(file).generation ?? '')

    const json = (snapshot: UiPreferencesSnapshot) => new Response(JSON.stringify(snapshot), { status: 200 })

    const api = stubPreferencesApi(
      () => json(readUiPreferences(file)),
      async body => json(await writeUiPreferences(file, parseUiPreferencesWrite(body)))
    )

    const { bootRenderer: freshBoot } = await import('./boot')
    let stop: () => void = () => undefined

    try {
      const favorites = await freshBoot(async () => {
        // Another device adds B while the main bundle downloads.
        await writeUiPreferences(file, { values: { [FAVORITES]: '["host::A","peer::B"]' } })
        const { installBrowserDesktopBridge } = await import('@/lib/browser-desktop-bridge')
        const { startUiPreferencesSync: freshStart } = await import('./sync')
        const fav = await import('@/store/favorite-models')

        expect(installBrowserDesktopBridge()).toBe(true)
        stop = freshStart(window.hermesDesktop?.uiPreferences)

        return fav
      })

      await tick()
      // A read-only start keeps the single read.
      expect(api.getCalls()).toBe(1)
      favorites.toggleFavoriteModel('mine', 'C')
      await tick()

      expect(JSON.parse(readUiPreferences(file).values[FAVORITES]).sort()).toEqual(['host::A', 'mine::C', 'peer::B'])
    } finally {
      stop()
    }
  })

  it('clears an unconsumed boot snapshot after loadApp fails so a later bridge install does not inherit it', async () => {
    vi.resetModules()
    seedWebappSession('webapp-token')

    const bootSnap: UiPreferencesSnapshot = {
      exists: true,
      generation: 'gen-aborted',
      revision: 9,
      values: { [DENSITY]: 'compact' }
    }

    stubPreferencesApi(() => new Response(JSON.stringify(bootSnap), { status: 200 }))

    const { bootRenderer: freshBoot } = await import('./boot')
    await expect(freshBoot(() => Promise.reject(new Error('chunk load failed')))).rejects.toThrow('chunk load failed')

    const { installBrowserDesktopBridge } = await import('@/lib/browser-desktop-bridge')
    expect(installBrowserDesktopBridge()).toBe(true)
    expect(window.hermesDesktop?.uiPreferences?.snapshot).toBeUndefined()
  })
})
