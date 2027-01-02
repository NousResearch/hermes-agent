// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { DesktopConnectionsRegistry, DesktopRegistryConnection, HermesPreviewFileChanged } from '@/global'
import { $connection } from '@/store/session'
import { clearWebappSession, seedWebappSession } from '@/test/webapp-session'

import { installBrowserDesktopBridge } from './browser-desktop-bridge'

type MutableWindow = Window & {
  __HERMES_AUTH_REQUIRED__?: boolean
  __HERMES_BASE_PATH__?: string
  __HERMES_UI_SURFACE__?: string
  hermesDesktop?: Window['hermesDesktop']
}

const win = window as unknown as MutableWindow

function setVisibilityState(state: DocumentVisibilityState) {
  Object.defineProperty(document, 'visibilityState', {
    configurable: true,
    value: state
  })
  document.dispatchEvent(new Event('visibilitychange'))
}

function jsonResponse(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), {
    headers: { 'content-type': 'application/json' },
    status
  })
}

const LOCAL: DesktopRegistryConnection = {
  id: 'local',
  kind: 'local',
  label: 'Hub',
  tokenPreview: null,
  tokenSet: false
}

const MINI: DesktopRegistryConnection = {
  authMode: 'token',
  headerNames: [],
  id: 'mini',
  kind: 'remote',
  label: 'Mini',
  tokenPreview: '...abcdef',
  tokenSet: true,
  url: 'https://mini.example.ts.net'
}

const REGISTRY: DesktopConnectionsRegistry = {
  connections: [LOCAL, MINI],
  lastUsed: 'local',
  launchMode: 'primary',
  primary: 'local',
  secureTokenStorage: true,
  version: 2
}

beforeEach(() => {
  vi.useFakeTimers()
  setVisibilityState('visible')
})

afterEach(() => {
  const hide = new Event('pagehide')
  Object.defineProperty(hide, 'persisted', { value: false })
  window.dispatchEvent(hide)
  window.dispatchEvent(new Event('beforeunload'))
  delete win.__HERMES_AUTH_REQUIRED__
  delete win.__HERMES_BASE_PATH__
  delete win.__HERMES_UI_SURFACE__
  clearWebappSession()
  Reflect.deleteProperty(win, 'hermesDesktop')
  document.documentElement.removeAttribute('data-hermes-desktop-host')
  $connection.set(null)
  setVisibilityState('visible')
  vi.useRealTimers()
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

describe('browser-hosted preview file watching', () => {
  it('polls /api/fs/stat, emits onPreviewFileChanged on stamp change, and stops polling on unwatch', async () => {
    seedWebappSession('served-token')
    $connection.set({ connectionId: 'local', mode: 'remote', profile: 'work' } as never)

    let stamp = 'stamp-v1'
    const statUrls: URL[] = []
    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: URL) => {
        if (url.pathname === '/api/fs/stat') {
          statUrls.push(url)

          return jsonResponse({ mtimeMs: 1000, path: '/srv/report.html', size: 12, stamp })
        }

        return jsonResponse({})
      })
    )

    expect(installBrowserDesktopBridge()).toBe(true)
    const desktop = win.hermesDesktop!
    const events: HermesPreviewFileChanged[] = []
    const unsubscribe = desktop.onPreviewFileChanged(payload => events.push(payload))

    const watch = await desktop.watchPreviewFile('file:///srv/report.html')
    expect('id' in watch).toBe(true)
    if (!('id' in watch)) {
      throw new Error('expected watch handle')
    }

    expect(watch.path).toBe('/srv/report.html')
    expect(statUrls).toHaveLength(1)
    expect(statUrls[0]!.searchParams.get('path')).toBe('/srv/report.html')
    expect(statUrls[0]!.searchParams.get('profile')).toBe('work')
    expect(events).toEqual([])

    // Unchanged poll produces no event.
    await vi.advanceTimersByTimeAsync(2_000)
    expect(statUrls.length).toBeGreaterThanOrEqual(2)
    expect(events).toEqual([])

    // Changing the server stamp emits a preview-change payload matching Electron's contract.
    stamp = 'stamp-v2'
    await vi.advanceTimersByTimeAsync(2_000)
    expect(events).toEqual([{ id: watch.id, path: '/srv/report.html', url: 'file:///srv/report.html' }])

    // Unwatching stops all further stat requests.
    const countBeforeStop = statUrls.length
    await expect(desktop.stopPreviewFileWatch(watch.id)).resolves.toBe(true)
    await expect(desktop.stopPreviewFileWatch(watch.id)).resolves.toBe(false)
    await vi.advanceTimersByTimeAsync(10_000)
    expect(statUrls.length).toBe(countBeforeStop)

    unsubscribe()
  })

  it('pauses polling while document is hidden and catches up immediately when visible again', async () => {
    seedWebappSession('served-token')

    let stamp = 's1'
    const statCalls: URL[] = []
    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: URL) => {
        if (url.pathname === '/api/fs/stat') {
          statCalls.push(url)

          return jsonResponse({ mtimeMs: 1000, path: '/srv/notes.md', size: 10, stamp })
        }

        return jsonResponse({})
      })
    )

    expect(installBrowserDesktopBridge()).toBe(true)
    const desktop = win.hermesDesktop!
    const events: HermesPreviewFileChanged[] = []
    const unsubscribe = desktop.onPreviewFileChanged(payload => events.push(payload))

    const watch = await desktop.watchPreviewFile('file:///srv/notes.md')
    expect('id' in watch).toBe(true)
    const afterStart = statCalls.length

    setVisibilityState('hidden')
    stamp = 's2'
    await vi.advanceTimersByTimeAsync(20_000)
    expect(statCalls.length).toBe(afterStart)
    expect(events).toEqual([])

    setVisibilityState('visible')
    await vi.advanceTimersByTimeAsync(300)
    expect(statCalls.length).toBeGreaterThan(afterStart)
    expect(events).toHaveLength(1)

    if ('id' in watch) {
      await desktop.stopPreviewFileWatch(watch.id)
    }

    unsubscribe()
  })

  it('suppresses emits while a watched file is deleted and refreshes when recreated', async () => {
    seedWebappSession('served-token')

    let state: { missing: true } | { missing: false; stamp: string } = { missing: false, stamp: 's1' }
    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: URL) => {
        if (url.pathname === '/api/fs/stat') {
          if (state.missing) {
            return jsonResponse({ detail: 'File not found' }, 404)
          }

          return jsonResponse({ mtimeMs: 1000, path: '/srv/live.html', size: 10, stamp: state.stamp })
        }

        return jsonResponse({})
      })
    )

    expect(installBrowserDesktopBridge()).toBe(true)
    const desktop = win.hermesDesktop!
    const events: HermesPreviewFileChanged[] = []
    const unsubscribe = desktop.onPreviewFileChanged(payload => events.push(payload))

    const watch = await desktop.watchPreviewFile('file:///srv/live.html')
    expect('id' in watch).toBe(true)

    state = { missing: true }
    await vi.advanceTimersByTimeAsync(4_000)
    expect(events).toEqual([])

    state = { missing: false, stamp: 's2' }
    await vi.advanceTimersByTimeAsync(5_000)
    expect(events).toHaveLength(1)

    if ('id' in watch) {
      await desktop.stopPreviewFileWatch(watch.id)
    }

    unsubscribe()
  })

  it('returns structured ENOENT on missing files and refuses non-file URLs without network calls', async () => {
    seedWebappSession('served-token')
    const fetchMock = vi.fn(async (url: URL) => {
      if (url.pathname === '/api/fs/stat') {
        return jsonResponse({ detail: 'File not found' }, 404)
      }

      return jsonResponse({})
    })

    vi.stubGlobal('fetch', fetchMock)
    expect(installBrowserDesktopBridge()).toBe(true)
    const desktop = win.hermesDesktop!

    await expect(desktop.watchPreviewFile('https://example.com/page.html')).resolves.toMatchObject({
      error: 'EINVAL',
      ok: false
    })
    await expect(desktop.watchPreviewFile('file:///srv/..%2fetc/passwd')).resolves.toMatchObject({
      error: 'EINVAL',
      ok: false
    })
    expect(fetchMock).not.toHaveBeenCalled()

    await expect(desktop.watchPreviewFile('file:///srv/deleted.html')).resolves.toMatchObject({
      error: 'ENOENT',
      ok: false
    })
    expect(fetchMock).toHaveBeenCalledTimes(1)

    // Missing watch does not arm a polling loop.
    await vi.advanceTimersByTimeAsync(10_000)
    expect(fetchMock).toHaveBeenCalledTimes(1)
  })

  it('degrades quietly without repeated polling on older gateways missing /api/fs/stat', async () => {
    seedWebappSession('served-token')
    const fetchMock = vi.fn(async () => jsonResponse({ detail: 'No such API endpoint: /api/fs/stat' }, 404))
    vi.stubGlobal('fetch', fetchMock)

    expect(installBrowserDesktopBridge()).toBe(true)
    const desktop = win.hermesDesktop!

    const watch = await desktop.watchPreviewFile('file:///srv/old-gateway.html')
    expect('id' in watch).toBe(true)
    expect(fetchMock).toHaveBeenCalledTimes(1)

    await vi.advanceTimersByTimeAsync(15_000)
    expect(fetchMock).toHaveBeenCalledTimes(1)
  })

  it('routes relayed secondary gateway preview watches through /api/relay/<id>/api/fs/stat', async () => {
    win.__HERMES_AUTH_REQUIRED__ = true
    win.__HERMES_BASE_PATH__ = '/hermes'
    win.__HERMES_UI_SURFACE__ = 'webapp'

    let stamp = 'mini-v1'
    const statRequests: URL[] = []
    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: URL) => {
        if (url.pathname === '/hermes/api/gateway-connections') {
          return jsonResponse(REGISTRY)
        }

        if (url.pathname === '/hermes/api/relay/mini/api/fs/stat') {
          statRequests.push(url)

          return jsonResponse({ mtimeMs: 2000, path: '/remote/dashboard.html', size: 32, stamp })
        }

        return jsonResponse({})
      })
    )

    expect(installBrowserDesktopBridge()).toBe(true)
    const desktop = win.hermesDesktop!
    await desktop.connections!.list()
    $connection.set({ ...(await desktop.getConnectionFor!({ connectionId: 'mini', profile: 'research' })) })

    const events: HermesPreviewFileChanged[] = []
    const unsubscribe = desktop.onPreviewFileChanged(payload => events.push(payload))

    const watch = await desktop.watchPreviewFile('file:///remote/dashboard.html')
    expect('id' in watch).toBe(true)

    // Even if the window switches back to local, this watch stays pinned to Mini.
    $connection.set({ connectionId: 'local', mode: 'remote', profile: 'default' } as never)
    stamp = 'mini-v2'
    await vi.advanceTimersByTimeAsync(2_000)

    expect(statRequests.length).toBeGreaterThanOrEqual(2)
    expect(statRequests.every(u => u.pathname === '/hermes/api/relay/mini/api/fs/stat')).toBe(true)
    expect(statRequests.every(u => u.searchParams.get('profile') === 'research')).toBe(true)
    expect(events).toHaveLength(1)

    if ('id' in watch) {
      await desktop.stopPreviewFileWatch(watch.id)
    }

    unsubscribe()
  })

  it('deduplicates concurrent watches on the same file and keeps healthy watches unblocked by backed-off peers', async () => {
    seedWebappSession('served-token')

    let healthyStamp = 'h1'
    let healthyPolls = 0
    let flakyPolls = 0
    let flakyFailing = false
    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: URL) => {
        if (url.pathname === '/api/fs/stat') {
          const filePath = url.searchParams.get('path')

          if (filePath === '/srv/flaky.html') {
            flakyPolls += 1

            if (flakyFailing) {
              return jsonResponse({ detail: 'Temporary upstream outage' }, 503)
            }

            return jsonResponse({ mtimeMs: 1000, path: '/srv/flaky.html', size: 10, stamp: 'f1' })
          }

          healthyPolls += 1

          return jsonResponse({ mtimeMs: 1000, path: '/srv/shared.html', size: 10, stamp: healthyStamp })
        }

        return jsonResponse({})
      })
    )

    expect(installBrowserDesktopBridge()).toBe(true)
    const desktop = win.hermesDesktop!
    const events: HermesPreviewFileChanged[] = []
    const unsubscribe = desktop.onPreviewFileChanged(payload => events.push(payload))

    // Start flaky watch, let it fail twice so it backs off past 1.5s.
    const flaky = await desktop.watchPreviewFile('file:///srv/flaky.html')
    expect('id' in flaky).toBe(true)
    flakyFailing = true
    await vi.advanceTimersByTimeAsync(1_600)
    expect(flakyPolls).toBe(2)

    // Add TWO watches on /srv/shared.html while flaky is backed off.
    const watchA = await desktop.watchPreviewFile('file:///srv/shared.html')
    const watchB = await desktop.watchPreviewFile('file:///srv/shared.html')
    expect('id' in watchA && 'id' in watchB).toBe(true)
    const healthyAfterStart = healthyPolls
    expect(healthyAfterStart).toBe(1)

    // Healthy watches must still poll on their 1.5s cadence AND collapse into ONE stat call per cycle.
    healthyStamp = 'h2'
    await vi.advanceTimersByTimeAsync(1_700)
    expect(healthyPolls).toBe(healthyAfterStart + 1)
    expect(events).toHaveLength(2)

    if ('id' in flaky) {
      await desktop.stopPreviewFileWatch(flaky.id)
    }

    if ('id' in watchA) {
      await desktop.stopPreviewFileWatch(watchA.id)
    }

    if ('id' in watchB) {
      await desktop.stopPreviewFileWatch(watchB.id)
    }

    unsubscribe()
  })

  it('keeps independent targets unblocked by a slow sibling and merges staggered watches on the same file into one poll loop', async () => {
    seedWebappSession('served-token')

    let fastStamp = 'fast-1'
    let slowStatPending = false
    let releaseSlow!: () => void
    const slowPolls: number[] = []
    const fastPolls: number[] = []
    const staggeredPolls: number[] = []

    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: URL) => {
        if (url.pathname !== '/api/fs/stat') {
          return jsonResponse({})
        }

        const filePath = url.searchParams.get('path')

        if (filePath === '/srv/slow.html') {
          slowPolls.push(Date.now())

          if (slowStatPending) {
            return new Promise<Response>(resolve => {
              releaseSlow = () =>
                resolve(jsonResponse({ mtimeMs: 1000, path: '/srv/slow.html', size: 10, stamp: 'slow-1' }))
            })
          }

          return jsonResponse({ mtimeMs: 1000, path: '/srv/slow.html', size: 10, stamp: 'slow-1' })
        }

        if (filePath === '/srv/fast.html') {
          fastPolls.push(Date.now())

          return jsonResponse({ mtimeMs: 1000, path: '/srv/fast.html', size: 10, stamp: fastStamp })
        }

        staggeredPolls.push(Date.now())

        return jsonResponse({ mtimeMs: 1000, path: '/srv/staggered.html', size: 10, stamp: 'stag-1' })
      })
    )

    expect(installBrowserDesktopBridge()).toBe(true)
    const desktop = win.hermesDesktop!
    const events: HermesPreviewFileChanged[] = []
    const unsubscribe = desktop.onPreviewFileChanged(payload => events.push(payload))

    const slowWatch = await desktop.watchPreviewFile('file:///srv/slow.html')
    const fastWatch = await desktop.watchPreviewFile('file:///srv/fast.html')
    expect('id' in slowWatch && 'id' in fastWatch).toBe(true)

    // Hang the slow target's next poll while editing the fast target.
    slowStatPending = true
    fastStamp = 'fast-2'
    await vi.advanceTimersByTimeAsync(1_700)

    // Fast target must have polled AND emitted while the slow target's request is still in flight.
    expect(slowPolls.length).toBe(2)
    expect(fastPolls.length).toBeGreaterThanOrEqual(2)
    expect(events).toHaveLength(1)
    expect(events[0]?.path).toBe('/srv/fast.html')

    // Fast target must ALSO keep polling a second time while slow is STILL hanging.
    fastStamp = 'fast-3'
    await vi.advanceTimersByTimeAsync(1_700)
    expect(events).toHaveLength(2)

    releaseSlow()
    await Promise.resolve()

    // Staggered watches on the same file share one target poll loop (no duplicate startup or split schedules).
    const stagA = await desktop.watchPreviewFile('file:///srv/staggered.html')
    await vi.advanceTimersByTimeAsync(700)
    const stagB = await desktop.watchPreviewFile('file:///srv/staggered.html')
    expect('id' in stagA && 'id' in stagB).toBe(true)
    const pollsBeforeWindow = staggeredPolls.length
    await vi.advanceTimersByTimeAsync(3_100)
    // Two 1.5s intervals -> at most 2 polls total (never 4 from two unmerged schedules).
    expect(staggeredPolls.length - pollsBeforeWindow).toBeLessThanOrEqual(2)

    for (const handle of [slowWatch, fastWatch, stagA, stagB]) {
      if ('id' in handle) {
        await desktop.stopPreviewFileWatch(handle.id)
      }
    }

    unsubscribe()
  })

  it('keeps a retryable watch on transient startup failure, catches up on recovery, and detects later edits', async () => {
    seedWebappSession('served-token')

    let outage = true
    let stamp = 'recovered-v1'
    let attempts = 0

    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: URL) => {
        if (url.pathname === '/api/fs/stat') {
          attempts += 1

          if (outage) {
            return jsonResponse({ detail: 'Gateway restarting' }, 503)
          }

          return jsonResponse({ mtimeMs: 1000, path: '/srv/flaky-start.html', size: 16, stamp })
        }

        return jsonResponse({})
      })
    )

    expect(installBrowserDesktopBridge()).toBe(true)
    const desktop = win.hermesDesktop!
    const events: HermesPreviewFileChanged[] = []
    const unsubscribe = desktop.onPreviewFileChanged(payload => events.push(payload))

    // Initial 503 must NOT permanently fail the watch; it resolves a live watch handle armed with backoff.
    const watch = await desktop.watchPreviewFile('file:///srv/flaky-start.html')
    expect('id' in watch).toBe(true)
    if (!('id' in watch)) {
      throw new Error('expected watch handle')
    }

    expect(attempts).toBe(1)
    expect(events).toEqual([])

    // Backoff retries while still down (3s for failure #1 -> attempt #2).
    await vi.advanceTimersByTimeAsync(3_100)
    expect(attempts).toBe(2)
    expect(events).toEqual([])

    // Gateway recovers before retry #2 (6s for failure #2 -> attempt #3) and emits a catch-up refresh.
    outage = false
    await vi.advanceTimersByTimeAsync(6_300)
    expect(attempts).toBe(3)
    expect(events).toEqual([{ id: watch.id, path: '/srv/flaky-start.html', url: 'file:///srv/flaky-start.html' }])

    // Subsequent edits continue to be detected on the normal 1.5s cadence.
    stamp = 'recovered-v2'
    await vi.advanceTimersByTimeAsync(1_700)
    expect(events).toHaveLength(2)

    await desktop.stopPreviewFileWatch(watch.id)
    unsubscribe()
  })

  it('pauses watches across persisted bfcache pagehide/pageshow and only disposes on non-persisted pagehide', async () => {
    seedWebappSession('served-token')

    let stamp = 'bf-1'
    let statCount = 0
    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: URL) => {
        if (url.pathname === '/api/fs/stat') {
          statCount += 1

          return jsonResponse({ mtimeMs: 1000, path: '/srv/bfcache.html', size: 12, stamp })
        }

        return jsonResponse({})
      })
    )

    expect(installBrowserDesktopBridge()).toBe(true)
    const desktop = win.hermesDesktop!
    const events: HermesPreviewFileChanged[] = []
    const unsubscribe = desktop.onPreviewFileChanged(payload => events.push(payload))

    const watch = await desktop.watchPreviewFile('file:///srv/bfcache.html')
    expect('id' in watch).toBe(true)
    expect(statCount).toBe(1)

    // `beforeunload` must not tear down the watcher before bfcache eligibility is settled.
    window.dispatchEvent(new Event('beforeunload'))

    // Persisted pagehide (bfcache) pauses polling without destroying watches or listeners.
    const persistedHide = new Event('pagehide')
    Object.defineProperty(persistedHide, 'persisted', { value: true })
    window.dispatchEvent(persistedHide)

    stamp = 'bf-2'
    await vi.advanceTimersByTimeAsync(10_000)
    expect(statCount).toBe(1)
    expect(events).toEqual([])

    // Restoring from bfcache resumes polling immediately and catches the edit made while hidden.
    const persistedShow = new Event('pageshow')
    Object.defineProperty(persistedShow, 'persisted', { value: true })
    window.dispatchEvent(persistedShow)

    await vi.advanceTimersByTimeAsync(200)
    expect(statCount).toBe(2)
    expect(events).toHaveLength(1)

    // Non-persisted pagehide disposes watches and stops all further polling.
    const terminalHide = new Event('pagehide')
    Object.defineProperty(terminalHide, 'persisted', { value: false })
    window.dispatchEvent(terminalHide)

    const countAtDispose = statCount
    stamp = 'bf-3'
    await vi.advanceTimersByTimeAsync(10_000)
    expect(statCount).toBe(countAtDispose)

    unsubscribe()
  })
})
