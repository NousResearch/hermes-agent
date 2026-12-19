import { afterEach, describe, expect, it, vi } from 'vitest'

import { createPreviewConsoleState } from './preview-console-state'

type Listener = (payload: unknown) => void

function installBridge() {
  const listeners: Listener[] = []

  const bridge = {
    onEvent: vi.fn((listener: Listener) => {
      listeners.push(listener)

      return () => undefined
    }),
    start: vi.fn(async (_id: number, _watchId: number) => ({ expiresAt: 1_000 })),
    stop: vi.fn(async (_id: number) => undefined)
  }

  vi.stubGlobal('window', { hermesDesktop: { previewNetwork: bridge } })

  // The watch id the tab last asked main to start on `guest`; main tags that watch's events with it.
  const watchOf = (guest: number) => bridge.start.mock.calls.filter(([id]) => id === guest).at(-1)?.[1]

  return { bridge, emit: (payload: unknown) => listeners.forEach(listener => listener(payload)), watchOf }
}

afterEach(() => vi.unstubAllGlobals())

// The renderer subscribes to main once per module; each case gets a fresh module and bridge.
async function loadWatch() {
  vi.resetModules()

  return import('./preview-network')
}

describe('preview failed-request watch routing', () => {
  it("lands each guest's failures only in its own tab, and an ended watch turns the toggle off", async () => {
    const { bridge, emit, watchOf } = installBridge()
    const { startPreviewNetworkWatch, stopPreviewNetworkWatch } = await loadWatch()
    const tabOne = createPreviewConsoleState()
    const tabTwo = createPreviewConsoleState()

    await startPreviewNetworkWatch(11, tabOne)
    await startPreviewNetworkWatch(22, tabTwo)
    expect(tabOne.$networkWatch.get()).toEqual({ expiresAt: 1_000, status: 'on' })

    emit({
      event: { kind: 'request', request: { method: 'GET', status: 404, url: 'http://a.test/one.png' } },
      watchId: watchOf(11),
      webContentsId: 11
    })
    emit({
      event: { kind: 'request', request: { method: 'GET', status: 404, url: 'http://a.test/two.png' } },
      watchId: watchOf(22),
      webContentsId: 22
    })
    // A guest nobody watches, and malformed payloads, reach no tab.
    emit({
      event: { kind: 'request', request: { method: 'GET', status: 500, url: 'http://a.test/x' } },
      watchId: 1,
      webContentsId: 33
    })
    emit({ event: { kind: 'request', request: { status: 404 } }, watchId: watchOf(11), webContentsId: 11 })
    emit({ webContentsId: 'nope' })

    // A reload that fails the same way again collapses into one row with a count.
    emit({
      event: { kind: 'request', request: { method: 'GET', status: 404, url: 'http://a.test/one.png' } },
      watchId: watchOf(11),
      webContentsId: 11
    })
    expect(tabOne.$requests.get().map(request => [request.url, request.count])).toEqual([['http://a.test/one.png', 2]])
    expect(tabTwo.$requests.get().map(request => request.url)).toEqual(['http://a.test/two.png'])

    emit({ event: { kind: 'ended', reason: 'expired' }, watchId: watchOf(11), webContentsId: 11 })
    expect(tabOne.$networkWatch.get()).toEqual({ status: 'off' })
    emit({
      event: { kind: 'request', request: { method: 'GET', status: 404, url: 'http://a.test/late.png' } },
      watchId: watchOf(11),
      webContentsId: 11
    })
    expect(tabOne.$requests.get()).toHaveLength(1)

    // Another tab cannot stop a watch it does not own.
    stopPreviewNetworkWatch(22, tabOne)
    expect(bridge.stop).not.toHaveBeenCalled()
    stopPreviewNetworkWatch(22, tabTwo)
    expect(bridge.stop).toHaveBeenCalledWith(22, watchOf(22))
    expect(tabTwo.$networkWatch.get()).toEqual({ status: 'off' })
  })

  it('a stopped watch’s late ended event cannot switch off the watch restarted after it', async () => {
    const { bridge, emit } = installBridge()
    const { startPreviewNetworkWatch, stopPreviewNetworkWatch } = await loadWatch()
    const tab = createPreviewConsoleState()

    await startPreviewNetworkWatch(11, tab)
    const oldWatch = bridge.start.mock.calls[0][1]
    stopPreviewNetworkWatch(11, tab)
    await startPreviewNetworkWatch(11, tab)
    const newWatch = bridge.start.mock.calls[1][1]

    // Main answers the first stop only now, after the restart.
    emit({ event: { kind: 'ended', reason: 'stopped' }, watchId: oldWatch, webContentsId: 11 })
    emit({
      event: { kind: 'request', request: { method: 'GET', status: 404, url: 'http://a.test/old.png' } },
      watchId: oldWatch,
      webContentsId: 11
    })
    expect(tab.$networkWatch.get()).toEqual({ expiresAt: 1_000, status: 'on' })

    emit({
      event: { kind: 'request', request: { method: 'GET', status: 404, url: 'http://a.test/new.png' } },
      watchId: newWatch,
      webContentsId: 11
    })
    expect(tab.$requests.get().map(request => request.url)).toEqual(['http://a.test/new.png'])
  })
})
