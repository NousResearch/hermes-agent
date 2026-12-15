import { afterEach, describe, expect, it, vi } from 'vitest'

import { createPreviewConsoleState } from './preview-console-state'
import { startPreviewNetworkWatch, stopPreviewNetworkWatch } from './preview-network'

type Listener = (payload: unknown) => void

function installBridge() {
  const listeners: Listener[] = []

  const bridge = {
    onEvent: vi.fn((listener: Listener) => {
      listeners.push(listener)

      return () => undefined
    }),
    start: vi.fn(async (_id: number) => ({ expiresAt: 1_000 })),
    stop: vi.fn(async (_id: number) => undefined)
  }

  vi.stubGlobal('window', { hermesDesktop: { previewNetwork: bridge } })

  return { bridge, emit: (payload: unknown) => listeners.forEach(listener => listener(payload)) }
}

afterEach(() => vi.unstubAllGlobals())

describe('preview failed-request watch routing', () => {
  it("lands each guest's failures only in its own tab, and an ended watch turns the toggle off", async () => {
    const { bridge, emit } = installBridge()
    const tabOne = createPreviewConsoleState()
    const tabTwo = createPreviewConsoleState()

    await startPreviewNetworkWatch(11, tabOne)
    await startPreviewNetworkWatch(22, tabTwo)
    expect(tabOne.$networkWatch.get()).toEqual({ expiresAt: 1_000, status: 'on' })

    emit({ event: { kind: 'request', request: { method: 'GET', status: 404, url: 'http://a.test/one.png' } }, webContentsId: 11 })
    emit({ event: { kind: 'request', request: { method: 'GET', status: 404, url: 'http://a.test/two.png' } }, webContentsId: 22 })
    // A guest nobody watches, and malformed payloads, reach no tab.
    emit({ event: { kind: 'request', request: { method: 'GET', status: 500, url: 'http://a.test/x' } }, webContentsId: 33 })
    emit({ event: { kind: 'request', request: { status: 404 } }, webContentsId: 11 })
    emit({ webContentsId: 'nope' })

    // A reload that fails the same way again collapses into one row with a count.
    emit({ event: { kind: 'request', request: { method: 'GET', status: 404, url: 'http://a.test/one.png' } }, webContentsId: 11 })
    expect(tabOne.$requests.get().map(request => [request.url, request.count])).toEqual([['http://a.test/one.png', 2]])
    expect(tabTwo.$requests.get().map(request => request.url)).toEqual(['http://a.test/two.png'])

    emit({ event: { kind: 'ended', reason: 'expired' }, webContentsId: 11 })
    expect(tabOne.$networkWatch.get()).toEqual({ status: 'off' })
    emit({ event: { kind: 'request', request: { method: 'GET', status: 404, url: 'http://a.test/late.png' } }, webContentsId: 11 })
    expect(tabOne.$requests.get()).toHaveLength(1)

    // Another tab cannot stop a watch it does not own.
    stopPreviewNetworkWatch(22, tabOne)
    expect(bridge.stop).not.toHaveBeenCalled()
    stopPreviewNetworkWatch(22, tabTwo)
    expect(bridge.stop).toHaveBeenCalledWith(22)
    expect(tabTwo.$networkWatch.get()).toEqual({ status: 'off' })
  })
})
