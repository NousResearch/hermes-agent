import { EventEmitter } from 'node:events'

import type { WebContents } from 'electron'
import { afterEach, describe, expect, it, vi } from 'vitest'

import {
  type GuestDebugger,
  PREVIEW_NETWORK_EVENT_CHANNEL,
  type PreviewNetworkEvent,
  startOwnedPreviewNetworkWatch,
  startPreviewNetworkWatch,
  stopOwnedPreviewNetworkWatch
} from './preview-network-watch'

const SECRETS = ['QUERY-SECRET', 'COOKIE-SECRET', 'HEADER-SECRET', 'BODY-SECRET', 'user:pass']

class FakeDebugger extends EventEmitter implements GuestDebugger {
  attached = false
  commands: Array<[string, unknown]> = []
  attach() {
    this.attached = true
  }
  detach() {
    this.attached = false
  }
  isAttached() {
    return this.attached
  }
  sendCommand(method: string, params?: Record<string, unknown>) {
    this.commands.push([method, params])

    return Promise.resolve({})
  }
  cdp(method: string, params: unknown) {
    this.emit('message', {}, method, params)
  }
}

const page = 'http://127.0.0.1:5173/checkout?session=QUERY-SECRET'

function sent(id: string, url: string, extra: Record<string, unknown> = {}) {
  return {
    initiator: { type: 'parser', url: page },
    request: { headers: { Authorization: 'Bearer HEADER-SECRET', Cookie: 'sid=COOKIE-SECRET' }, method: 'get', url },
    requestId: id,
    ...extra
  }
}

afterEach(() => vi.useRealTimers())

describe('startPreviewNetworkWatch', () => {
  it('reports only failures, stripped of query, credentials, headers and bodies', () => {
    const guest = new FakeDebugger()
    const events: PreviewNetworkEvent[] = []
    startPreviewNetworkWatch(guest, event => events.push(event))

    guest.cdp(
      'Network.requestWillBeSent',
      sent('1', 'http://127.0.0.1:5173/assets/photo.png?token=QUERY-SECRET', { type: 'Image' })
    )
    guest.cdp('Network.responseReceived', {
      requestId: '1',
      response: { headers: { 'Set-Cookie': 'sid=COOKIE-SECRET' }, status: 404 }
    })
    guest.cdp(
      'Network.requestWillBeSent',
      sent('2', 'https://user:pass@api.example.test/stock#frag', {
        initiator: { stack: { callFrames: [{ url: 'http://127.0.0.1:5173/app.js?v=QUERY-SECRET' }] }, type: 'script' },
        request: {
          headers: {},
          method: 'POST',
          postData: 'BODY-SECRET',
          url: 'https://user:pass@api.example.test/stock#frag'
        },
        type: 'Fetch'
      })
    )
    guest.cdp('Network.responseReceived', { requestId: '2', response: { status: 500 } })
    guest.cdp('Network.requestWillBeSent', sent('3', 'http://127.0.0.1:5173/ok.css'))
    guest.cdp('Network.responseReceived', { requestId: '3', response: { status: 200 } })
    guest.cdp('Network.loadingFinished', { requestId: '3' })
    guest.cdp('Network.requestWillBeSent', sent('4', 'http://127.0.0.1:5173/aborted'))
    guest.cdp('Network.loadingFailed', { canceled: true, errorText: 'net::ERR_ABORTED', requestId: '4' })
    guest.cdp('Network.requestWillBeSent', sent('5', 'http://127.0.0.1:9/down.js'))
    guest.cdp('Network.loadingFailed', { errorText: 'net::ERR_CONNECTION_REFUSED', requestId: '5' })

    expect(events).toEqual([
      {
        kind: 'request',
        request: {
          initiator: 'parser http://127.0.0.1:5173/checkout?…',
          method: 'GET',
          status: 404,
          type: 'Image',
          url: 'http://127.0.0.1:5173/assets/photo.png?…'
        }
      },
      {
        kind: 'request',
        request: {
          initiator: 'script http://127.0.0.1:5173/app.js?…',
          method: 'POST',
          status: 500,
          type: 'Fetch',
          url: 'https://api.example.test/stock'
        }
      },
      {
        kind: 'request',
        request: {
          error: 'net::ERR_CONNECTION_REFUSED',
          initiator: 'parser http://127.0.0.1:5173/checkout?…',
          method: 'GET',
          type: undefined,
          url: 'http://127.0.0.1:9/down.js'
        }
      }
    ])
    const wire = JSON.stringify(events)

    for (const secret of SECRETS) {
      expect(wire).not.toContain(secret)
    }

    // The debugger never buffers a response body for anyone to read back.
    expect(guest.commands).toEqual([['Network.enable', { maxResourceBufferSize: 0, maxTotalBufferSize: 0 }]])
  })

  it('ends itself after its time bound, refuses a guest another inspector owns', () => {
    vi.useFakeTimers()
    const guest = new FakeDebugger()
    const events: PreviewNetworkEvent[] = []
    startPreviewNetworkWatch(guest, event => events.push(event), { durationMs: 1000 })

    expect(() => startPreviewNetworkWatch(guest, () => undefined)).toThrow(/Another inspector/)
    vi.advanceTimersByTime(1000)
    expect(guest.isAttached()).toBe(false)
    expect(events).toEqual([{ kind: 'ended', reason: 'expired' }])

    guest.cdp('Network.requestWillBeSent', sent('9', 'http://127.0.0.1:5173/late.png'))
    guest.cdp('Network.responseReceived', { requestId: '9', response: { status: 404 } })
    expect(events).toHaveLength(1)
  })

  it('tags every event with the watch id and drops its guest listener when the watch ends', () => {
    const sentEvents: unknown[] = []
    const host = {
      isDestroyed: () => false,
      send: (_channel: string, payload: unknown) => sentEvents.push([_channel, payload])
    }
    const guest = Object.assign(new EventEmitter(), { debugger: new FakeDebugger(), id: 7 })
    const asContents = (value: object) => value as unknown as WebContents

    for (const watchId of [1, 2, 3]) {
      startOwnedPreviewNetworkWatch(asContents(host), asContents(guest), watchId)
      // A stop naming an older watch leaves the current one running.
      stopOwnedPreviewNetworkWatch(asContents(host), 7, watchId - 1)
      expect(guest.debugger.isAttached()).toBe(true)
      stopOwnedPreviewNetworkWatch(asContents(host), 7, watchId)
    }

    expect(guest.listenerCount('destroyed')).toBe(0)
    expect(sentEvents).toEqual(
      [1, 2, 3].map(watchId => [
        PREVIEW_NETWORK_EVENT_CHANNEL,
        { event: { kind: 'ended', reason: 'stopped' }, watchId, webContentsId: 7 }
      ])
    )
  })
})
