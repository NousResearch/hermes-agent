// @vitest-environment jsdom
import { describe, expect, it } from 'vitest'
import { nativeKey } from './screen-native-client'

const key = (value: string, flags = {}) =>
  nativeKey({ key: value, ctrlKey: false, altKey: false, metaKey: false, shiftKey: false, ...flags })

describe('native Mac input mapping', () => {
  it('keeps text distinct from Mac shortcuts and modifier-only events', () => {
    expect(key('A', { shiftKey: true })).toEqual({ type: 'text', text: 'A' })
    expect(key('l', { metaKey: true })).toEqual({ type: 'key', key: 'cmd+l' })
    expect(key('Enter')).toEqual({ type: 'key', key: 'return' })
    expect(key('ArrowLeft', { altKey: true })).toEqual({ type: 'key', key: 'alt+left' })
    expect(key('Meta', { metaKey: true })).toBeNull()
  })
})

import { waitFor } from '@testing-library/react'
import { vi } from 'vitest'
import NativeWindowClient from './screen-native-client'
import { NATIVE_SCREEN_LOCALES } from './screen-native-locales'

it.each(['window', 'desktop'])('waits for a new %s frame after takeover before sending queued input', async mode => {
  class Socket extends EventTarget {
    readyState: number = WebSocket.OPEN
    sent: Array<Record<string, unknown>> = []
    send(raw: string) {
      this.sent.push(JSON.parse(raw))
    }
    close() {
      this.readyState = WebSocket.CLOSED
    }
  }
  const socket = new Socket()
  const host = document.createElement('div')
  document.body.append(host)
  const context = vi
    .spyOn(HTMLCanvasElement.prototype, 'getContext')
    .mockReturnValue({ drawImage() {}, clearRect() {} } as unknown as CanvasRenderingContext2D)
  vi.stubGlobal(
    'Image',
    class {
      naturalWidth = 800
      naturalHeight = 600
      src = ''
      async decode() {}
    }
  )
  const client = new NativeWindowClient(host, socket as unknown as WebSocket, NATIVE_SCREEN_LOCALES.en)
  const frame = (id: string, unchanged = false) =>
    socket.dispatchEvent(
      new MessageEvent('message', {
        data: JSON.stringify({ type: 'frame', frame_id: id, data_url: unchanged ? undefined : 'fixture', unchanged, target: mode === 'desktop' ? { kind: 'desktop', display_id: 'primary' } : { pid: 1, window_id: 2 } })
      })
    )
  try {
    socket.dispatchEvent(new Event('open'))
    frame('watching')
    await waitFor(() => expect(host.querySelector('canvas')?.width).toBe(800))
    expect(host.querySelector('select')?.hidden).toBe(mode === 'desktop')
    if (mode === 'desktop') expect(host.textContent).toContain('Main macOS desktop')
    client.viewOnly = false
    client.clipboardPasteFrom('hello')
    frame('fresh')
    await waitFor(() => expect(socket.sent.at(-1)).toMatchObject({ type: 'text', text: 'hello', frame_id: 'fresh' }))
    frame('after-input', true)
    await new Promise(resolve => setTimeout(resolve, 0))
    client.clipboardPasteFrom('next')
    await waitFor(() => expect(socket.sent.at(-1)).toMatchObject({ type: 'text', text: 'next', frame_id: 'after-input' }))
    expect(host.querySelector('canvas')?.width).toBe(800)
    for (let i = 0; i < 3; i++) host.querySelector('canvas')?.dispatchEvent(new WheelEvent('wheel', { deltaY: 100 }))
    frame('wheel-ready', true)
    await waitFor(() => expect(socket.sent.at(-1)).toMatchObject({ type: 'scroll', direction: 'down', amount: 9, frame_id: 'wheel-ready' }))
    client.viewOnly = true
    client.clipboardPasteFrom('blocked')
    expect(socket.sent.filter(x => x.text === 'blocked')).toHaveLength(0)
  } finally {
    client.disconnect()
    host.remove()
    context.mockRestore()
    vi.unstubAllGlobals()
  }
})

it('draws the Mac pointer from frame metadata and shows a crosshair to aim with', async () => {
  class Socket extends EventTarget {
    readyState: number = WebSocket.OPEN
    send() {}
    close() {
      this.readyState = WebSocket.CLOSED
    }
  }
  const socket = new Socket()
  const host = document.createElement('div')
  document.body.append(host)
  const moves: Array<[number, number]> = []
  const ctx = {
    drawImage: vi.fn(),
    clearRect() {},
    beginPath() {},
    moveTo: (x: number, y: number) => moves.push([x, y]),
    lineTo() {},
    closePath() {},
    fill() {},
    stroke() {},
    arc() {}
  }
  const context = vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(ctx as unknown as CanvasRenderingContext2D)
  vi.stubGlobal(
    'Image',
    class {
      naturalWidth = 800
      naturalHeight = 600
      src = ''
      async decode() {}
    }
  )
  const client = new NativeWindowClient(host, socket as unknown as WebSocket, NATIVE_SCREEN_LOCALES.en)
  const frame = (cursor: unknown, unchanged = false) =>
    socket.dispatchEvent(
      new MessageEvent('message', {
        data: JSON.stringify({ type: 'frame', frame_id: 'f', data_url: unchanged ? undefined : 'fixture', unchanged, cursor, target: { kind: 'desktop', display_id: 'primary' } })
      })
    )
  try {
    expect(host.querySelector('canvas')?.style.cursor).toBe('crosshair')
    frame({ x: 0.5, y: 0.25 })
    await waitFor(() => expect(moves.at(-1)).toEqual([400, 150]))
    frame({ x: 0.1, y: 0.1 }, true)
    await waitFor(() => expect(moves.at(-1)).toEqual([80, 60]))
    expect(ctx.drawImage).toHaveBeenCalledTimes(2)
  } finally {
    client.disconnect()
    host.remove()
    context.mockRestore()
    vi.unstubAllGlobals()
  }
})
