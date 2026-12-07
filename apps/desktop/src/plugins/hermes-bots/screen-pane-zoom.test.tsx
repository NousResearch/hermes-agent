import { act, render, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { DisplayStatus } from './screen-connection'
import type * as ScreenConnection from './screen-connection'
import type { RosterRow } from './types'

interface MockRfb {
  cursorCanvas: HTMLCanvasElement | null
  emit: (type: string, detail?: unknown) => void
  scaleWrites: boolean[]
  scaleViewport: boolean
  viewOnly: boolean
}

const rfbs = vi.hoisted(() => [] as MockRfb[])
const createFallbackCursor = vi.hoisted(() => ({ enabled: false }))

vi.mock('@hermes/plugin-sdk', async () => {
  const { useStore } = await import('@nanostores/react')
  const { onGatewayEvent } = await import('../../contrib/events')
  const { onBrowserZoomSettled } = await import('../../lib/browser-zoom')

  return {
    Button: ({ children, ...props }: React.ButtonHTMLAttributes<HTMLButtonElement>) => (
      <button {...props}>{children}</button>
    ),
    Codicon: () => null,
    EmptyState: () => null,
    GlyphSpinner: () => null,
    onBrowserZoomSettled,
    Tip: ({ children }: { children: ReactNode }) => <>{children}</>,
    host: {
      onEvent: onGatewayEvent,
      retainProfile: async () => () => {}
    },
    useValue: useStore
  }
})
vi.mock('./routing', () => {
  const route = { connectionId: 'host-a', mode: 'remote', profile: 'default', targetProfile: 'default' }

  return { botConnectionRoute: () => route, resolveBotConnectionRoute: () => ({ route, status: 'resolved' }) }
})
vi.mock('./data', () => ({ botSelectionKey: (bot: RosterRow) => bot.name }))
vi.mock('./i18n', () => ({
  useBots: () => ({
    screen: {
      controlTaken: 'Another viewer took control',
      handBack: 'Hand back',
      reconnect: 'Reconnect',
      streamLost: 'Stream lost',
      takeOver: 'Take over',
      title: 'Screen',
      youControl: 'You control'
    }
  })
}))
vi.mock('./screen-connection', async importActual => ({
  ...(await importActual<typeof ScreenConnection>()),
  displayRequest: vi.fn(),
  isEventForBotScreen: () => false,
  resolveScreenWsUrl: vi.fn(async () => 'ws://localhost/api/display/ws')
}))
vi.mock('@novnc/novnc', () => ({
  default: class {
    cursorCanvas: HTMLCanvasElement | null = null
    scaleWrites: boolean[] = []
    viewOnly = true
    private _scaleViewport = false
    private listeners = new Map<string, Array<(event: { detail?: unknown }) => void>>()

    constructor(
      _target: HTMLElement,
      private socket: { close: () => void }
    ) {
      if (createFallbackCursor.enabled) {
        const canvas = window.document.createElement('canvas')
        canvas.style.position = 'fixed'
        canvas.style.zIndex = '65535'
        canvas.style.pointerEvents = 'none'
        canvas.style.visibility = 'hidden'
        window.document.body.appendChild(canvas)
        this.cursorCanvas = canvas
      }

      rfbs.push(this)
    }

    get scaleViewport() {
      return this._scaleViewport
    }

    set scaleViewport(value: boolean) {
      this._scaleViewport = value
      this.scaleWrites.push(value)
    }

    emit(type: string, detail?: unknown) {
      for (const listener of this.listeners.get(type) ?? []) {
        listener({ detail })
      }
    }

    addEventListener(type: string, callback: (event: { detail?: unknown }) => void) {
      this.listeners.set(type, [...(this.listeners.get(type) ?? []), callback])

      if (type === 'connect') {
        queueMicrotask(() => callback({}))
      }
    }

    disconnect() {
      this.cursorCanvas?.remove()
      this.socket.close()
    }

    focus() {}
  }
}))

import { displayRequest } from './screen-connection'
import { BotScreenPane } from './screen-pane'
import { $screenState } from './screen-state'

const bot: RosterRow = { name: 'default' }
const originalDesktop = window.hermesDesktop

const status: DisplayStatus = {
  display: ':20',
  geometry: '1440x900',
  install_command: null,
  installed: true,
  lease: { epoch: 1, holder: 'human', reason: '', since: 1, viewer_hash: 'e0f9a555d558', viewer_id: null },
  missing: [],
  pid: 42,
  profile: 'default',
  profile_key: '/synthetic/agent/.hermes',
  running: true,
  socket: '/synthetic/runtime/rfb.sock',
  supported: true
}

beforeEach(() => {
  $screenState.set({})
  rfbs.length = 0
  createFallbackCursor.enabled = false
  vi.mocked(displayRequest)
    .mockReset()
    .mockResolvedValue({ ...status, ticket: 'test-ticket', viewer_id: 'this-viewer' })
  vi.stubGlobal(
    'WebSocket',
    class {
      addEventListener() {}
      close() {}
    }
  )
})

afterEach(() => {
  window.hermesDesktop = originalDesktop
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

it('tags noVNC fallback cursor canvases on document.body without tagging unrelated canvases', async () => {
  const unrelated = window.document.createElement('canvas')
  unrelated.style.position = 'fixed'
  unrelated.style.zIndex = '65535'
  unrelated.style.pointerEvents = 'none'
  window.document.body.appendChild(unrelated)

  createFallbackCursor.enabled = true

  try {
    const view = render(<BotScreenPane bot={bot} />)
    await waitFor(() => expect(rfbs).toHaveLength(1))

    expect(rfbs[0].cursorCanvas?.hasAttribute('data-remote-screen-cursor')).toBe(true)
    expect(unrelated.hasAttribute('data-remote-screen-cursor')).toBe(false)

    view.unmount()
  } finally {
    unrelated.remove()
  }
})

it('re-applies scaleViewport across two animation frames on live UI zoom changes and cleans up on disconnect', async () => {
  const zoomListeners = new Set<(state: { level: number; percent: number }) => void>()
  let nextFrameId = 1
  const pendingFrames = new Map<number, FrameRequestCallback>()

  vi.spyOn(window, 'requestAnimationFrame').mockImplementation(callback => {
    const id = nextFrameId++
    pendingFrames.set(id, callback)

    return id
  })
  vi.spyOn(window, 'cancelAnimationFrame').mockImplementation(id => {
    pendingFrames.delete(id)
  })

  window.hermesDesktop = {
    ...originalDesktop,
    zoom: {
      factor: () => 1.25,
      get: async () => ({ level: 1, percent: 125 }),
      onChanged: callback => {
        zoomListeners.add(callback)

        return () => {
          zoomListeners.delete(callback)
        }
      },
      setPercent: () => {}
    }
  } as typeof window.hermesDesktop

  const flushOneFrame = () => {
    const batch = Array.from(pendingFrames.entries())
    pendingFrames.clear()

    for (const [, callback] of batch) {
      callback(performance.now())
    }
  }

  const view = render(<BotScreenPane bot={bot} />)
  await waitFor(() => expect(rfbs).toHaveLength(1))
  expect(zoomListeners.size).toBe(1)

  const initialWrites = rfbs[0].scaleWrites.length
  act(() => {
    for (const listener of zoomListeners) {
      listener({ level: 1, percent: 125 })
    }
  })
  expect(rfbs[0].scaleWrites.length).toBe(initialWrites + 1)

  act(() => flushOneFrame())
  expect(rfbs[0].scaleWrites.length).toBe(initialWrites + 2)

  act(() => flushOneFrame())
  expect(rfbs[0].scaleWrites.length).toBe(initialWrites + 3)
  expect(pendingFrames.size).toBe(0)

  act(() => {
    for (const listener of zoomListeners) {
      listener({ level: 2, percent: 150 })
    }
    rfbs[0].emit('disconnect', { clean: false, reason: 'closed' })
  })

  expect(zoomListeners.size).toBe(0)
  expect(pendingFrames.size).toBe(0)

  view.unmount()
})
