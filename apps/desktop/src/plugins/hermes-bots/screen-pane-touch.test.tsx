/**
 * The Screen pane on a touch device: a Keyboard button that raises the phone keyboard and types into the
 * remote screen, and a Touchpad toggle. Both appear only while this viewer holds the lease, and only where
 * the device has touch input.
 */

import { fireEvent, render, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { DisplayStatus } from './screen-connection'
import type * as ScreenConnection from './screen-connection'
import type { RosterRow } from './types'

type FakeRfb = {
  canvas: HTMLCanvasElement
  focusOnClick: boolean
  sendKey: ReturnType<typeof vi.fn>
  showDotCursor: boolean
  target: HTMLElement
  viewOnly: boolean
}

const rfbs = vi.hoisted(() => [] as FakeRfb[])

vi.mock('@hermes/plugin-sdk', async () => {
  const { useStore } = await import('@nanostores/react')
  const { onGatewayEvent } = await import('../../contrib/events')

  return {
    Button: ({ children, ...props }: React.ButtonHTMLAttributes<HTMLButtonElement>) => (
      <button {...props}>{children}</button>
    ),
    Codicon: () => null,
    GlyphSpinner: () => null,
    onBrowserZoomSettled: () => () => {},
    Tip: ({ children }: { children: ReactNode }) => <>{children}</>,
    EmptyState: () => null,
    useValue: useStore,
    host: { onEvent: onGatewayEvent, retainProfile: async () => () => {} }
  }
})
vi.mock('./routing', () => {
  const route = { connectionId: 'host-a', mode: 'remote', profile: 'default', targetProfile: 'default' }

  return { botConnectionRoute: () => route, resolveBotConnectionRoute: () => ({ status: 'resolved', route }) }
})
vi.mock('./data', () => ({ botSelectionKey: (bot: RosterRow) => bot.name }))
vi.mock('./i18n', () => ({
  useBots: () => ({
    screen: {
      title: 'Screen',
      youControl: 'You control',
      handBack: 'Hand back',
      takeOver: 'Take over',
      reconnect: 'Reconnect',
      streamLost: 'Stream lost',
      keyboard: 'Keyboard',
      keyboardHint: 'Type on the screen',
      touchpad: 'Touchpad',
      touchpadHint: 'Touchpad mode'
    }
  })
}))
vi.mock('./screen-connection', async importActual => ({
  ...(await importActual<typeof ScreenConnection>()),
  displayRequest: vi.fn(),
  resolveScreenWsUrl: vi.fn(async () => 'ws://localhost/api/display/ws'),
  isEventForBotScreen: () => false
}))
vi.mock('@novnc/novnc', () => ({
  default: class {
    viewOnly = true
    focusOnClick = true
    showDotCursor = false
    sendKey = vi.fn()
    canvas: HTMLCanvasElement
    target: HTMLElement
    constructor(target: HTMLElement) {
      // noVNC renders into a canvas inside the target, the one touchpad input is aimed at.
      this.target = target
      this.canvas = target.ownerDocument.createElement('canvas')
      target.append(this.canvas)
      rfbs.push(this as never)
    }
    addEventListener(type: string, callback: (event: { detail?: unknown }) => void) {
      if (type === 'connect') {
        queueMicrotask(() => callback({}))
      }
    }
    disconnect() {}
    focus() {}
    clipboardPasteFrom() {}
  }
}))

import { displayRequest } from './screen-connection'
import { KEYBOARD_FILLER, XK } from './screen-keyboard'
import { BotScreenPane } from './screen-pane'
import { $screenState } from './screen-state'

const bot: RosterRow = { name: 'default' }

// `viewer_hash` is the first 12 hex of sha256("this-viewer"), which makes this viewer the lease holder.
const status: DisplayStatus = {
  profile: 'default',
  profile_key: '/home/hermes/.hermes',
  supported: true,
  installed: true,
  missing: [],
  running: true,
  pid: 42,
  display: ':20',
  socket: '/tmp/rfb.sock',
  geometry: '1440x900',
  install_command: null,
  lease: { holder: 'human', viewer_id: null, viewer_hash: 'e0f9a555d558', since: 1, reason: '', epoch: 1 }
}

function setTouchPoints(n: number) {
  Object.defineProperty(navigator, 'maxTouchPoints', { configurable: true, value: n })
}

beforeEach(() => {
  $screenState.set({})
  rfbs.length = 0
  localStorage.clear()
  setTouchPoints(5)
  vi.mocked(displayRequest)
    .mockReset()
    .mockResolvedValue({ ...status, ticket: 'test-ticket', viewer_id: 'this-viewer' })
  vi.stubGlobal(
    'WebSocket',
    class {
      binaryType = ''
      addEventListener() {}
      close() {}
    }
  )
})

afterEach(() => {
  vi.unstubAllGlobals()
  setTouchPoints(0)
})

async function held() {
  const view = render(<BotScreenPane bot={bot} />)
  await waitFor(() => expect(rfbs).toHaveLength(1))
  await waitFor(() => expect(rfbs[0].viewOnly).toBe(false))
  await waitFor(() => expect(view.container.querySelector('[data-slot="bot-screen-keyboard"]')).not.toBeNull())

  return view
}

it('types with the phone keyboard into the screen while holding it', async () => {
  const view = await held()
  const input = view.container.querySelector<HTMLTextAreaElement>('[data-slot="bot-screen-keyboard-input"]')!

  fireEvent.click(view.container.querySelector('[data-slot="bot-screen-keyboard"]')!)

  expect(input.ownerDocument.activeElement).toBe(input)
  // A tap on the screen must not move focus to the canvas and close the keyboard.
  expect(rfbs[0].focusOnClick).toBe(false)

  input.value = `${KEYBOARD_FILLER}Ok`
  fireEvent.input(input)
  fireEvent.keyDown(input, { code: 'Enter', key: 'Enter' })

  expect(rfbs[0].sendKey.mock.calls).toEqual([
    [XK.Shift_L, 'ShiftLeft', true],
    [0x4f, null, undefined],
    [XK.Shift_L, 'ShiftLeft', false],
    [0x6b, null, undefined],
    [XK.Return, 'Enter', undefined]
  ])

  input.blur()
  expect(rfbs[0].focusOnClick).toBe(true)
  view.unmount()
})

it('turns touchpad mode on and off, and remembers it on this device', async () => {
  const view = await held()
  const toggle = view.container.querySelector<HTMLButtonElement>('[data-slot="bot-screen-touchpad"]')!
  const stage = rfbs[0].target
  const seen: string[] = []

  for (const type of ['mousedown', 'mouseup']) {
    rfbs[0].canvas.addEventListener(type, () => seen.push(type))
  }

  expect(toggle.getAttribute('aria-pressed')).toBe('false')
  fireEvent.click(toggle)

  await waitFor(() => expect(stage.style.touchAction).toBe('none'))
  expect(toggle.getAttribute('aria-pressed')).toBe('true')
  expect(rfbs[0].focusOnClick).toBe(false)
  expect(rfbs[0].showDotCursor).toBe(true)
  expect(localStorage.getItem('hermes.botScreen.touchpad')).toBe('1')

  fireEvent.touchStart(rfbs[0].canvas, { changedTouches: [{ clientX: 5, clientY: 5, identifier: 1 }] })
  fireEvent.touchEnd(rfbs[0].canvas, { changedTouches: [{ clientX: 5, clientY: 5, identifier: 1 }] })
  expect(seen).toEqual(['mousedown', 'mouseup'])

  fireEvent.click(toggle)
  await waitFor(() => expect(stage.style.touchAction).toBe(''))
  expect(rfbs[0].focusOnClick).toBe(true)
  expect(rfbs[0].showDotCursor).toBe(false)
  expect(localStorage.getItem('hermes.botScreen.touchpad')).toBe('0')
  view.unmount()
})

it('starts in touchpad mode when it was left on', async () => {
  localStorage.setItem('hermes.botScreen.touchpad', '1')
  const view = await held()

  await waitFor(() => expect(rfbs[0].target.style.touchAction).toBe('none'))
  expect(view.container.querySelector('[data-slot="bot-screen-touchpad"]')!.getAttribute('aria-pressed')).toBe('true')
  view.unmount()
})

it('offers neither while only watching', async () => {
  vi.mocked(displayRequest).mockResolvedValue({
    ...status,
    lease: { ...status.lease, viewer_hash: 'someone-else' },
    ticket: 'test-ticket',
    viewer_id: 'this-viewer'
  })
  localStorage.setItem('hermes.botScreen.touchpad', '1')

  const view = render(<BotScreenPane bot={bot} />)
  await waitFor(() => expect(rfbs).toHaveLength(1))
  await waitFor(() => expect(view.getByText('Take over')).toBeTruthy())

  expect(view.container.querySelector('[data-slot="bot-screen-keyboard"]')).toBeNull()
  expect(view.container.querySelector('[data-slot="bot-screen-keyboard-input"]')).toBeNull()
  expect(view.container.querySelector('[data-slot="bot-screen-touchpad"]')).toBeNull()
  expect(rfbs[0].target.style.touchAction).toBe('')
  view.unmount()
})

it('offers neither on a device without touch input', async () => {
  setTouchPoints(0)
  const view = render(<BotScreenPane bot={bot} />)
  await waitFor(() => expect(rfbs).toHaveLength(1))
  await waitFor(() => expect(rfbs[0].viewOnly).toBe(false))

  expect(view.container.querySelector('[data-slot="bot-screen-keyboard"]')).toBeNull()
  expect(view.container.querySelector('[data-slot="bot-screen-touchpad"]')).toBeNull()
  view.unmount()
})
