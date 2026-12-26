/**
 * The Screen pane on a touch device: a Keyboard button that raises the phone keyboard and types into the
 * remote screen, and a Touchpad toggle. Both appear only while this viewer holds the lease, and only where
 * the device has touch input.
 */

import { act, fireEvent, render, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { DisplayStatus } from './screen-connection'
import type * as ScreenConnection from './screen-connection'
import type { RosterRow } from './types'

type FakeRfb = {
  canvas: HTMLCanvasElement
  cursorCanvas: HTMLCanvasElement
  focusOnClick: boolean
  requestedSizes: Array<{ h: number; w: number }>
  resizeRequests: number
  resizeSession: boolean
  sendKey: ReturnType<typeof vi.fn>
  showDotCursor: boolean
  target: HTMLElement
  viewOnly: boolean
}

const rfbs = vi.hoisted(() => [] as FakeRfb[])
const panesShown = vi.hoisted(() => new Map<string, unknown>())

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
    host: {
      onEvent: onGatewayEvent,
      // As the desktop's $paneVisible(paneId): whether the pane is the active tab of an open zone.
      paneVisibility: (paneId: string) => panesShown.get(paneId),
      retainProfile: async () => () => {}
    }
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
      touchpadHint: 'Touchpad mode',
      fullscreen: 'Full screen',
      exitFullscreen: 'Exit full screen',
      fitResolution: 'Fit resolution',
      fitResolutionHint: 'Fit the desktop to this view'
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
    resizeRequests = 0
    requestedSizes: Array<{ h: number; w: number }> = []
    private fitting = false
    // As noVNC: turning resizeSession on asks for the view's size right away, unless the client is view-only.
    get resizeSession() {
      return this.fitting
    }
    set resizeSession(on: boolean) {
      this.fitting = on

      if (on) {
        this._requestRemoteResize()
      }
    }
    // As noVNC: a resize request asks for _screenSize(), the view in CSS pixels.
    _requestRemoteResize() {
      if (this.fitting && !this.viewOnly) {
        this.resizeRequests += 1
        this.requestedSizes.push(this._screenSize())
      }
    }
    _screenSize() {
      return { h: 720, w: 415 }
    }
    canvas: HTMLCanvasElement
    cursorCanvas: HTMLCanvasElement
    _cursor: { _canvas: HTMLCanvasElement; detach: () => void }
    target: HTMLElement
    constructor(target: HTMLElement) {
      // noVNC renders into a canvas inside the target, the one touchpad input is aimed at.
      this.target = target
      this.canvas = target.ownerDocument.createElement('canvas')
      target.append(this.canvas)
      // As noVNC's Cursor on a touch device: a fixed canvas on the body, removed from the body on detach.
      const doc = target.ownerDocument
      const cursorCanvas = doc.createElement('canvas')
      cursorCanvas.style.position = 'fixed'
      cursorCanvas.style.zIndex = '65535'
      doc.body.appendChild(cursorCanvas)
      this.cursorCanvas = cursorCanvas
      this._cursor = {
        _canvas: cursorCanvas,
        detach() {
          if (doc.contains(cursorCanvas)) {
            doc.body.removeChild(cursorCanvas)
          }
        }
      }
      rfbs.push(this as never)
    }
    addEventListener(type: string, callback: (event: { detail?: unknown }) => void) {
      if (type === 'connect') {
        queueMicrotask(() => callback({}))
      }
    }
    disconnect() {
      this._cursor.detach()
    }
    focus() {}
    clipboardPasteFrom() {}
  }
}))

import { displayRequest } from './screen-connection'
import { KEYBOARD_FILLER, XK } from './screen-keyboard'
import { BotScreenPane } from './screen-pane'
import { $screenState, setScreenLease } from './screen-state'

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

/** A phone or tablet: touch is the primary pointer. */
function touchFirst() {
  vi.stubGlobal('matchMedia', (query: string) => ({
    addEventListener() {},
    matches: query === '(pointer: coarse)',
    media: query,
    removeEventListener() {}
  }))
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

async function held(paneId?: string) {
  const view = render(<BotScreenPane bot={bot} paneId={paneId} />)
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
  localStorage.setItem('hermes.botScreen.touchMode', 'direct')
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
  expect(localStorage.getItem('hermes.botScreen.touchMode')).toBe('touchpad')

  fireEvent.touchStart(rfbs[0].canvas, { changedTouches: [{ clientX: 5, clientY: 5, identifier: 1 }] })
  fireEvent.touchEnd(rfbs[0].canvas, { changedTouches: [{ clientX: 5, clientY: 5, identifier: 1 }] })
  expect(seen).toEqual(['mousedown', 'mouseup'])

  fireEvent.click(toggle)
  await waitFor(() => expect(stage.style.touchAction).toBe(''))
  expect(rfbs[0].focusOnClick).toBe(true)
  // Still driving the pointer: the dot stays for an invisible remote cursor.
  expect(rfbs[0].showDotCursor).toBe(true)
  expect(localStorage.getItem('hermes.botScreen.touchMode')).toBe('direct')
  view.unmount()
})

it('shows a dot for an invisible remote cursor while this viewer drives the pointer, not while watching', async () => {
  const view = await held()
  const host = view.container.querySelector<HTMLElement>('[data-remote-screen]')!
  // While holding, noVNC's cursor is the pointer over the screen.
  expect(host.className).not.toContain('cursor-default')

  // A desktop (a fine pointer, no touchpad mode): noVNC draws the remote cursor in place of this one.
  expect(view.container.querySelector('[data-slot="bot-screen-touchpad"]')!.getAttribute('aria-pressed')).toBe('false')
  await waitFor(() => expect(rfbs[0].showDotCursor).toBe(true))

  act(() => setScreenLease(bot, { ...status.lease!, holder: 'agent', viewer_hash: null }))
  await waitFor(() => expect(rfbs[0].viewOnly).toBe(true))
  expect(rfbs[0].showDotCursor).toBe(false)
  // A watcher keeps its own pointer: TigerVNC sends it an empty cursor, which noVNC would apply as `cursor: none`.
  expect(host.className).toContain('[&_canvas]:cursor-default!')
  view.unmount()
})

it('offers Fit resolution in full screen only while holding', async () => {
  vi.mocked(displayRequest).mockResolvedValue({
    ...status,
    lease: { ...status.lease!, holder: 'agent', viewer_hash: null },
    ticket: 'test-ticket',
    viewer_id: 'this-viewer'
  })
  const view = render(<BotScreenPane bot={bot} />)
  await waitFor(() => expect(rfbs).toHaveLength(1))
  await waitFor(() => expect(view.getByText('Take over')).toBeTruthy())

  fireEvent.click(view.container.querySelector('[data-slot="bot-screen-fullscreen"]')!)
  const bar = await waitFor(() => view.container.querySelector('[data-slot="bot-screen-fullscreen-bar"]')!)
  expect(bar.querySelector('[data-slot="bot-screen-fullscreen-take-over"]')).not.toBeNull()
  expect(bar.querySelector('[data-slot="bot-screen-fullscreen-fit"]')).toBeNull()

  act(() => setScreenLease(bot, status.lease!))
  await waitFor(() => expect(bar.querySelector('[data-slot="bot-screen-fullscreen-fit"]')).not.toBeNull())
  view.unmount()
})

it('starts in touchpad mode when it was left on', async () => {
  localStorage.setItem('hermes.botScreen.touchMode', 'touchpad')
  const view = await held()

  await waitFor(() => expect(rfbs[0].target.style.touchAction).toBe('none'))
  expect(view.container.querySelector('[data-slot="bot-screen-touchpad"]')!.getAttribute('aria-pressed')).toBe('true')
  view.unmount()
})

it('starts in touchpad mode on a phone or tablet, unless direct touch was chosen there', async () => {
  touchFirst()
  const view = await held()

  await waitFor(() => expect(rfbs[0].target.style.touchAction).toBe('none'))
  expect(view.container.querySelector('[data-slot="bot-screen-touchpad"]')!.getAttribute('aria-pressed')).toBe('true')
  view.unmount()

  rfbs.length = 0
  localStorage.setItem('hermes.botScreen.touchMode', 'direct')
  const direct = await held()

  expect(direct.container.querySelector('[data-slot="bot-screen-touchpad"]')!.getAttribute('aria-pressed')).toBe(
    'false'
  )
  expect(rfbs[0].target.style.touchAction).toBe('')
  direct.unmount()
})

it('starts in direct touch on a touch laptop, whose main pointer is its trackpad', async () => {
  vi.stubGlobal('matchMedia', (query: string) => ({ matches: false, media: query }))
  const view = await held()

  expect(view.container.querySelector('[data-slot="bot-screen-touchpad"]')!.getAttribute('aria-pressed')).toBe('false')
  view.unmount()
})

it('keeps right-clicks and touch holds on the screen for the remote desktop', async () => {
  const view = await held()

  // The pane's tab-area menu and the app menu stand back inside a context-gesture owner.
  expect(rfbs[0].target.closest('[data-context-menu-skip]')).toBe(rfbs[0].target)
  view.unmount()
})

it('goes full screen with the phone controls and a way out', async () => {
  // The page's own document object (renderer code never names the global).
  const doc = globalThis.document
  const requested: unknown[] = []
  const proto = HTMLElement.prototype as HTMLElement & { requestFullscreen?: unknown }
  const original = proto.requestFullscreen
  let fullscreenElement: Element | null = null
  Object.defineProperty(doc, 'fullscreenElement', { configurable: true, get: () => fullscreenElement })
  proto.requestFullscreen = function (this: HTMLElement, options?: unknown) {
    requested.push(options)
    fullscreenElement = this

    return Promise.resolve().then(() => void doc.dispatchEvent(new Event('fullscreenchange')))
  }
  const exitFullscreen = vi.fn(async () => {
    fullscreenElement = null
    doc.dispatchEvent(new Event('fullscreenchange'))
  })
  Object.defineProperty(doc, 'exitFullscreen', { configurable: true, value: exitFullscreen })

  try {
    const view = await held()
    const pane = view.container.querySelector<HTMLElement>('[data-slot="bot-screen-pane"]')!

    fireEvent.click(view.container.querySelector('[data-slot="bot-screen-fullscreen"]')!)
    await waitFor(() => expect(pane.hasAttribute('data-fullscreen')).toBe(true))

    expect(requested).toEqual([{ navigationUI: 'hide' }])
    expect(view.container.querySelector<HTMLElement>('[data-slot="bot-screen-header"]')!.hidden).toBe(true)
    const bar = view.container.querySelector('[data-slot="bot-screen-fullscreen-bar"]')!
    expect(bar.querySelector('[data-slot="bot-screen-keyboard"]')).not.toBeNull()
    expect(bar.querySelector('[data-slot="bot-screen-touchpad"]')).not.toBeNull()
    expect(bar.querySelector('[data-slot="bot-screen-fullscreen-hand-back"]')).not.toBeNull()

    // The keyboard still opens from the bar.
    fireEvent.click(bar.querySelector('[data-slot="bot-screen-keyboard"]')!)
    const input = view.container.querySelector<HTMLTextAreaElement>('[data-slot="bot-screen-keyboard-input"]')!
    expect(input.ownerDocument.activeElement).toBe(input)

    // So does Fit resolution, remembered as from the header.
    const fit = bar.querySelector<HTMLButtonElement>('[data-slot="bot-screen-fullscreen-fit"]')!
    expect(fit.getAttribute('aria-pressed')).toBe('false')
    fireEvent.click(fit)
    await waitFor(() => expect(fit.getAttribute('aria-pressed')).toBe('true'))
    expect(localStorage.getItem('hermes.botScreen.fitResolution')).toBe('1')
    await waitFor(() => expect(rfbs[0].resizeSession).toBe(true))

    // The exit button leaves both the pane's full screen and the browser's.
    fireEvent.click(bar.querySelector('[data-slot="bot-screen-exit-fullscreen"]')!)
    await waitFor(() => expect(pane.hasAttribute('data-fullscreen')).toBe(false))
    expect(exitFullscreen).toHaveBeenCalledOnce()
    expect(view.container.querySelector<HTMLElement>('[data-slot="bot-screen-header"]')!.hidden).toBe(false)

    // Leaving the browser's full screen (Escape, the back gesture) leaves the pane's too.
    fireEvent.click(view.container.querySelector('[data-slot="bot-screen-fullscreen"]')!)
    await waitFor(() => expect(fullscreenElement).toBe(pane))
    fullscreenElement = null
    doc.dispatchEvent(new Event('fullscreenchange'))
    await waitFor(() => expect(pane.hasAttribute('data-fullscreen')).toBe(false))
    view.unmount()
  } finally {
    proto.requestFullscreen = original
    Reflect.deleteProperty(doc, 'fullscreenElement')
    Reflect.deleteProperty(doc, 'exitFullscreen')
  }
})

/** A browser that answers a full-screen request only when the test says so: a browser may answer after a
 *  permission prompt, by which time the pane may have left full screen. */
function lateFullscreen() {
  const doc = globalThis.document
  const proto = HTMLElement.prototype as HTMLElement & { requestFullscreen?: unknown }
  const original = proto.requestFullscreen
  let fullscreenElement: Element | null = null
  const answers: Array<{ grant: () => void; refuse: () => void }> = []
  Object.defineProperty(doc, 'fullscreenElement', { configurable: true, get: () => fullscreenElement })
  proto.requestFullscreen = function (this: HTMLElement) {
    return new Promise<void>((resolve, reject) => {
      answers.push({
        grant: () => {
          fullscreenElement = this
          doc.dispatchEvent(new Event('fullscreenchange'))
          resolve()
        },
        refuse: () => reject(new TypeError('Permissions check failed'))
      })
    })
  }
  const exitFullscreen = vi.fn(async () => {
    fullscreenElement = null
    doc.dispatchEvent(new Event('fullscreenchange'))
  })
  Object.defineProperty(doc, 'exitFullscreen', { configurable: true, value: exitFullscreen })

  return {
    answers,
    exitFullscreen,
    fullscreenElement: () => fullscreenElement,
    restore: () => {
      proto.requestFullscreen = original
      Reflect.deleteProperty(doc, 'fullscreenElement')
      Reflect.deleteProperty(doc, 'exitFullscreen')
    }
  }
}

it('gives the browser full screen back when it is granted only after the pane left full screen', async () => {
  const browser = lateFullscreen()

  try {
    const view = await held()
    const pane = view.container.querySelector<HTMLElement>('[data-slot="bot-screen-pane"]')!

    fireEvent.click(view.container.querySelector('[data-slot="bot-screen-fullscreen"]')!)
    await waitFor(() => expect(pane.hasAttribute('data-fullscreen')).toBe(true))
    fireEvent.click(view.container.querySelector('[data-slot="bot-screen-exit-fullscreen"]')!)
    await waitFor(() => expect(pane.hasAttribute('data-fullscreen')).toBe(false))
    expect(browser.exitFullscreen).not.toHaveBeenCalled()

    await act(async () => browser.answers[0].grant())

    await waitFor(() => expect(browser.exitFullscreen).toHaveBeenCalledOnce())
    expect(browser.fullscreenElement()).toBeNull()
    expect(pane.hasAttribute('data-fullscreen')).toBe(false)
    view.unmount()
  } finally {
    browser.restore()
  }
})

it('lifts the pane into the top layer for a refused full screen only while it is still wanted', async () => {
  const browser = lateFullscreen()
  const proto = HTMLElement.prototype as HTMLElement & { hidePopover?: unknown; showPopover?: unknown }
  const { hidePopover, showPopover } = proto
  const matches = Element.prototype.matches
  const shown = vi.fn()
  proto.showPopover = shown
  proto.hidePopover = vi.fn()
  // No popover is open in jsdom, which cannot evaluate :popover-open.
  const popoverClosed = vi.spyOn(Element.prototype, 'matches').mockImplementation(function (
    this: Element,
    selectors: string
  ) {
    return selectors === ':popover-open' ? false : matches.call(this, selectors)
  })

  try {
    const view = await held()
    const pane = view.container.querySelector<HTMLElement>('[data-slot="bot-screen-pane"]')!
    const enter = () => fireEvent.click(view.container.querySelector('[data-slot="bot-screen-fullscreen"]')!)
    const exit = () => fireEvent.click(view.container.querySelector('[data-slot="bot-screen-exit-fullscreen"]')!)

    // Refused after the pane already left full screen: nothing is lifted over the window.
    enter()
    await waitFor(() => expect(pane.hasAttribute('data-fullscreen')).toBe(true))
    exit()
    await waitFor(() => expect(pane.hasAttribute('data-fullscreen')).toBe(false))
    await act(async () => browser.answers[0].refuse())
    expect(shown).not.toHaveBeenCalled()
    expect(pane.hasAttribute('popover')).toBe(false)

    // Refused while still wanted (as iPhone Safari does): the top layer covers the window instead.
    enter()
    await waitFor(() => expect(pane.hasAttribute('data-fullscreen')).toBe(true))
    await act(async () => browser.answers[1].refuse())
    expect(shown).toHaveBeenCalledOnce()
    expect(pane.getAttribute('popover')).toBe('manual')
    exit()
    await waitFor(() => expect(pane.hasAttribute('popover')).toBe(false))
    view.unmount()
  } finally {
    proto.showPopover = showPopover
    proto.hidePopover = hidePopover
    popoverClosed.mockRestore()
    browser.restore()
  }
})

it('covers the window where the browser cannot go full screen', async () => {
  const view = await held()
  const pane = view.container.querySelector<HTMLElement>('[data-slot="bot-screen-pane"]')!

  fireEvent.click(view.container.querySelector('[data-slot="bot-screen-fullscreen"]')!)
  await waitFor(() => expect(pane.hasAttribute('data-fullscreen')).toBe(true))
  expect(pane.className).toContain('fixed')
  expect(view.container.querySelector('[data-slot="bot-screen-exit-fullscreen"]')).not.toBeNull()

  fireEvent.click(view.container.querySelector('[data-slot="bot-screen-exit-fullscreen"]')!)
  await waitFor(() => expect(pane.hasAttribute('data-fullscreen')).toBe(false))
  expect(pane.hasAttribute('popover')).toBe(false)
  view.unmount()
})

it('offers neither while only watching', async () => {
  vi.mocked(displayRequest).mockResolvedValue({
    ...status,
    lease: { ...status.lease, viewer_hash: 'someone-else' },
    ticket: 'test-ticket',
    viewer_id: 'this-viewer'
  })
  localStorage.setItem('hermes.botScreen.touchMode', 'touchpad')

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

it('fits the remote desktop to a phone while holding it, until fitting is turned off there', async () => {
  touchFirst()
  const view = await held()
  const fit = view.container.querySelector('[data-slot="bot-screen-fit"]')!

  await waitFor(() => expect(rfbs[0].resizeSession).toBe(true))
  // The request went out once control was lifted, not while the client was still view-only.
  expect(rfbs[0].resizeRequests).toBeGreaterThan(0)
  expect(fit.getAttribute('aria-pressed')).toBe('true')

  fireEvent.click(fit)
  await waitFor(() => expect(rfbs[0].resizeSession).toBe(false))
  expect(fit.getAttribute('aria-pressed')).toBe('false')
  expect(localStorage.getItem('hermes.botScreen.fitResolution')).toBe('0')
  view.unmount()
})

it('keeps the remote size on a desktop unless fitting was chosen there, and never fits while only watching', async () => {
  const view = await held()

  expect(rfbs[0].resizeSession).toBe(false)
  expect(view.container.querySelector('[data-slot="bot-screen-fit"]')!.getAttribute('aria-pressed')).toBe('false')
  view.unmount()

  rfbs.length = 0
  localStorage.setItem('hermes.botScreen.fitResolution', '1')
  const chosen = await held()

  await waitFor(() => expect(rfbs[0].resizeSession).toBe(true))
  chosen.unmount()

  rfbs.length = 0
  vi.mocked(displayRequest).mockResolvedValue({
    ...status,
    lease: { ...status.lease, viewer_hash: 'someone-else' },
    ticket: 'test-ticket',
    viewer_id: 'this-viewer'
  })
  const watching = render(<BotScreenPane bot={bot} />)
  await waitFor(() => expect(rfbs).toHaveLength(1))
  await waitFor(() => expect(watching.getByText('Take over')).toBeTruthy())

  expect(rfbs[0].resizeSession).toBe(false)
  expect(watching.container.querySelector('[data-slot="bot-screen-fit"]')).toBeNull()
  watching.unmount()
})

it("asks for this view's size once a takeover from watching has lifted view-only", async () => {
  touchFirst()
  vi.mocked(displayRequest).mockResolvedValue({
    ...status,
    lease: { ...status.lease, holder: 'agent', viewer_hash: null },
    ticket: 'test-ticket',
    viewer_id: 'this-viewer'
  })
  const view = render(<BotScreenPane bot={bot} />)
  await waitFor(() => expect(rfbs).toHaveLength(1))
  await waitFor(() => expect(view.getByText('Take over')).toBeTruthy())
  expect(rfbs[0].resizeRequests).toBe(0)

  // The gateway grants the lease to this viewer while the stream is live: view-only and fitting change together.
  setScreenLease(bot, status.lease!)
  await waitFor(() => expect(rfbs[0].viewOnly).toBe(false))
  await waitFor(() => expect(rfbs[0].resizeRequests).toBeGreaterThan(0))
  view.unmount()
})

it('names the size the stream shows, which Fit resolution changes, over the one the screen started at', async () => {
  const view = await held()
  const meta = () => view.container.querySelector('[data-slot="bot-screen-meta"]')?.textContent ?? ''

  rfbs[0].canvas.width = 1600
  rfbs[0].canvas.height = 900
  await waitFor(() => expect(meta()).toContain('1600x900'))
  rfbs[0].canvas.width = 412
  rfbs[0].canvas.height = 846
  await waitFor(() => expect(meta()).toContain('412x846'))
  view.unmount()
})

it('asks for the view’s shape at the screen’s own size on a phone, as Selkies does, not one pixel per point', async () => {
  touchFirst()
  vi.stubGlobal('devicePixelRatio', 3)
  const view = await held()

  // The 415x720 view on a 1440x900 screen: 900 high, 1.25 desktop pixels per CSS pixel.
  await waitFor(() => expect(rfbs[0].requestedSizes.at(-1)).toEqual({ h: 900, w: 519 }))
  view.unmount()
})

it('asks no size while Fit resolution is off', async () => {
  const view = await held()

  await waitFor(() => expect(rfbs[0].viewOnly).toBe(false))
  expect(rfbs[0].resizeSession).toBe(false)
  expect(rfbs[0].requestedSizes).toEqual([])
  view.unmount()
})

it('keeps noVNC’s touch cursor to the pane: hidden while its tab is in the background, touched elsewhere or out of view', async () => {
  const { atom } = await import('nanostores')
  const shown = atom(true)
  panesShown.set('screen-pane', shown)
  let observed: ((entries: Array<{ isIntersecting: boolean }>) => void) | null = null
  vi.stubGlobal(
    'IntersectionObserver',
    class {
      constructor(callback: (entries: Array<{ isIntersecting: boolean }>) => void) {
        observed = callback
      }
      observe() {}
      disconnect() {}
    }
  )
  const view = await held('screen-pane')
  const pane = view.container.querySelector<HTMLElement>('[data-slot="bot-screen-pane"]')!
  const cursor = rfbs[0].cursorCanvas
  const elsewhere = globalThis.document.createElement('button')
  globalThis.document.body.append(elsewhere)

  try {
    await waitFor(() => expect(observed).not.toBeNull())
    expect(cursor.style.display).toBe('')

    // Another tab in front (the chat, from the tab list): the Screen stays mounted, stream and all, but its cursor
    // must not stay drawn over the chat. Back in front, it shows where it was.
    act(() => shown.set(false))
    expect(cursor.style.display).toBe('none')
    act(() => shown.set(true))
    expect(cursor.style.display).toBe('')

    // A touch outside the pane (a sheet over it, say) hides it; the next one on the pane shows it.
    fireEvent.pointerDown(elsewhere)
    expect(cursor.style.display).toBe('none')
    fireEvent.pointerDown(rfbs[0].canvas)
    expect(cursor.style.display).toBe('')
    fireEvent.pointerDown(elsewhere)
    // A mouse coming back over the pane (a touch-screen laptop) brings it back too; passing over elsewhere does not.
    fireEvent.pointerOver(elsewhere)
    expect(cursor.style.display).toBe('none')
    fireEvent.pointerOver(pane)
    expect(cursor.style.display).toBe('')

    // The pane out of view without a touch hides it too, until it is back in view.
    act(() => observed!([{ isIntersecting: false }]))
    expect(cursor.style.display).toBe('none')
    act(() => observed!([{ isIntersecting: true }]))
    expect(cursor.style.display).toBe('')

    // Only watching, a touch or a pointer drives nothing, so no cursor follows it (the server draws the real one
    // into the picture). Holding again, it shows.
    act(() => setScreenLease(bot, { ...status.lease!, holder: 'agent', viewer_hash: null }))
    await waitFor(() => expect(rfbs[0].viewOnly).toBe(true))
    expect(cursor.style.display).toBe('none')
    act(() => setScreenLease(bot, status.lease!))
    await waitFor(() => expect(rfbs[0].viewOnly).toBe(false))
    expect(cursor.style.display).toBe('')
  } finally {
    elsewhere.remove()
    view.unmount()
    panesShown.clear()
  }

  // The stream's end takes the cursor off the page as before.
  expect(cursor.isConnected).toBe(false)
})

it('draws noVNC’s touch cursor inside the pane in full screen, and lets it go even from there', async () => {
  const view = await held()
  const pane = view.container.querySelector<HTMLElement>('[data-slot="bot-screen-pane"]')!
  const cursor = rfbs[0].cursorCanvas
  const body = globalThis.document.body

  fireEvent.click(view.container.querySelector('[data-slot="bot-screen-fullscreen"]')!)
  await waitFor(() => expect(cursor.parentNode).toBe(pane))

  fireEvent.click(view.container.querySelector('[data-slot="bot-screen-exit-fullscreen"]')!)
  await waitFor(() => expect(cursor.parentNode).toBe(body))

  // Closing the pane in full screen: noVNC's detach finds the cursor wherever it is.
  fireEvent.click(view.container.querySelector('[data-slot="bot-screen-fullscreen"]')!)
  await waitFor(() => expect(cursor.parentNode).toBe(pane))
  expect(() => view.unmount()).not.toThrow()
  expect(cursor.isConnected).toBe(false)
})
