/**
 * The Screen pane always opens on the stage: the app's own modal dialog over the window, with its bar below the screen
 * and the way out in the corner, whatever the screen's state. Leaving it is the caller's `onExit`.
 */

import { act, fireEvent, render, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { DisplayStatus } from './screen-connection'
import type * as ScreenConnection from './screen-connection'
import type { RosterRow } from './types'

type FakeRfb = { focusOnClick: boolean; target: HTMLElement; viewOnly: boolean }

const rfbs = vi.hoisted(() => [] as FakeRfb[])

vi.mock('@hermes/plugin-sdk', async () => {
  const { useStore } = await import('@nanostores/react')
  const { onGatewayEvent } = await import('../../contrib/events')
  const { Dialog, DialogContent, DialogTitle } = await import('@/components/ui/dialog')

  return {
    Button: ({ children, ...props }: React.ButtonHTMLAttributes<HTMLButtonElement>) => (
      <button {...props}>{children}</button>
    ),
    Codicon: () => null,
    Dialog,
    DialogContent,
    DialogTitle,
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
      exit: 'Exit',
      start: 'Start'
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
    target: HTMLElement
    constructor(target: HTMLElement) {
      this.target = target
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
import { BotScreenPane, screenAspect } from './screen-pane'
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

beforeEach(() => {
  $screenState.set({})
  rfbs.length = 0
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
})

async function held(onExit?: () => void) {
  const view = render(<BotScreenPane bot={bot} onExit={onExit} />)
  await waitFor(() => expect(rfbs).toHaveLength(1))
  await waitFor(() => expect(rfbs[0].viewOnly).toBe(false))
  await waitFor(() => expect(view.getByText('Hand back')).toBeTruthy())

  return view
}

// The dialog portals to <body>, out of the render container.
const inDocument = <T extends HTMLElement>(slot: string) =>
  globalThis.document.querySelector<T>(`[data-slot="${slot}"]`)

function leaseTo(holder: 'agent' | 'human') {
  const lease = {
    holder,
    viewer_id: null,
    viewer_hash: holder === 'human' ? '000000000000' : null,
    since: 2,
    reason: '',
    epoch: 2
  }

  act(() => {
    $screenState.set({ default: { ...$screenState.get().default!, lease, status: { ...status, lease } } })
  })
}

it('opens as the app’s own modal dialog over the window, never a pane in the side panel', async () => {
  const view = await held()
  const pane = inDocument('bot-screen-pane')!

  expect(view.container.contains(pane)).toBe(false)
  expect(view.getByRole('dialog', { name: 'Screen' })).toBe(pane)
  expect(pane.contains(pane.ownerDocument.activeElement)).toBe(true)

  // The frame takes the screen's own shape (1440x900), so its edge and ring meet the picture with no bars.
  const frame = inDocument('bot-screen-stage')!
  expect(frame.style.aspectRatio).toMatch(/^1\.6( \/ 1)?$/)
  expect(frame.dataset.holding).toBe('true')

  // The bar hands back (or takes over) with Reconnect to its right. The way out is on its own, named by its word.
  const buttons = [...inDocument('bot-screen-header')!.querySelectorAll('button')]
  expect(buttons.at(-2)?.textContent?.trim()).toBe('Hand back')
  expect(buttons.at(-1)?.getAttribute('aria-label')).toBe('Reconnect')
  expect(inDocument('bot-screen-exit')!.textContent).toBe('Exit')
  view.unmount()
})

it('exits on Escape, except one typed into the remote screen you control', async () => {
  const onExit = vi.fn()
  const view = await held(onExit)
  const remote = globalThis.document.querySelector<HTMLElement>('[data-remote-screen]')!

  fireEvent.keyDown(remote, { key: 'Escape' })
  expect(onExit).not.toHaveBeenCalled()

  // Only watching, the remote screen takes no keys: Escape there leaves too.
  leaseTo('agent')
  fireEvent.keyDown(remote, { key: 'Escape' })
  expect(onExit).toHaveBeenCalledOnce()
  view.unmount()
})

it('exits on its Exit and on a primary press on the backdrop, never a drag to or from the screen or another button', async () => {
  const onExit = vi.fn()
  const view = await held(onExit)
  const exit = inDocument('bot-screen-exit')!
  const backdrop = exit.nextElementSibling as HTMLElement
  const frame = inDocument('bot-screen-stage')!
  const press = (down: HTMLElement, up: HTMLElement, button = 0) => {
    fireEvent.pointerDown(down, { button, pointerId: 1 })
    fireEvent.pointerUp(up, { button, pointerId: 1 })
  }

  press(frame, backdrop)
  press(backdrop, frame)
  press(backdrop, backdrop, 2)
  expect(onExit).not.toHaveBeenCalled()

  press(backdrop, backdrop)
  expect(onExit).toHaveBeenCalledOnce()
  fireEvent.click(exit)
  expect(onExit).toHaveBeenCalledTimes(2)
  view.unmount()
})

it('shows a stopped screen’s Start on the stage, with the way out, and the screen there once it starts', async () => {
  const stopped = { ...status, running: false }
  vi.mocked(displayRequest).mockImplementation(async (_bot, method) =>
    method === 'display.start'
      ? status
      : method === 'display.status'
        ? stopped
        : { ...status, ticket: 'test-ticket', viewer_id: 'this-viewer' }
  )
  const onExit = vi.fn()
  const view = render(<BotScreenPane bot={bot} onExit={onExit} />)
  await waitFor(() => expect(inDocument('bot-screen-state')).not.toBeNull())
  const pane = inDocument('bot-screen-pane')!

  expect(pane.getAttribute('role')).toBe('dialog')
  fireEvent.click(inDocument('bot-screen-exit')!)
  expect(onExit).toHaveBeenCalledOnce()

  fireEvent.click(view.getByText('Start'))
  await waitFor(() => expect(rfbs).toHaveLength(1))
  expect(inDocument('bot-screen-pane')).toBe(pane)
  expect(inDocument('bot-screen-state')).toBeNull()
  view.unmount()
})

it('stays the same dialog when its screen stops under it', async () => {
  const view = await held()
  const pane = inDocument('bot-screen-pane')!

  act(() => {
    $screenState.set({ default: { ...$screenState.get().default!, status: { ...status, running: false } } })
  })
  await waitFor(() => expect(inDocument('bot-screen-state')).not.toBeNull())
  expect(inDocument('bot-screen-pane')).toBe(pane)
  view.unmount()
})

it('reads the screen’s shape from its size, and falls back to 16:10 until the screen says', () => {
  expect(screenAspect('1440x900')).toBe(1.6)
  expect(screenAspect('1920x1080')).toBeCloseTo(16 / 9)
  expect(screenAspect(null)).toBe(1.6)
  expect(screenAspect('garbage')).toBe(1.6)
  expect(screenAspect('0x900')).toBe(1.6)
})
