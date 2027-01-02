import { act, fireEvent, render } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { DisplayStatus } from './screen-connection'
import type * as ScreenConnection from './screen-connection'
import type { RosterRow } from './types'

const rfb = vi.hoisted(() => ({ missing: false }))

vi.mock('@hermes/plugin-sdk', async () => {
  const { useStore } = await import('@nanostores/react')
  const { onGatewayEvent } = await import('../../contrib/events')

  return {
    Button: ({ children, ...props }: React.ButtonHTMLAttributes<HTMLButtonElement>) => (
      <button {...props}>{children}</button>
    ),
    Codicon: () => null,
    Dialog: ({ children }: { children: ReactNode }) => <>{children}</>,
    DialogContent: ({ children }: { children: ReactNode }) => <>{children}</>,
    DialogTitle: () => null,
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
      attaching: 'Connecting',
      attachTimedOut: 'Did not connect in time',
      reconnect: 'Reconnect',
      start: 'Start screen',
      stoppedTitle: 'Screen is off',
      takeOver: 'Take over',
      title: 'Screen',
      viewerLoadFailed: 'Viewer did not load'
    }
  })
}))
vi.mock('./screen-connection', async importActual => ({
  ...(await importActual<typeof ScreenConnection>()),
  displayRequest: vi.fn()
}))
vi.mock('@novnc/novnc', () => ({
  get default() {
    if (rfb.missing) {
      throw new TypeError('Failed to fetch dynamically imported module: https://agent.example/assets/rfb-1a2b3c.js')
    }

    return class {}
  }
}))

import { displayRequest } from './screen-connection'
import { BotScreenPane } from './screen-pane'
import { $screenState, setScreenStatus } from './screen-state'

const bot: RosterRow = { name: 'default' }

const status: DisplayStatus = {
  profile: 'default',
  profile_key: '/home/hermes/.hermes',
  supported: true,
  installed: true,
  missing: [],
  running: true,
  pid: 42,
  display: ':20',
  socket: null,
  geometry: '1440x900',
  install_command: null,
  lease: { holder: 'agent', viewer_id: null, viewer_hash: null, since: 1, reason: '', epoch: 1 }
}

const observes = () => vi.mocked(displayRequest).mock.calls.filter(([, method]) => method === 'display.observe').length

beforeEach(() => {
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
  $screenState.set({})
  rfb.missing = false
  vi.mocked(displayRequest)
    .mockReset()
    .mockImplementation((_bot, method) =>
      method === 'display.observe' ? new Promise(() => {}) : Promise.resolve(status)
    )
})

afterEach(() => vi.useRealTimers())

it('stops connecting after a while, says so, and Reconnect tries again', async () => {
  const view = render(<BotScreenPane bot={bot} />)
  await act(() => vi.advanceTimersByTimeAsync(1_000))
  expect(view.getByText('Connecting')).toBeTruthy()
  expect(observes()).toBe(1)

  await act(() => vi.advanceTimersByTimeAsync(60_000))
  expect(view.queryByText('Connecting')).toBeNull()
  expect(view.getByText('Did not connect in time')).toBeTruthy()

  fireEvent.click(view.getByText('Reconnect'))
  await act(() => vi.advanceTimersByTimeAsync(1_000))
  expect(view.getByText('Connecting')).toBeTruthy()
  expect(view.queryByText('Did not connect in time')).toBeNull()
  expect(observes()).toBe(2)
})

it('names a viewer file that is gone in words, not by its URL', async () => {
  rfb.missing = true
  const view = render(<BotScreenPane bot={bot} />)
  await act(() => vi.advanceTimersByTimeAsync(1_000))
  expect(view.getByText('Viewer did not load')).toBeTruthy()
  expect(observes()).toBe(0)
})

it('a status check that answers late, or fails, leaves the reason and Reconnect in place', async () => {
  const late: ((value: DisplayStatus) => void)[] = []
  let checks = 0
  vi.mocked(displayRequest).mockImplementation((_bot, method) => {
    if (method === 'display.observe') {
      return Promise.reject(new Error('Observe failed'))
    }

    checks += 1

    // The first answer starts the connection, the second is still on its way when that fails, the rest fail.
    return checks === 1
      ? Promise.resolve(status)
      : checks === 2
        ? new Promise(resolve => late.push(resolve))
        : Promise.reject(new Error('Status failed'))
  })
  const view = render(<BotScreenPane bot={bot} />)
  await act(() => vi.advanceTimersByTimeAsync(1_000))
  expect(checks).toBeGreaterThan(2)
  expect(view.getByText('Observe failed')).toBeTruthy()

  await act(async () => late.forEach(answer => answer(status)))
  expect(view.getByText('Observe failed')).toBeTruthy()
  expect(view.getByText('Reconnect')).toBeTruthy()
})

it('a first check that fails is shown and Reconnect repeats it', async () => {
  vi.mocked(displayRequest).mockRejectedValueOnce(new Error('The machine is not reachable'))
  const view = render(<BotScreenPane bot={bot} />)
  await act(() => vi.advanceTimersByTimeAsync(1_000))
  expect(view.getByText('The machine is not reachable')).toBeTruthy()

  fireEvent.click(view.getByText('Reconnect'))
  await act(() => vi.advanceTimersByTimeAsync(1_000))
  expect(view.queryByText('The machine is not reachable')).toBeNull()
  expect(observes()).toBe(1)
})

it('a screen that stopped while the pane reconnects shows Start, and the pane joins the next one', async () => {
  let running = true
  vi.mocked(displayRequest).mockImplementation((_bot, method) => {
    if (method === 'display.observe') {
      running = false

      return Promise.reject(new Error('this profile\u2019s Bot Desktop is not running; call display.start first'))
    }

    return Promise.resolve({ ...status, running })
  })
  const view = render(<BotScreenPane bot={bot} />)
  await act(() => vi.advanceTimersByTimeAsync(1_000))
  expect(view.getByText('Start screen')).toBeTruthy()
  expect(view.queryByText(/call display.start/)).toBeNull()

  act(() => setScreenStatus(bot, status))
  await act(() => vi.advanceTimersByTimeAsync(1_000))
  expect(observes()).toBe(2)
})
