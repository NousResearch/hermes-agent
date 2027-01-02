/**
 * The pane paints a cache of backend truth. A start or stop made outside this
 * window (CLI, gateway auto-start, another Desktop) reaches the renderer only
 * as a pushed `display.status` event — a stopped pane with no sibling portal
 * or hero mounted must pick it up itself or it stays "Stopped" forever.
 */

import { act, render, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { DisplayStatus } from './screen-connection'
import type * as ScreenConnection from './screen-connection'
import type { RosterRow } from './types'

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
    host: { onEvent: onGatewayEvent }
  }
})
vi.mock('./routing', () => {
  const route = { connectionId: 'host-a', mode: 'remote', profile: 'ops', targetProfile: 'ops' }

  return { botConnectionRoute: () => route, resolveBotConnectionRoute: () => ({ status: 'resolved', route }) }
})
vi.mock('./data', () => ({ botSelectionKey: (bot: RosterRow) => bot.name }))
vi.mock('./i18n', () => ({
  useBots: () => ({
    screen: {
      title: 'Screen',
      stoppedTitle: 'Stopped',
      stoppedBody: 'Body',
      start: 'Start',
      agentControls: 'Bot controls',
      takeOver: 'Take over',
      reconnect: 'Reconnect',
      streamLost: 'Stream lost'
    }
  })
}))
vi.mock('./screen-connection', async importActual => ({
  // Real predicate (`isEventForBotScreen`): the event must come from the bot's host.
  ...(await importActual<typeof ScreenConnection>()),
  displayRequest: vi.fn(),
  resolveScreenWsUrl: vi.fn(async () => 'ws://localhost/api/display/ws')
}))
vi.mock('@novnc/novnc', () => ({
  default: class {
    addEventListener() {}
    disconnect() {}
    focus() {}
  }
}))
import { emitGatewayEvent } from '../../contrib/events'

import { displayRequest } from './screen-connection'
import { BotScreenPane } from './screen-pane'
import { $screenState, beginScreenStatusRequest, screenStateFor, setScreenStatus } from './screen-state'

const bot: RosterRow = { name: 'ops', sourceScoped: true, connectionId: 'host-a', connectionKind: 'remote' }

const stopped: DisplayStatus = {
  profile: 'ops',
  profile_key: '/home/hermes/.hermes',
  supported: true,
  installed: true,
  missing: [],
  running: false,
  pid: null,
  display: null,
  socket: null,
  geometry: '1440x900',
  install_command: null,
  lease: { holder: 'agent', viewer_id: null, viewer_hash: null, since: 1, reason: '', epoch: 0 }
}

const running: DisplayStatus = { ...stopped, running: true, pid: 42, display: ':20' }

beforeEach(() => {
  $screenState.set({})
  vi.mocked(displayRequest)
    .mockReset()
    .mockImplementation(async (_bot, method) =>
      method === 'display.observe' ? { ...running, ticket: 't', viewer_id: 'v1' } : stopped
    )
  vi.stubGlobal(
    'WebSocket',
    class {
      binaryType = ''
      addEventListener() {}
      close() {}
    }
  )
})

afterEach(() => vi.unstubAllGlobals())

it('a stopped pane learns of an external start from the pushed display.status event and attaches', async () => {
  const view = render(<BotScreenPane bot={bot} />)
  await waitFor(() => expect(view.getByText('Stopped')).toBeTruthy())

  // Another host's event about the same profile path is not ours.
  act(() => emitGatewayEvent({ type: 'display.status', connectionId: 'host-b', profile: 'ops', payload: running }))
  expect(view.getByText('Stopped')).toBeTruthy()

  act(() => emitGatewayEvent({ type: 'display.status', connectionId: 'host-a', profile: 'ops', payload: running }))
  await waitFor(() => expect(vi.mocked(displayRequest)).toHaveBeenCalledWith(bot, 'display.observe', expect.anything()))
  expect(view.queryByText('Stopped')).toBeNull()
  view.unmount()
})

it("a refresh's late -32601 does not void a newer status request's answer", async () => {
  let rejectRefresh: (error: Error) => void = () => undefined
  vi.mocked(displayRequest).mockImplementation(
    (_bot, method) =>
      new Promise((_resolve, reject) => {
        if (method === 'display.status') {
          rejectRefresh = reject
        }
      })
  )

  const view = render(<BotScreenPane bot={bot} />)
  await waitFor(() => expect(vi.mocked(displayRequest)).toHaveBeenCalledWith(bot, 'display.status'))

  // A portal probe starts after the pane's refresh and answers after the refresh's -32601.
  const newer = beginScreenStatusRequest(bot)
  await act(async () => {
    rejectRefresh(Object.assign(new Error('Method not found: display.status'), { code: -32601 }))
    await Promise.resolve()
  })
  act(() => setScreenStatus(bot, stopped, newer))

  const state = screenStateFor($screenState.get(), bot)
  expect(state?.unavailable).toBeFalsy()
  expect(state?.status?.running).toBe(false)
  view.unmount()
})
