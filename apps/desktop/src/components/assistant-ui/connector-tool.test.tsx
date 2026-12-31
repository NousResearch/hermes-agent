import type { ToolCallMessagePartProps } from '@assistant-ui/react'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { atom } from 'nanostores'
import { MemoryRouter, Route, Routes, useLocation } from 'react-router'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { type SessionView, SessionViewProvider } from '@/app/chat/session-view'
import {
  connectionRequestOwnsPart,
  ConnectorOffer,
  ConnectorTool
} from '@/components/assistant-ui/connector-tool'
import { I18nProvider, resolveTranslations } from '@/i18n'
import {
  $connectionRequests,
  type ConnectionRequest,
  type ConnectionTarget,
  setConnectionRequest
} from '@/store/connection-request'
import { $gateway, setPrimaryGateway, setPrimaryGatewayConnectionId } from '@/store/gateway'
import { $notifications } from '@/store/notifications'
import { _resetSessionOwnerHintsForTests, setSessionOwnerHint } from '@/store/session'

// The wording the active shell renders (the redesign by default).
const en = resolveTranslations('en')

const SESSION_ID = 'session-1'
const OWNER = { connectionId: 'connection-1', profile: 'default' }
// A null connection id routes the card's own RPCs through the primary gateway socket.
const PRIMARY_OWNER = { connectionId: null, profile: 'default' }

const GMAIL: ConnectionTarget = {
  action: 'connect',
  connectUrl: 'https://connect.example/gmail',
  connectionId: '',
  detail: '',
  discoveryError: null,
  kind: 'connector',
  instructions: null,
  name: 'gmail',
  requiredEnv: [],
  state: 'pending',
  tools: []
}

const REQUEST: ConnectionRequest = {
  deadlineAt: 1_800_000_000,
  opId: 'operation-1',
  seq: 0,
  toolCallId: 'connector-call-1',
  sessionId: SESSION_ID,
  settled: false,
  settledBy: null,
  targets: [GMAIL]
}

function props(): ToolCallMessagePartProps {
  const args = { action: 'connect', connectors: ['gmail'] }

  return {
    addResult: vi.fn(),
    args,
    argsText: JSON.stringify(args),
    isError: false,
    respondToApproval: vi.fn(),
    result: undefined,
    resume: vi.fn(),
    status: { type: 'running' },
    toolCallId: 'connector-call-1',
    toolName: 'manage_connections',
    type: 'tool-call'
  }
}

function view(sessionId: string): SessionView {
  return {
    $awaitingResponse: atom(false),
    $busy: atom(false),
    $cwd: atom(''),
    $fast: atom(false),
    $lastVisibleIsUser: atom(false),
    $messages: atom([]),
    $messagesEmpty: atom(false),
    $model: atom(''),
    $provider: atom(''),
    $reasoningEffort: atom(''),
    $reasoningEffortPending: atom(false),
    $reasoningEffortWire: atom(''),
    $runtimeId: atom(sessionId),
    $storedId: atom(sessionId),
    $transcriptStoredId: atom(sessionId),
    $turnStartedAt: atom(null),
    kind: 'primary'
  }
}

function renderOffer(request = REQUEST) {
  setConnectionRequest(request)

  return render(
    <I18nProvider configClient={null} initialLocale="en">
      <ConnectorOffer owner={PRIMARY_OWNER} request={request} />
    </I18nProvider>
  )
}

function renderConnector(request = REQUEST) {
  setSessionOwnerHint(SESSION_ID, OWNER)
  setConnectionRequest(request)

  return render(
    <I18nProvider configClient={null} initialLocale="en">
      <SessionViewProvider value={view(SESSION_ID)}>
        <ConnectorTool {...props()} />
      </SessionViewProvider>
    </I18nProvider>
  )
}

afterEach(() => {
  cleanup()
  $connectionRequests.set({})
  $gateway.set(null)
  setPrimaryGateway(null)
  $notifications.set([])
  _resetSessionOwnerHintsForTests({ storage: true })
  vi.useRealTimers()
  vi.clearAllMocks()
})

function Where() {
  const { pathname, search } = useLocation()

  return <output data-testid="where">{`${pathname}${search}`}</output>
}

describe('ConnectorOffer named-account notice', () => {
  it('names the connected account and opens Rename for that account id on the Connectors tab', () => {
    const request = {
      ...REQUEST,
      settled: true,
      targets: [{ ...GMAIL, alias: 'work', connectionId: 'ca_work', state: 'connected' as const }]
    }

    setConnectionRequest(request)
    render(
      <I18nProvider configClient={null} initialLocale="en">
        <MemoryRouter initialEntries={['/chat']}>
          <Routes>
            <Route element={<ConnectorOffer owner={PRIMARY_OWNER} request={request} />} path="/chat" />
            <Route element={<Where />} path="*" />
          </Routes>
        </MemoryRouter>
      </I18nProvider>
    )

    expect(screen.getAllByText(en.connectors.namedAccount('Gmail', 'work'))).toHaveLength(1)

    fireEvent.click(screen.getByRole('button', { name: en.connectors.renameAccount }))

    expect(screen.getByTestId('where').textContent).toBe(
      '/capabilities?tab=connectors&connector=gmail&profile=default&rename=ca_work'
    )
  })
})

describe('ConnectorTool operation card', () => {
  it('opens the stored link from Connect on a waiting row, without an RPC', async () => {
    const request = vi.fn()
    // SAFETY: the store calls only `request`; the rest of the client is never touched in these tests.
    $gateway.set({ request } as never)
    const openExternal = vi.fn()
    // SAFETY: the card reads only `openExternal` from the preload bridge.
    window.hermesDesktop = { openExternal } as never

    renderConnector({ ...REQUEST, targets: [{ ...GMAIL, state: 'initiated' }] })

    const connect = await waitFor(() => screen.getByRole('button', { name: 'Connect' }))
    expect(connect.hasAttribute('disabled')).toBe(false)
    fireEvent.click(connect)

    expect(openExternal).toHaveBeenCalledWith('https://connect.example/gmail')
    expect(request).not.toHaveBeenCalledWith('connectors.connect', expect.anything())
  })

  it('Try again mints a fresh link on the open operation and never opens a browser by itself', async () => {
    const openExternal = vi.fn()
    // SAFETY: the card reads only `openExternal` from the preload bridge.
    window.hermesDesktop = { openExternal } as never

    const request = vi.fn().mockResolvedValue({
      targets: [{ connect_url: 'https://connect.example/gmail-2', name: 'gmail', state: 'initiated' }]
    })

    // SAFETY: the card calls only `request` on the primary socket; nothing else on the client is touched.
    setPrimaryGateway({ request } as never)

    renderOffer({ ...REQUEST, targets: [{ ...GMAIL, connectUrl: null, state: 'failed' }] })
    fireEvent.click(screen.getByRole('button', { name: 'Try again' }))

    await waitFor(() => {
      expect(request).toHaveBeenCalledTimes(1)
    })
    expect(openExternal).not.toHaveBeenCalled()
    expect(request).toHaveBeenCalledWith(
      'connectors.connect',
      { connectors: ['gmail'], owner: { session_id: SESSION_ID, type: 'session' }, reconnect: true },
      expect.any(Number),
      undefined
    )
  })

  it('a refused Try again says so in a toast and leaves the row as it was', async () => {
    const request = vi.fn().mockRejectedValue(new Error('LINK_STILL_VALID'))
    // SAFETY: the card calls only `request` on the primary socket; nothing else on the client is touched.
    setPrimaryGateway({ request } as never)

    renderOffer({ ...REQUEST, targets: [{ ...GMAIL, connectUrl: null, state: 'failed' }] })
    fireEvent.click(screen.getByRole('button', { name: 'Try again' }))

    await waitFor(() => {
      expect($notifications.get().map(({ kind, title }) => ({ kind, title }))).toEqual([
        { kind: 'error', title: 'Could not start authorization for Gmail.' }
      ])
    })
    expect(screen.getByRole('button', { name: 'Try again' }).hasAttribute('disabled')).toBe(false)
    expect(screen.queryByText('LINK_STILL_VALID')).toBeNull()
  })

  it('Not now settles an operation where nothing has resolved yet', async () => {
    const request = vi.fn().mockResolvedValue({ status: 'ok' })
    // SAFETY: the card calls only `request`; the rest of the client is never touched in this test.
    setPrimaryGateway({ request } as never)
    setPrimaryGatewayConnectionId('connection-1')

    renderConnector()

    fireEvent.click(await waitFor(() => screen.getByRole('button', { name: en.connectors.skip })))

    await waitFor(() => {
      expect(request).toHaveBeenCalledWith('connection.respond', {
        op_id: 'operation-1',
        owner: { session_id: SESSION_ID, type: 'session' },
        result: { targets: [{ name: 'gmail', status: 'skipped' }] }
      })
    })
  })

  it('Skip remaining settles only the rest, leaving the confirmed connection in place', async () => {
    const request = vi.fn().mockResolvedValue({ status: 'ok' })
    // SAFETY: the card calls only `request`; the rest of the client is never touched in this test.
    setPrimaryGateway({ request } as never)
    setPrimaryGatewayConnectionId('connection-1')

    renderOffer({
      ...REQUEST,
      targets: [
        { ...GMAIL, state: 'connected' },
        { ...GMAIL, name: 'notion', state: 'pending' }
      ]
    })

    fireEvent.click(await waitFor(() => screen.getByRole('button', { name: en.connectors.skipRemaining })))

    await waitFor(() => {
      expect(request).toHaveBeenCalledWith('connection.respond', {
        op_id: 'operation-1',
        owner: { session_id: SESSION_ID, type: 'session' },
        result: { targets: [{ name: 'notion', status: 'skipped' }] }
      })
    })
    expect(screen.getByText(en.connectors.connected)).toBeTruthy()
  })

  it('keeps every row live while another one connects, and never marks it connected', () => {
    const openExternal = vi.fn()
    // SAFETY: the card reads only `openExternal` from the preload bridge.
    window.hermesDesktop = { openExternal } as never

    renderOffer({
      ...REQUEST,
      targets: [GMAIL, { ...GMAIL, connectUrl: 'https://connect.example/notion', name: 'notion' }]
    })

    const [gmail, notion] = screen.getAllByRole('button', { name: en.connectors.connect })
    fireEvent.click(gmail)

    const status = (button: HTMLElement) => button.closest('[data-connector-row]')?.querySelector('[role="status"]')
    expect(notion.hasAttribute('disabled')).toBe(false)
    expect(status(gmail)?.textContent).toBe(en.connectors.waiting)
    expect(status(notion)?.textContent).toBe(en.connectors.notConnected)
    expect(screen.queryByText(en.connectors.connected)).toBeNull()
  })

  it('leaves the other rows live while one reissues its link', async () => {
    const request = vi.fn().mockReturnValue(new Promise(() => {}))
    // SAFETY: the card calls only `request` on the primary socket; nothing else is touched.
    setPrimaryGateway({ request } as never)

    renderOffer({
      ...REQUEST,
      targets: [
        { ...GMAIL, connectUrl: null, state: 'failed' },
        { ...GMAIL, connectUrl: null, name: 'notion', state: 'failed' }
      ]
    })

    const [first, second] = screen.getAllByRole('button', { name: en.connectors.retry })
    fireEvent.click(first)

    await waitFor(() => expect(first.getAttribute('aria-busy')).toBe('true'))
    expect(second.hasAttribute('disabled')).toBe(false)
  })

  it('offers no resting mark and no type badge on a connector row', () => {
    renderOffer({
      ...REQUEST,
      targets: [GMAIL, { ...GMAIL, name: 'notion' }]
    })

    for (const row of window.document.querySelectorAll('[data-connector-row]')) {
      expect(row.querySelector('[role="status"] svg')).toBeNull()
    }
    expect(screen.queryByText(en.assistant.catalogInstall.kind.plugin)).toBeNull()
    expect(screen.queryByText(en.assistant.catalogInstall.kind.skill)).toBeNull()
  })

  it('says once what Hermes may do with the accounts, with nothing to tick', () => {
    const instructions = 'Hermes can read these accounts and set up triggers on them.'
    const targets = [GMAIL, { ...GMAIL, name: 'notion' }]
    const plain = renderOffer({ ...REQUEST, targets }).container.innerHTML
    cleanup()

    const { container } = renderOffer({ ...REQUEST, targets: targets.map(target => ({ ...target, instructions })) })
    const note = screen.getByText(instructions)
    expect(screen.queryByRole('checkbox')).toBeNull()
    note.remove()
    expect(container.innerHTML).toBe(plain)
  })

  it('never binds to a tool row from a different call, even for the same apps', () => {
    // A second connect for gmail opens a new operation on a new tool_call_id. The old row must stay
    // dead: it is matched by id only, never by connector names.
    expect(
      connectionRequestOwnsPart(props(), { ...REQUEST, opId: 'operation-2', toolCallId: 'connector-call-2' })
    ).toBe(false)
    expect(connectionRequestOwnsPart(props(), REQUEST)).toBe(true)
  })

  it('renders a settled operation as three words and no live controls', () => {
    const instructions = 'Hermes can read these accounts and set up triggers on them.'
    renderOffer({
      ...REQUEST,
      settled: true,
      settledBy: 'deadline',
      targets: [
        { ...GMAIL, instructions, state: 'connected' },
        { ...GMAIL, name: 'notion', state: 'skipped' },
        { ...GMAIL, detail: 'Access denied by user', name: 'linear', state: 'not_connected' }
      ]
    })

    // ScaffoldRow paints every settled tool row as a disabled disclosure button; the contract is
    // that nothing is actionable and nothing explains.
    const buttons = [...window.document.querySelectorAll('[data-connector-offer] button')]

    expect(buttons.every(button => button.hasAttribute('disabled'))).toBe(true)
    expect(screen.queryByRole('button', { name: en.connectors.skip })).toBeNull()
    expect(screen.queryByRole('button', { name: en.connectors.skipRemaining })).toBeNull()
    expect(screen.getByText('Connected')).toBeTruthy()
    expect(screen.getByText('Skipped')).toBeTruthy()
    expect(screen.getByText('Not connected')).toBeTruthy()
    expect(screen.queryByText('Access denied by user')).toBeNull()
    expect(screen.queryByText(instructions)).toBeNull()
  })
})
