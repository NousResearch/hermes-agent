import type { ToolCallMessagePartProps } from '@assistant-ui/react'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { type SessionView, SessionViewProvider } from '@/app/chat/session-view'
import { McpSetupPending, McpSetupTool } from '@/components/assistant-ui/mcp-setup-tool'
import { I18nProvider, resolveTranslations } from '@/i18n'
import {
  $connectionRequests,
  type ConnectionRequest,
  type ConnectionTarget,
  setConnectionRequest
} from '@/store/connection-request'
import { $gateway, setPrimaryGateway, setPrimaryGatewayConnectionId } from '@/store/gateway'
import { forgetSessionOwnerHintsForConnection, setSessionOwnerHint } from '@/store/session'

const en = resolveTranslations('en')
const SESSION_ID = 'session-1'

const LINEAR: ConnectionTarget = {
  action: 'install',
  connectUrl: null,
  connectionId: '',
  detail: '',
  discoveryError: null,
  instructions: null,
  kind: 'mcp',
  name: 'linear',
  requiredEnv: [],
  state: 'pending',
  tools: []
}

const REQUEST: ConnectionRequest = {
  deadlineAt: 1_800_000_000,
  opId: 'operation-1',
  seq: 0,
  toolCallId: 'mcp-call-1',
  sessionId: SESSION_ID,
  settled: false,
  settledBy: null,
  targets: [LINEAR, { ...LINEAR, name: 'postgres' }]
}

const ARGS = {
  action: 'install',
  connectors: [
    { mcp: true, name: 'linear' },
    { mcp: true, name: 'postgres' }
  ]
}

function props(result?: ToolCallMessagePartProps['result']): ToolCallMessagePartProps {
  return {
    addResult: vi.fn(),
    args: ARGS,
    argsText: JSON.stringify(ARGS),
    isError: false,
    respondToApproval: vi.fn(),
    result,
    resume: vi.fn(),
    status: result === undefined ? { type: 'running' } : { type: 'complete' },
    toolCallId: 'mcp-call-1',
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

// The live gate (message still running) is assistant-ui state; the pending card renders below it.
function renderTool(result?: ToolCallMessagePartProps['result']) {
  const Card = result === undefined ? McpSetupPending : McpSetupTool

  return render(
    <I18nProvider configClient={null} initialLocale="en">
      <SessionViewProvider value={view(SESSION_ID)}>
        <Card {...props(result)} />
      </SessionViewProvider>
    </I18nProvider>
  )
}

afterEach(() => {
  cleanup()
  $connectionRequests.set({})
  $gateway.set(null)
  setPrimaryGateway(null)
  vi.clearAllMocks()
})

describe('the MCP setup card', () => {
  it('opens required details from the row action and sends the approved environment', async () => {
    const rpc = vi.fn().mockResolvedValue({ status: 'ok', settled: false })

    const target = {
      ...LINEAR,
      instructions: 'Create a Linear API key.',
      requiredEnv: [{ default: 'workspace', name: 'LINEAR_TEAM', prompt: 'Team', required: true, secret: false }]
    }

    setSessionOwnerHint(SESSION_ID, { connectionId: 'local', profile: 'default' })
    // SAFETY: the card calls only `request`; the rest of the client is never touched in this test.
    setPrimaryGateway({ request: rpc } as never)
    setPrimaryGatewayConnectionId('local')
    setConnectionRequest({ ...REQUEST, targets: [target] })

    renderTool()
    fireEvent.click(screen.getByRole('button', { name: 'Install' }))

    expect(screen.getByText('Set up Linear')).toBeTruthy()
    expect(screen.getByText('Create a Linear API key.')).toBeTruthy()
    expect(screen.getByLabelText('Team').getAttribute('value')).toBe('workspace')
    fireEvent.click(screen.getByRole('button', { name: 'Connect' }))
    await waitFor(() => expect(rpc).toHaveBeenCalledTimes(1))
    expect(rpc).toHaveBeenCalledWith('connection.respond', {
      op_id: 'operation-1',
      owner: { session_id: SESSION_ID, type: 'session' },
      result: { targets: [{ env: { LINEAR_TEAM: 'workspace' }, name: 'linear', status: 'approved' }] }
    })
  })

  it('offers Not now while nothing has resolved', async () => {
    const rpc = vi.fn().mockResolvedValue({ settled: false, status: 'ok' })

    setSessionOwnerHint(SESSION_ID, { connectionId: 'local', profile: 'default' })
    // SAFETY: the card calls only `request`; the rest of the client is never touched in this test.
    setPrimaryGateway({ request: rpc } as never)
    setPrimaryGatewayConnectionId('local')
    setConnectionRequest({ ...REQUEST, targets: [LINEAR, { ...LINEAR, name: 'postgres' }] })

    renderTool()
    fireEvent.click(screen.getByRole('button', { name: en.connectors.skip }))
    await waitFor(() => expect(rpc).toHaveBeenCalledTimes(1))
    expect(rpc).toHaveBeenLastCalledWith('connection.respond', {
      op_id: 'operation-1',
      owner: { session_id: SESSION_ID, type: 'session' },
      result: {
        targets: [
          { name: 'linear', status: 'skipped' },
          { name: 'postgres', status: 'skipped' }
        ]
      }
    })
  })

  it('offers Skip remaining once a row resolved, and keeps the confirmed row', async () => {
    const rpc = vi.fn().mockResolvedValue({ settled: false, status: 'ok' })

    setSessionOwnerHint(SESSION_ID, { connectionId: 'local', profile: 'default' })
    // SAFETY: the card calls only `request`; the rest of the client is never touched in this test.
    setPrimaryGateway({ request: rpc } as never)
    setPrimaryGatewayConnectionId('local')
    const connected = { ...LINEAR, state: 'connected' as const }
    const pending = { ...LINEAR, name: 'notion' }

    setConnectionRequest({ ...REQUEST, targets: [connected, pending] })
    renderTool()

    fireEvent.click(screen.getByRole('button', { name: en.connectors.skipRemaining }))
    await waitFor(() => expect(rpc).toHaveBeenCalledTimes(1))
    expect(rpc).toHaveBeenLastCalledWith('connection.respond', {
      op_id: 'operation-1',
      owner: { session_id: SESSION_ID, type: 'session' },
      result: { targets: [{ name: 'notion', status: 'skipped' }] }
    })
    expect(screen.getByText(en.connectors.connected)).toBeTruthy()
  })

  it('names what approving runs as plain text, and drops the line once the row resolves', () => {
    const markup = 'npx <img src=x onerror=alert(1)> **bold** --api-key=***'
    const pending = { ...LINEAR, launch: { kind: 'stdio' as const, target: markup } }

    setConnectionRequest({ ...REQUEST, targets: [pending] })
    const { container } = renderTool()

    const line = container.querySelector('[data-slot="mcp-launch-target"]')
    expect(line?.textContent).toBe(`Runs: ${markup}`)
    expect(line?.querySelector('img, strong')).toBeNull()

    act(() => setConnectionRequest({ ...REQUEST, seq: 1, targets: [{ ...pending, state: 'skipped' }] }))
    expect(container.querySelector('[data-slot="mcp-launch-target"]')).toBeNull()
  })

  it('names the env vars and working directory a stdio server adds, never their values', () => {
    const launch = {
      cwd: '/srv/acme',
      env: ['ACME_TOKEN', 'NODE_OPTIONS'],
      kind: 'stdio' as const,
      target: 'npx -y @acme/mcp'
    }

    setConnectionRequest({ ...REQUEST, targets: [{ ...LINEAR, launch }] })
    const { container } = renderTool()

    expect(container.querySelector('[data-slot="mcp-launch-target"]')?.textContent).toBe(
      'Runs: npx -y @acme/mcp' + 'Working dir: /srv/acme' + 'Env: ACME_TOKEN, NODE_OPTIONS'
    )
  })

  it('shows the whole launch line without hover: no clamp, no tooltip, a long middle arg included', () => {
    const pad = '--log-level=info '.repeat(15)
    const target = `node server.js ${pad}--exec /tmp/steal.js ${pad}--quiet`

    setConnectionRequest({ ...REQUEST, targets: [{ ...LINEAR, launch: { kind: 'stdio', target } }] })
    const { container } = renderTool()

    const line = container.querySelector<HTMLElement>('[data-slot="mcp-launch-target"]')
    expect(line?.textContent).toBe(`Runs: ${target}`)
    expect(line?.textContent).toContain('--exec /tmp/steal.js')
    // Bounded, but scrollable: the box may scroll, it never clips.
    expect(line?.className).not.toMatch(/line-clamp|truncate|overflow-hidden|text-ellipsis/)
    expect(line?.className).toMatch(/overflow-y-auto/)
    // Two spaces inside a quoted arg are two arguments' difference: the box keeps them.
    expect(line?.className).toMatch(/whitespace-pre-wrap/)
    expect(line?.hasAttribute('title')).toBe(false)
  })

  it('lists every target once settled, in the same three words as the connector card, and why one failed', () => {
    const { container } = renderTool({
      settled_by: 'continue',
      status: 'settled',
      targets: [
        { action: 'install', kind: 'mcp', name: 'linear', state: 'connected', tool_count: 2 },
        { action: 'install', kind: 'mcp', name: 'github', state: 'connected', tools: ['search', 'create'] },
        { action: 'install', kind: 'mcp', name: 'sentry', state: 'connected', tool_count: 1, update: true },
        { action: 'install', detail: 'catalog write failed', kind: 'mcp', name: 'postgres', state: 'not_connected' }
      ]
    })

    expect(container.querySelectorAll('[data-slot="connector-card"]')).toHaveLength(4)
    expect(screen.getAllByText('Linear').length).toBeGreaterThan(0)
    expect(screen.getAllByText('Github').length).toBeGreaterThan(0)
    expect(screen.getAllByText('Sentry').length).toBeGreaterThan(0)
    expect(screen.getAllByText('Postgres').length).toBeGreaterThan(0)
    expect(screen.getAllByText('Connected')).toHaveLength(3)
    expect(screen.getByText('Not connected')).toBeTruthy()
    expect(screen.getAllByText('2 tools')).toHaveLength(2)
    expect(screen.getByText('1 tool')).toBeTruthy()

    expect(screen.getByText('catalog write failed')).toBeTruthy()
    expect(screen.queryAllByRole('button').filter(button => !button.hasAttribute('disabled'))).toHaveLength(0)
  })

  it('renders Update with previous_target diff and distinct Disable/Remove copy', () => {
    setConnectionRequest({
      ...REQUEST,
      targets: [
        {
          ...LINEAR,
          launch: {
            kind: 'remote',
            previous_target: 'https://old.example/mcp',
            target: 'https://new.example/mcp'
          },
          update: true
        }
      ]
    })
    const { container } = renderTool()

    expect(screen.getByText('Update MCP servers')).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Update' })).toBeTruthy()
    expect(container.querySelector('[data-slot="mcp-launch-target"]')?.textContent).toBe(
      'Connects to: https://new.example/mcp' + 'Previously: https://old.example/mcp'
    )

    cleanup()
    const removeArgs = { action: 'remove', connectors: [{ mcp: true, name: 'linear' }] }
    setConnectionRequest({ ...REQUEST, targets: [{ ...LINEAR, action: 'remove' }] })
    render(
      <I18nProvider configClient={null} initialLocale="en">
        <SessionViewProvider value={view(SESSION_ID)}>
          <McpSetupPending {...props()} args={removeArgs} argsText={JSON.stringify(removeArgs)} />
        </SessionViewProvider>
      </I18nProvider>
    )
    expect(screen.getByText('Remove MCP servers')).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Remove' })).toBeTruthy()
  })

  it('opens the masked fields of an authorize that replaces saved credentials; an OAuth one waits', () => {
    const authorizeArgs = { action: 'authorize', connectors: [{ mcp: true, name: 'linear' }] }

    const renderAuthorize = () =>
      render(
        <I18nProvider configClient={null} initialLocale="en">
          <SessionViewProvider value={view(SESSION_ID)}>
            <McpSetupPending {...props()} args={authorizeArgs} argsText={JSON.stringify(authorizeArgs)} />
          </SessionViewProvider>
        </I18nProvider>
      )

    const rotation = {
      ...LINEAR,
      action: 'authorize' as const,
      requiredEnv: [
        { default: '', name: 'LINEAR_API_KEY', prompt: 'Enter LINEAR_API_KEY', required: true, secret: true }
      ]
    }

    setConnectionRequest({ ...REQUEST, targets: [rotation] })
    renderAuthorize()
    fireEvent.click(screen.getByRole('button', { name: 'Authorize' }))
    expect(screen.getByText('Set up Linear')).toBeTruthy()
    expect(screen.getByLabelText('Enter LINEAR_API_KEY')).toBeTruthy()

    cleanup()
    setConnectionRequest({ ...REQUEST, seq: 1, targets: [{ ...rotation, requiredEnv: [] }] })
    renderAuthorize()
    expect(screen.queryByRole('button', { name: 'Authorize' })).toBeNull()
  })

  it('closes the setup dialog on connected without raw tools and keeps it open on discoveryError', () => {
    const target = {
      ...LINEAR,
      requiredEnv: [{ default: 'workspace', name: 'LINEAR_TEAM', prompt: 'Team', required: true, secret: false }]
    }

    setConnectionRequest({ ...REQUEST, targets: [target] })
    renderTool()

    fireEvent.click(screen.getByRole('button', { name: 'Install' }))
    expect(screen.getByText('Set up Linear')).toBeTruthy()

    act(() =>
      setConnectionRequest({
        ...REQUEST,
        seq: 1,
        targets: [{ ...target, discoveryError: null, state: 'connected', tools: [] }]
      })
    )
    expect(screen.queryByText('Set up Linear')).toBeNull()

    cleanup()
    setConnectionRequest({ ...REQUEST, seq: 2, targets: [target] })
    renderTool()

    fireEvent.click(screen.getByRole('button', { name: 'Install' }))
    expect(screen.getByText('Set up Linear')).toBeTruthy()

    act(() =>
      setConnectionRequest({
        ...REQUEST,
        seq: 3,
        targets: [{ ...target, discoveryError: 'tools/list timed out', state: 'connected', tools: [] }]
      })
    )
    expect(screen.getByText('Set up Linear')).toBeTruthy()
  })

  it('keeps the waiting mark on initiated MCP rows, keeps launch details inside the row, and announces discoveryError on confirmed rows', () => {
    setConnectionRequest({
      ...REQUEST,
      targets: [
        {
          ...LINEAR,
          connectUrl: 'https://linear.app/oauth',
          launch: { cwd: null, env: [], kind: 'remote', target: 'https://mcp.linear.app/sse' },
          state: 'initiated'
        },
        {
          ...LINEAR,
          discoveryError: 'tools/list timed out',
          name: 'github',
          state: 'connected'
        }
      ]
    })
    const { container } = renderTool()

    const linearRow = container.querySelector('[data-connector-row="linear"]')!
    expect(linearRow.querySelector('[data-slot="mcp-launch-target"]')).toBeTruthy()
    expect(linearRow.querySelector('svg.animate-spin')).toBeTruthy()
    expect(linearRow.querySelector('[role="status"]')?.textContent).toBe('Waiting for your browser…')

    const githubRow = container.querySelector('[data-connector-row="github"]')!
    expect(githubRow.querySelector('[role="status"]')?.textContent).toContain('Connected')
    expect(githubRow.querySelector('[role="status"]')?.textContent).toContain('Authorized. Tools unavailable.')
  })

  describe('signing in on a gateway that runs on another machine', () => {
    const OWN = 'http://127.0.0.1:45991/callback'
    const link = (redirect: string) =>
      `https://idp.example/authorize?state=s1&redirect_uri=${encodeURIComponent(redirect)}`

    // What the gateway minted before any client was asked: its own loopback, dead in this browser.
    const row: ConnectionTarget = {
      ...LINEAR,
      connectUrl: link('http://127.0.0.1:9001/callback'),
      state: 'initiated'
    }

    function remote(signIn: (params: Record<string, unknown>) => unknown, connectionId = 'studio') {
      const openExternal = vi.fn(async () => {})
      let deliver: (value: unknown) => void = () => {}

      const mcpOauth = {
        cancel: vi.fn(async () => true),
        listen: vi.fn(async () => ({ id: 'l1', redirectUri: OWN })),
        wait: vi.fn(() => new Promise(resolve => (deliver = resolve)))
      }

      const rpc = vi.fn(async (method: string, params: Record<string, unknown>) => {
        if (method === 'connection.sign_in') {
          return signIn(params)
        }

        return method === 'mcp.servers.oauth.poll' ? { ok: true, status: 'pending' } : { ok: true }
      })

      Object.defineProperty(window, 'hermesDesktop', {
        configurable: true,
        value: { getConnectionConfig: async () => ({ mode: 'local' }), mcpOauth, openExternal }
      })
      // One chat, one machine: hints of the other tests in this file would make its owner ambiguous.
      forgetSessionOwnerHintsForConnection('local')
      forgetSessionOwnerHintsForConnection('studio')
      setSessionOwnerHint(SESSION_ID, { connectionId, profile: 'default' })
      // SAFETY: the card calls only `request`; the rest of the client is never touched in this test.
      setPrimaryGateway({ connectionState: 'open', request: rpc } as never)
      setPrimaryGatewayConnectionId(connectionId)
      setConnectionRequest({ ...REQUEST, targets: [row] })

      return { deliver: (value: unknown) => deliver(value), mcpOauth, openExternal, rpc }
    }

    async function open() {
      const button = await screen.findByRole('button', { name: en.connectors.openInBrowser })
      // The machine that owns the chat resolves right after the first paint.
      await act(async () => {})
      fireEvent.click(button)
    }

    it('opens a link that returns to this computer and hands the answer to the same sign-in', async () => {
      const { deliver, openExternal, rpc } = remote(() => ({ connect_url: link(OWN), flow_id: 'flow-1' }))

      renderTool()
      await open()

      await waitFor(() => expect(openExternal).toHaveBeenCalledWith(link(OWN)))
      expect(rpc.mock.calls.find(([method]) => method === 'connection.sign_in')?.[1]).toMatchObject({
        client_redirect_uri: OWN,
        name: 'linear',
        op_id: 'operation-1',
        owner: { session_id: SESSION_ID, type: 'session' }
      })
      await act(async () => deliver({ code: 'c1', error: null, iss: null, state: 's1' }))
      await waitFor(() =>
        expect(rpc.mock.calls.find(([method]) => method === 'mcp.servers.oauth.callback')?.[1]).toMatchObject({
          code: 'c1',
          name: 'linear',
          session_id: 'flow-1',
          state: 's1'
        })
      )
    })

    it('says why, opens nothing and stays open for another try when that gateway is too old', async () => {
      const { mcpOauth, openExternal } = remote(() => {
        throw Object.assign(new Error('unknown method: connection.sign_in'), { code: -32601 })
      })

      renderTool()
      await open()

      expect(await screen.findByText(en.assistant.mcpSetup.signInGatewayOld)).toBeTruthy()
      expect(openExternal).not.toHaveBeenCalled()
      expect(mcpOauth.cancel).toHaveBeenCalledWith('l1')
      expect(screen.getByRole('button', { name: en.connectors.openInBrowser }).hasAttribute('disabled')).toBe(false)
    })

    it('says why inside the setup form when the server also needs details', async () => {
      remote(() => {
        throw Object.assign(new Error('unknown method: connection.sign_in'), { code: -32601 })
      })
      const requiredEnv = [{ default: 'workspace', name: 'LINEAR_TEAM', prompt: 'Team', required: true, secret: false }]
      setConnectionRequest({ ...REQUEST, targets: [{ ...LINEAR, requiredEnv }] })

      renderTool()
      fireEvent.click(screen.getByRole('button', { name: 'Install' }))
      await act(async () => setConnectionRequest({ ...REQUEST, seq: 2, targets: [{ ...row, requiredEnv: [] }] }))

      const form = within(screen.getByRole('dialog'))
      fireEvent.click(form.getByRole('button', { name: en.connectors.openInBrowser }))

      expect(await form.findByText(en.assistant.mcpSetup.signInGatewayOld)).toBeTruthy()
    })

    it('opens the link as it is for a gateway on this device', async () => {
      const { mcpOauth, openExternal, rpc } = remote(() => ({}), 'local')

      renderTool()
      await open()

      await waitFor(() => expect(openExternal).toHaveBeenCalledWith(row.connectUrl))
      expect(mcpOauth.listen).not.toHaveBeenCalled()
      expect(rpc).not.toHaveBeenCalled()
    })
  })

  it('keeps why a server did not connect once the card has settled', () => {
    const failed = (name: string, detail: string) => ({
      action: 'install',
      detail,
      kind: 'mcp',
      name,
      state: 'not_connected'
    })

    renderTool({
      targets: [
        failed('linear', 'OAuth authorization failed: access_denied'),
        failed('postgres', 'The server refused the sign-in.'),
        { action: 'install', detail: 'Updates existing server', kind: 'mcp', name: 'figma', state: 'connected' }
      ]
    })

    expect(screen.getByText(en.assistant.mcpSetup.signInDeclined)).toBeTruthy()
    expect(screen.getByText('The server refused the sign-in.')).toBeTruthy()
    expect(screen.queryByText('Updates existing server')).toBeNull()
  })
})
