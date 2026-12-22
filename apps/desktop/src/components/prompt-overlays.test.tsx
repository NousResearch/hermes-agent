import { JsonRpcRequestChannel } from '@hermes/shared'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { ServerRequestContext } from '@/app/session/hooks/use-message-stream/gateway-event/server-request-context'
import { handleServerRequest } from '@/app/session/hooks/use-message-stream/gateway-event/server-requests'
import { I18nProvider } from '@/i18n'
import { createClientSessionState } from '@/lib/chat-runtime'
import { $gateway } from '@/store/gateway'
import { notifyError } from '@/store/notifications'
import {
  $secretRequest,
  $sudoRequest,
  clearAllPrompts,
  sessionVaultCodeRequest,
  sessionVaultSaveLoginRequest,
  sessionVaultUnlockRequest,
  setSecretRequest,
  setSudoRequest,
  setVaultCodeRequest,
  setVaultSaveLoginRequest,
  setVaultUnlockRequest
} from '@/store/prompts'
import { hasOpenServerRequest, rememberServerRequest, resetServerRequestsForTests } from '@/store/server-requests'
import { $activeSessionId } from '@/store/session'

import { AppPromptOverlays, PromptOverlays } from './prompt-overlays'

vi.mock('@/lib/haptics', () => ({ triggerHaptic: vi.fn() }))
vi.mock('@/store/notifications', () => ({ notifyError: vi.fn() }))

function renderPrompts(sessionId: string | null = 's1') {
  render(
    <I18nProvider configClient={null}>
      <PromptOverlays sessionId={sessionId} />
    </I18nProvider>
  )
}

beforeEach(() => {
  resetServerRequestsForTests()
})

afterEach(() => {
  cleanup()
  clearAllPrompts()
  resetServerRequestsForTests()
  $activeSessionId.set(null)
  $gateway.set(null)
  vi.clearAllMocks()
})

describe('PromptOverlays', () => {
  it('answers a Bot Screen install sudo card once from the app shell while a chat is mounted', async () => {
    const respond = vi.fn()

    const deps: ServerRequestContext['deps'] = {
      activeSessionIdRef: { current: 's1' },
      sessionInterrupted: () => false,
      sessionStateByRuntimeIdRef: { current: new Map() },
      updateSessionState: (_sid, update) => update(createClientSessionState('s1')),
      upsertToolCall: () => undefined
    }

    $activeSessionId.set('s1')
    $gateway.set({ request: vi.fn() } as never)
    expect(
      handleServerRequest(
        {
          fail: vi.fn(),
          id: 'bot-screen-install',
          method: 'display.install.sudo',
          params: {},
          profile: 'default',
          respond
        },
        deps,
        null
      )
    ).toBe(true)

    // The window shell's sessionless overlay beside a live chat's own overlay.
    render(
      <I18nProvider configClient={null}>
        <AppPromptOverlays />
        <PromptOverlays sessionId="s1" />
      </I18nProvider>
    )

    expect(screen.getAllByRole('dialog')).toHaveLength(1)
    fireEvent.change(screen.getByPlaceholderText('sudo password'), { target: { value: 'pw' } })
    fireEvent.click(screen.getByRole('button', { name: 'Send' }))

    await waitFor(() => expect(respond).toHaveBeenCalledExactlyOnceWith({ value: 'pw' }))
    expect(hasOpenServerRequest('bot-screen-install')).toBe(false)
  })

  it('shows the full command from the sudo request before accepting a password', () => {
    const command = `sudo install -m 755 '${'/tmp/path segment/'.repeat(24)}helper' /usr/local/bin/helper\n&& sudo /usr/local/bin/helper --version`
    const respond = vi.fn()

    const deps: ServerRequestContext['deps'] = {
      activeSessionIdRef: { current: 's1' },
      sessionInterrupted: () => false,
      sessionStateByRuntimeIdRef: { current: new Map() },
      updateSessionState: (_sid, update) => update(createClientSessionState('s1')),
      upsertToolCall: () => undefined
    }

    $activeSessionId.set('s1')
    $gateway.set({ request: vi.fn() } as never)
    handleServerRequest(
      {
        fail: vi.fn(),
        id: 'sudo-command',
        method: 'sudo',
        params: { command, session_id: 's1' },
        profile: 'default',
        respond
      },
      deps,
      's1'
    )
    renderPrompts()

    const preview = screen.getByRole('region', { name: 'Command' })
    const password = screen.getByPlaceholderText('sudo password')

    expect(preview.textContent).toBe(command)
    expect(preview.compareDocumentPosition(password) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
    expect(respond).not.toHaveBeenCalled()

    fireEvent.keyDown(screen.getByRole('dialog'), { key: 'Escape' })
    expect(respond).toHaveBeenCalledExactlyOnceWith({ value: '' })
  })

  it('answers the live sudo request with an empty value on Cancel and clears the dialog', async () => {
    const respond = vi.fn()
    const request = vi.fn()

    $activeSessionId.set('s1')
    $gateway.set({ request } as never)
    rememberServerRequest({ fail: vi.fn(), id: 'sudo-1', method: 'sudo', params: {}, respond })
    setSudoRequest({ requestId: 'sudo-1', sessionId: 's1' })

    renderPrompts()

    expect(screen.getByText('Administrator password')).toBeTruthy()

    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))

    await waitFor(() => expect($sudoRequest.get()).toBeNull())
    expect(respond).toHaveBeenCalledWith({ value: '' })
    expect(hasOpenServerRequest('sudo-1')).toBe(false)
    expect(request).not.toHaveBeenCalled()
    expect(notifyError).not.toHaveBeenCalled()
  })

  it('keeps a sudo card open when its socket dropped, then sends the password once it is back', async () => {
    const channel = new JsonRpcRequestChannel()
    const sent: string[] = []
    const transport = { send: (text: string) => void sent.push(text) }

    channel.attach(transport)
    channel.onRequest(req => {
      rememberServerRequest(req)
      setSudoRequest({ requestId: req.id, sessionId: 's1' })
    })
    channel.handleFrame(JSON.stringify({ id: 'sudo-1', jsonrpc: '2.0', method: 'sudo', params: { session_id: 's1' } }))
    channel.detach(new Error('socket closed'))

    $activeSessionId.set('s1')
    $gateway.set({ request: vi.fn() } as never)
    renderPrompts()

    fireEvent.change(screen.getByPlaceholderText('sudo password'), { target: { value: 'pw' } })
    fireEvent.click(screen.getByRole('button', { name: 'Send' }))

    // Nothing reached a backend: the card stays up to answer again and says why.
    await waitFor(() => expect(notifyError).toHaveBeenCalledTimes(1))
    expect(sent).toEqual([])
    expect($sudoRequest.get()).toMatchObject({ requestId: 'sudo-1' })
    expect(hasOpenServerRequest('sudo-1')).toBe(true)
    expect(String(vi.mocked(notifyError).mock.calls[0][0])).toContain('Hermes is offline right now')

    channel.attach(transport)
    fireEvent.change(screen.getByPlaceholderText('sudo password'), { target: { value: 'pw' } })
    fireEvent.click(screen.getByRole('button', { name: 'Send' }))

    await waitFor(() => expect($sudoRequest.get()).toBeNull())
    expect(sent.map(frame => JSON.parse(frame))).toEqual([{ id: 'sudo-1', jsonrpc: '2.0', result: { value: 'pw' } }])
    expect(hasOpenServerRequest('sudo-1')).toBe(false)
  })

  it('closes a sudo, secret or vault card on Escape while its socket is down', async () => {
    const cards = [
      { card: () => $sudoRequest.get(), show: (id: string) => setSudoRequest({ requestId: id, sessionId: 's1' }) },
      {
        card: () => $secretRequest.get(),
        show: (id: string) => setSecretRequest({ envVar: 'TEST_SECRET', prompt: 'p', requestId: id, sessionId: 's1' })
      },
      {
        card: () => sessionVaultUnlockRequest('s1').get(),
        show: (id: string) =>
          setVaultUnlockRequest({ backend: 'bitwarden', displayName: 'Bitwarden', requestId: id, sessionId: 's1' })
      },
      {
        card: () => sessionVaultSaveLoginRequest('s1').get(),
        show: (id: string) =>
          setVaultSaveLoginRequest({ origin: 'https://github.com', requestId: id, sessionId: 's1', site: 'github.com' })
      },
      {
        card: () => sessionVaultCodeRequest('s1').get(),
        show: (id: string) => setVaultCodeRequest({ hint: '', requestId: id, sessionId: 's1', site: 'github.com' })
      }
    ]

    $activeSessionId.set('s1')
    $gateway.set({ request: vi.fn() } as never)

    for (const [index, { card, show }] of cards.entries()) {
      const id = `card-${index}`
      const channel = new JsonRpcRequestChannel()
      const sent: string[] = []

      channel.attach({ send: (text: string) => void sent.push(text) })
      channel.onRequest(req => rememberServerRequest(req))
      channel.handleFrame(JSON.stringify({ id, jsonrpc: '2.0', method: 'prompt', params: { session_id: 's1' } }))
      channel.detach(new Error('socket closed'))
      show(id)
      renderPrompts()

      // A refusal needs no answer: the card closes locally and the backend times out the request.
      fireEvent.keyDown(screen.getByRole('dialog'), { key: 'Escape' })

      await waitFor(() => expect(card()).toBeNull())
      expect(sent).toEqual([])
      expect(hasOpenServerRequest(id)).toBe(false)
      cleanup()
    }

    expect(notifyError).not.toHaveBeenCalled()
  })

  it('dismisses a stale sudo dialog when the gateway no longer has the request open', async () => {
    const request = vi.fn()

    $activeSessionId.set('s1')
    $gateway.set({ request } as never)
    // No server request registered under this id: it expired / was cancelled.
    setSudoRequest({ requestId: 'sudo-1', sessionId: 's1' })

    renderPrompts()

    expect(screen.getByText('Administrator password')).toBeTruthy()

    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))

    await waitFor(() => expect($sudoRequest.get()).toBeNull())
    expect(request).not.toHaveBeenCalled()
    expect(notifyError).not.toHaveBeenCalled()
  })

  it('answers the live secret request with an empty value on Cancel and clears the dialog', async () => {
    const respond = vi.fn()
    const request = vi.fn()

    $activeSessionId.set('s1')
    $gateway.set({ request } as never)
    rememberServerRequest({ fail: vi.fn(), id: 'secret-1', method: 'secret', params: {}, respond })
    setSecretRequest({ envVar: 'TEST_SECRET', prompt: 'Paste a secret', requestId: 'secret-1', sessionId: 's1' })

    renderPrompts()

    expect(screen.getByText('TEST_SECRET')).toBeTruthy()

    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))

    await waitFor(() => expect($secretRequest.get()).toBeNull())
    expect(respond).toHaveBeenCalledWith({ value: '' })
    expect(hasOpenServerRequest('secret-1')).toBe(false)
    expect(request).not.toHaveBeenCalled()
    expect(notifyError).not.toHaveBeenCalled()
  })

  it('renders a portal_intake secret request as a Portal Secrets Plane save, end to end', async () => {
    const respond = vi.fn()

    const deps: ServerRequestContext['deps'] = {
      activeSessionIdRef: { current: 's1' },
      sessionInterrupted: () => false,
      sessionStateByRuntimeIdRef: { current: new Map() },
      updateSessionState: (_sid, update) => update(createClientSessionState('s1')),
      upsertToolCall: () => undefined
    }

    $activeSessionId.set('s1')
    $gateway.set({ request: vi.fn() } as never)
    handleServerRequest(
      {
        fail: vi.fn(),
        id: 'secret-portal',
        method: 'secret',
        params: {
          delivery: 'portal_intake',
          env_var: 'OPENAI_API_KEY',
          prompt: 'Model access',
          session_id: 's1',
          target_label: 'Portal Secrets Plane (portal.nousresearch.com)'
        },
        profile: 'default',
        respond
      },
      deps,
      's1'
    )

    expect($secretRequest.get()).toMatchObject({
      delivery: 'portal_intake',
      envVar: 'OPENAI_API_KEY',
      requestId: 'secret-portal',
      targetLabel: 'Portal Secrets Plane (portal.nousresearch.com)'
    })

    renderPrompts()

    expect(screen.getByText('Portal Secrets Plane (portal.nousresearch.com)')).toBeTruthy()
    const note = screen.getByRole('note')
    expect(note.textContent).toContain('write-only Portal Secrets Plane')
    expect(note.textContent).toContain('never written to a local .env file')
    expect(note.textContent).toContain('never shown to the agent')
    expect(screen.queryByRole('button', { name: 'Send' })).toBeNull()

    fireEvent.change(screen.getByPlaceholderText('OPENAI_API_KEY'), { target: { value: 'sk-test' } })
    fireEvent.click(screen.getByRole('button', { name: 'Save to Portal' }))

    await waitFor(() => expect($secretRequest.get()).toBeNull())
    expect(respond).toHaveBeenCalledExactlyOnceWith({ value: 'sk-test' })
  })

  it('keeps the local .env secret dialog unchanged when no delivery is named', () => {
    $activeSessionId.set('s1')
    $gateway.set({ request: vi.fn() } as never)
    setSecretRequest({ envVar: 'TEST_SECRET', prompt: 'Paste a secret', requestId: 'secret-1', sessionId: 's1' })

    renderPrompts()

    expect(screen.getByRole('button', { name: 'Send' })).toBeTruthy()
    expect(screen.queryByRole('button', { name: 'Save to Portal' })).toBeNull()
    expect(screen.queryByRole('note')).toBeNull()
    expect(screen.queryByText(/Portal Secrets Plane/)).toBeNull()
  })

  it('falls back to a generic Portal destination when the gateway names none', () => {
    $activeSessionId.set('s1')
    $gateway.set({ request: vi.fn() } as never)
    setSecretRequest({
      delivery: 'portal_intake',
      envVar: 'TEST_SECRET',
      prompt: 'Paste a secret',
      requestId: 'secret-2',
      sessionId: 's1'
    })

    renderPrompts()

    expect(screen.getByText('Portal Secrets Plane')).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Save to Portal' })).toBeTruthy()
  })

  it('dismisses a stale secret dialog when the gateway no longer has the request open', async () => {
    const request = vi.fn()

    $activeSessionId.set('s1')
    $gateway.set({ request } as never)
    setSecretRequest({ envVar: 'TEST_SECRET', prompt: 'Paste a secret', requestId: 'secret-1', sessionId: 's1' })

    renderPrompts()

    expect(screen.getByText('TEST_SECRET')).toBeTruthy()

    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))

    await waitFor(() => expect($secretRequest.get()).toBeNull())
    expect(request).not.toHaveBeenCalled()
    expect(notifyError).not.toHaveBeenCalled()
  })
})
