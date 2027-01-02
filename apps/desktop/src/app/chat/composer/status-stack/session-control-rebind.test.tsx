import { JsonRpcGatewayError } from '@hermes/shared'
import { act, cleanup, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { $gateway } from '@/store/gateway'
import { isSessionGone, resetBackgroundPollingGuard } from '@/store/runtime-gone'
import { $gatewayState } from '@/store/session'
import { $sessionControlBySession, clearAllSessionControl } from '@/store/session-control'
import { ambientRequestFor } from '@/store/session-gone-latch'
import { requestForOwnedSession } from '@/store/session-states'

import { ComposerStatusStack } from './index'

// The real control store and the real request router: only the socket is faked.

class ResizeObserverStub {
  observe() {}
  unobserve() {}
  disconnect() {}
}
vi.stubGlobal('ResizeObserver', ResizeObserverStub)

const SID = 'sess-rebind-1'
const UNAVAILABLE = /chat controls unavailable/i
const SNAPSHOT = { goal: null, heartbeat: null, loop: null, revision: 'revision-1', updated_at: 1_700_000_000 }

/** A backend that refuses the first read, then holds no runtime for SID until `session.resume`. */
function restartingBackend() {
  let phase: 'bound' | 'draining' | 'unbound' = 'draining'
  const reads = vi.fn()

  const request = async (method: string) => {
    if (method === 'session.resume') {
      phase = 'bound'

      return { session_id: SID }
    }

    if (method !== 'session.control.read') {
      return {}
    }

    reads(phase)

    if (phase === 'draining') {
      throw new Error('gateway draining')
    }

    if (phase === 'unbound') {
      throw new JsonRpcGatewayError('session not found', { code: 4001 })
    }

    return { control: SNAPSHOT }
  }

  const gateway = { request: vi.fn(request) }
  $gateway.set(gateway as never)

  return {
    reads,
    restarted: () => {
      phase = 'unbound'
    },
    resume: () => requestForOwnedSession(SID, ambientRequestFor(gateway as never), 'session.resume', { session_id: SID })
  }
}

const renderStack = () =>
  render(
    <MemoryRouter initialEntries={['/settings']}>
      <I18nProvider configClient={null} initialLocale="en">
        <ComposerStatusStack queue={null} sessionId={SID} />
      </I18nProvider>
    </MemoryRouter>
  )

const settle = () => act(async () => void (await new Promise(resolve => setTimeout(resolve, 0))))

describe('ComposerStatusStack session controls across a rebind', () => {
  beforeEach(() => {
    clearAllSessionControl()
    resetBackgroundPollingGuard()
    $gatewayState.set('open')
  })

  afterEach(() => {
    cleanup()
    $gateway.set(null as never)
    $gatewayState.set('idle')
    clearAllSessionControl()
    resetBackgroundPollingGuard()
  })

  it('waits for the rebind, not the socket, before reading failed controls again', async () => {
    const backend = restartingBackend()
    renderStack()
    await screen.findByText(UNAVAILABLE)

    backend.restarted()
    act(() => $gatewayState.set('closed'))
    act(() => $gatewayState.set('open'))
    await settle()

    // The socket is open but the runtime is not bound: a read now would be told the session is gone.
    expect(backend.reads).toHaveBeenCalledTimes(1)
    expect(isSessionGone(SID)).toBe(false)

    await act(async () => void (await backend.resume()))

    await waitFor(() => expect(screen.queryByText(UNAVAILABLE)).toBeNull())
    expect($sessionControlBySession.get()[SID]).toMatchObject({
      capability: 'supported',
      error: null,
      snapshot: { revision: 'revision-1' }
    })
    expect(isSessionGone(SID)).toBe(false)
  })

  it('recovers a chat on a secondary gateway, whose reconnect never reaches the window state', async () => {
    const backend = restartingBackend()
    renderStack()
    await screen.findByText(UNAVAILABLE)

    await act(async () => void (await backend.resume()))

    await waitFor(() => expect(screen.queryByText(UNAVAILABLE)).toBeNull())
    expect(backend.reads).toHaveBeenCalledTimes(2)
  })

  it('does not read a healthy session again on a rebind', async () => {
    const backend = restartingBackend()
    await backend.resume()
    renderStack()
    await waitFor(() => expect($sessionControlBySession.get()[SID]?.capability).toBe('supported'))

    await act(async () => void (await backend.resume()))
    await settle()

    expect(backend.reads).toHaveBeenCalledTimes(1)
  })
})
