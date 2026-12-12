import { act, cleanup, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { createClientSessionState } from '@/lib/chat-runtime'
import { $connection } from '@/store/session'
import { sessionIdsOutsideSource } from '@/store/session-live-source'
import { clearAllSessionStates, publishSessionState } from '@/store/session-states'

import { deferred } from '../../../../test/deferred'

import { actRender, Harness, type HarnessHandle, RUNTIME_SESSION_ID } from './index-test-utils'

// A send marks its chat busy before the backend's first event names the
// socket that carries the turn. On an active remote gateway that turn is the
// remote's own, not another gateway's.
describe('a submitted turn belongs to the backend it was sent on', () => {
  afterEach(() => {
    cleanup()
    clearAllSessionStates()
    $connection.set(null)
  })

  it("counts the active remote's own new turn as its own before any event lands", async () => {
    $connection.set({
      baseUrl: 'http://127.0.0.1:9',
      connectionId: 'homelab',
      mode: 'remote',
      profile: 'default'
    } as never)
    const accepted = deferred<unknown>()

    const requestGateway = async <T,>(method: string): Promise<T> =>
      (method === 'prompt.submit' ? accepted.promise : {}) as Promise<T>

    let handle: HarnessHandle | null = null
    await actRender(
      <Harness onReady={h => (handle = h)} refreshSessions={async () => undefined} requestGateway={requestGateway} />
    )

    const sent = handle!.submitTextRaw('hello')
    await waitFor(() => expect(handle!.state().busy).toBe(true))

    publishSessionState(RUNTIME_SESSION_ID, { ...createClientSessionState(RUNTIME_SESSION_ID), busy: true })

    expect(sessionIdsOutsideSource('homelab')).toEqual([])

    await act(async () => {
      accepted.resolve({})
      await sent
    })
  })
})
