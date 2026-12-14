import { cleanup, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { clearAllSessionStates } from '@/store/session-states'

import { actRender, Harness, type HarnessHandle } from './index-test-utils'

// HADESK-838: a quote reply reaches the gateway as the optional `reply_to` field
// and paints its header on the optimistic bubble before the row settles.
describe('quote-reply submit', () => {
  afterEach(() => {
    cleanup()
    clearAllSessionStates()
  })

  it('sends structured reply metadata and renders the immediate header', async () => {
    const calls: Array<Record<string, unknown>> = []
    const requestGateway = async <T,>(method: string, params?: Record<string, unknown>): Promise<T> => {
      if (method === 'prompt.submit') {
        calls.push(params ?? {})
      }

      return {} as T
    }

    let handle: HarnessHandle | null = null
    await actRender(
      <Harness onReady={h => (handle = h)} refreshSessions={async () => undefined} requestGateway={requestGateway} />
    )

    await handle!.submitText('my answer', {
      replyTo: { author: 'user', excerpt: 'the earlier question', messageId: 'user-1', rowId: 4 }
    })

    await waitFor(() => expect(calls).toHaveLength(1))
    expect(calls[0]?.reply_to).toEqual({
      author: 'user',
      excerpt: 'the earlier question',
      message_id: 'user-1',
      row_id: 4
    })

    const sent = handle!.state().messages.find(message => message.role === 'user')

    expect(sent?.replyTo).toMatchObject({ author: 'user', excerpt: 'the earlier question', rowId: 4 })
  })
})
