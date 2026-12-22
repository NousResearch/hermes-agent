import { JsonRpcGatewayError } from '@hermes/shared'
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

  it('retries once without reply_to when an older backend refuses the field as an unknown key', async () => {
    const calls: Array<Record<string, unknown>> = []
    const requestGateway = async <T,>(method: string, params?: Record<string, unknown>): Promise<T> => {
      if (method === 'prompt.submit') {
        calls.push(params ?? {})

        if (calls.length === 1) {
          throw new JsonRpcGatewayError('invalid params for prompt.submit: reply_to: Extra inputs are not permitted', {
            code: 4000
          })
        }
      }

      return {} as T
    }

    let handle: HarnessHandle | null = null
    await actRender(
      <Harness onReady={h => (handle = h)} refreshSessions={async () => undefined} requestGateway={requestGateway} />
    )

    expect(
      await handle!.submitText('my answer', {
        replyTo: { author: 'user', excerpt: 'the earlier question', messageId: 'user-1', rowId: 4 }
      })
    ).toBe(true)

    await waitFor(() => expect(calls).toHaveLength(2))
    expect(calls[0]?.reply_to).toEqual({
      author: 'user',
      excerpt: 'the earlier question',
      message_id: 'user-1',
      row_id: 4
    })
    expect(calls[1]).not.toHaveProperty('reply_to')
    expect(calls[1]?.submission_id).toBe(calls[0]?.submission_id)
    expect(calls[1]?.submission_id).toEqual(expect.any(String))

    const sent = handle!.state().messages.find(message => message.role === 'user')

    expect(sent?.error).toBeUndefined()
  })

  it('retries without client_origin when the gateway refuses only that field with canonical fields', async () => {
    const calls: Array<Record<string, unknown>> = []
    const requestGateway = async <T,>(method: string, params?: Record<string, unknown>): Promise<T> => {
      if (method === 'prompt.submit') {
        calls.push(params ?? {})

        if (calls.length === 1) {
          throw new JsonRpcGatewayError('invalid_params', {
            code: 4000,
            data: { reason: 'invalid_params', fields: ['client_origin'] }
          })
        }
      }

      return {} as T
    }

    let handle: HarnessHandle | null = null
    await actRender(
      <Harness onReady={h => (handle = h)} refreshSessions={async () => undefined} requestGateway={requestGateway} />
    )

    expect(await handle!.submitText('my answer')).toBe(true)

    await waitFor(() => expect(calls).toHaveLength(2))
    expect(calls[0]?.client_origin).toEqual({ client_id: 'desktop', input_kind: 'text' })
    expect(calls[1]).not.toHaveProperty('client_origin')
    expect(calls[1]?.submission_id).toBe(calls[0]?.submission_id)
  })

  it('retries once without reply_to when the canonical gateway refuses it as invalid_params', async () => {
    const calls: Array<Record<string, unknown>> = []
    const requestGateway = async <T,>(method: string, params?: Record<string, unknown>): Promise<T> => {
      if (method === 'prompt.submit') {
        calls.push(params ?? {})

        if (calls.length === 1) {
          throw new JsonRpcGatewayError('invalid_params', {
            code: 4001,
            data: { reason: 'invalid_params', field: 'reply_to', detail: 'invalid reply_to' }
          })
        }
      }

      return {} as T
    }

    let handle: HarnessHandle | null = null
    await actRender(
      <Harness onReady={h => (handle = h)} refreshSessions={async () => undefined} requestGateway={requestGateway} />
    )

    expect(
      await handle!.submitText('my answer', {
        replyTo: { author: 'user', excerpt: 'the earlier question', messageId: 'user-1', rowId: 4 }
      })
    ).toBe(true)

    await waitFor(() => expect(calls).toHaveLength(2))
    expect(calls[0]?.reply_to).toBeDefined()
    expect(calls[1]).not.toHaveProperty('reply_to')
  })

  it('does not retry without reply_to when the canonical refusal names another field', async () => {
    const calls: Array<Record<string, unknown>> = []
    const requestGateway = async <T,>(method: string, params?: Record<string, unknown>): Promise<T> => {
      if (method === 'prompt.submit') {
        calls.push(params ?? {})
        throw new JsonRpcGatewayError('invalid_params', {
          code: 4001,
          data: { reason: 'invalid_params', field: 'client_origin', detail: 'client_id failed format validation' }
        })
      }

      return {} as T
    }

    let handle: HarnessHandle | null = null
    await actRender(
      <Harness onReady={h => (handle = h)} refreshSessions={async () => undefined} requestGateway={requestGateway} />
    )

    expect(
      await handle!.submitText('my answer', {
        replyTo: { author: 'user', excerpt: 'the earlier question', messageId: 'user-1', rowId: 4 }
      })
    ).toBe(false)

    expect(calls).toHaveLength(1)
    expect(calls[0]?.reply_to).toBeDefined()
  })
})
