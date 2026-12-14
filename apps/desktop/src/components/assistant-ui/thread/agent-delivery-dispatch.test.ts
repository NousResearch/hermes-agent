// HADESK-819: only a message_agent call that queued something counts as this bot's dispatch.
import { describe, expect, it } from 'vitest'

import { dispatchedTo } from './agent-delivery'

const call = (target: string, result?: unknown) => ({
  role: 'assistant',
  content: [
    { type: 'tool-call', toolName: 'message_agent', args: { target }, ...(result === undefined ? {} : { result }) }
  ]
})

const answeredDispatch = (result?: unknown) =>
  dispatchedTo([{ role: 'user', content: 'ask bot_a' }, call('bot_a', result)], ['bot_a', 'Bot A', undefined])

describe('dispatchedTo reads the message_agent result', () => {
  it('ignores a call that queued nothing', () => {
    expect(answeredDispatch({ error: '@bot_a messaged you this turn… Do not retry.', reason: 'unknown' })).toBe(false)
    expect(answeredDispatch({ status: 'failed', fan_out: [] })).toBe(false)
    expect(answeredDispatch({ status: 'cancelled', delivery_id: 'd1' })).toBe(false)
    // A live result may still be the tool's JSON text.
    expect(answeredDispatch('{"error": "No registered peer named \'bot_a\'."}')).toBe(false)
  })

  it('keeps a call that queued, may have landed, or has no readable result yet', () => {
    expect(answeredDispatch({ status: 'queued', delivery_id: 'd1' })).toBe(true)
    expect(answeredDispatch({ status: 'queued', delivery_id: 'd1', notification_error: 'waiter down' })).toBe(true)
    expect(answeredDispatch({ status: 'ambiguous', delivery_id: 'd1', error: 'lost the ack' })).toBe(true)
    expect(answeredDispatch(undefined)).toBe(true)
    expect(answeredDispatch('not json')).toBe(true)
  })

  it('reads the fan-out entry for this sender, not the overall status', () => {
    const fanOut = (own: object) => ({
      status: 'queued',
      fan_out: [
        { to: '@bot_b', status: 'queued' },
        { to: '@bot_a', ...own }
      ]
    })

    // A real fan-out names its targets comma-separated in one call.
    const fannedOut = (own: object) =>
      dispatchedTo([{ role: 'user', content: 'ask both' }, call('bot_b, @bot_a', fanOut(own))], ['bot_a'])

    expect(fannedOut({ error: 'recipient paused' })).toBe(false)
    expect(fannedOut({ status: 'queued', delivery_id: 'd2' })).toBe(true)
    // A fan-out that names this teammate but has no entry for it falls back to the overall status.
    expect(dispatchedTo([call('bot_b, bot_a', { status: 'queued', fan_out: [] })], ['bot_a'])).toBe(true)
    expect(dispatchedTo([call('bot_b, bot_a', { status: 'failed', fan_out: [] })], ['bot_a'])).toBe(false)
  })

  it('matches a display name that holds a comma as one teammate', () => {
    expect(
      dispatchedTo([call('QA, Release', { status: 'queued', delivery_id: 'd1' })], ['scribe', 'QA, Release'])
    ).toBe(true)
  })

  it('still finds an earlier delivered dispatch past a refused one in the same exchange', () => {
    const earlier = [
      { role: 'user', content: 'ask bot_a twice' },
      call('bot_a', { status: 'queued', delivery_id: 'd1' }),
      call('bot_a', { error: 'duplicate message' })
    ]

    expect(dispatchedTo(earlier, ['bot_a'])).toBe(true)
  })
})
