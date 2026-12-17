import { JsonRpcGatewayError } from '@hermes/shared'
import { describe, expect, it } from 'vitest'

import { channelReplyState, channelSendOutcome } from './channel-reply-hint'

const refusal = (reason: string) => new JsonRpcGatewayError('refused', { code: 4090, data: { reason } })

describe('channel reply hint', () => {
  // Measured live (real gateway + Telegram stand-in): a send the owning gateway admits, idle or
  // queued behind its turn (directly or forwarded from a legacy serve), is answered on the platform
  // AND here; only a legacy serve that ran the turn itself answers here alone.
  it('names where the reply goes for each send outcome', () => {
    expect(channelReplyState({ outcome: null, queuedOnOwner: false })).toBe('both')
    expect(channelReplyState({ outcome: null, queuedOnOwner: true })).toBe('queued')
    expect(channelReplyState({ outcome: 'local', queuedOnOwner: false })).toBe('local')
    expect(channelReplyState({ outcome: 'busy', queuedOnOwner: false })).toBe('busy')
    expect(channelReplyState({ outcome: 'unconfirmed', queuedOnOwner: false })).toBe('unconfirmed')
    // A message still waiting on the owner outranks an older refusal: it is the live fact.
    expect(channelReplyState({ outcome: 'busy', queuedOnOwner: true })).toBe('queued')
  })

  it('reads the outcome from the receipt or the refusal', () => {
    expect(channelSendOutcome({ legacyAccepted: true, result: { status: 'streaming' } })).toBe('local')
    expect(channelSendOutcome({ legacyAccepted: true, result: { status: 'queued', forwarded: true } })).toBeNull()
    expect(channelSendOutcome({ legacyAccepted: false, result: { status: 'queued' } })).toBeNull()
    expect(channelSendOutcome({ error: refusal('SESSION_OWNER_BUSY') })).toBe('busy')
    expect(channelSendOutcome({ error: refusal('SESSION_OWNER_UNCONFIRMED') })).toBe('unconfirmed')
    expect(channelSendOutcome({ error: refusal('SESSION_NOT_OWNED') })).toBeNull()
  })
})
