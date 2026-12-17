import { jsonRpcErrorReason } from '@hermes/shared'

/** What the last send in a messaging-origin chat (Telegram, WhatsApp...) told us about its reply:
 *  `local` a legacy `hermes serve` ran the turn itself (the platform never sees it), `busy` the
 *  owning gateway refused it mid-turn (nothing sent), `unconfirmed` it may be queued there. */
export type ChannelSendOutcome = 'busy' | 'local' | 'unconfirmed'

/** The composer line's state. `both`: the gateway that owns the chat answers, so the reply posts on
 *  the platform and here (measured live, idle and queued alike); `queued`: waiting behind the
 *  gateway's current turn, its reply posts on both too. */
export type ChannelReplyState = 'both' | 'queued' | ChannelSendOutcome

export function channelReplyState({
  outcome,
  queuedOnOwner
}: {
  outcome: ChannelSendOutcome | null | undefined
  queuedOnOwner: boolean
}): ChannelReplyState {
  if (queuedOnOwner) {
    return 'queued'
  }

  return outcome ?? 'both'
}

/** The outcome a send leaves behind; null when the owning gateway took it (the `both` default). */
export function channelSendOutcome({
  error,
  legacyAccepted = false,
  result
}: {
  error?: unknown
  legacyAccepted?: boolean
  result?: { forwarded?: boolean | null; status?: string } | null
}): ChannelSendOutcome | null {
  if (error !== undefined) {
    const reason = jsonRpcErrorReason(error)

    return reason === 'SESSION_OWNER_BUSY' ? 'busy' : reason === 'SESSION_OWNER_UNCONFIRMED' ? 'unconfirmed' : null
  }

  // A legacy serve that forwarded to the owner queued it there; one that did not ran it here.
  return legacyAccepted && result?.forwarded !== true ? 'local' : null
}
