// Cross-window transcript freshness. Each desktop window owns its own gateway
// transport for a session, so a turn that completes in window A never streams
// into window B. This bus pings peers with the stored session id so a window
// viewing that chat re-pulls history and stays current. Sends never wait on it:
// the backend folds other surfaces' rows into the model's context itself.
// Distinct from hermes:sessions (sidebar list).

export type TranscriptChangedPayload = {
  /** Stored session id shared across Desktop windows. */
  sessionId: string
  /** Connection owning the session, when known (keeps local and relayed ids apart). */
  connectionId?: null | string
  /** Profile owning the session, when known. */
  profile?: null | string
  /** Chat-message length after the completed turn, when the sender has one. */
  messageCount?: number
}

const CHANNEL = 'hermes:transcript'

const channel = typeof BroadcastChannel === 'undefined' ? null : new BroadcastChannel(CHANNEL)

export function broadcastTranscriptChanged(payload: TranscriptChangedPayload): void {
  if (!payload.sessionId) {
    return
  }

  channel?.postMessage(payload)
}

export function onTranscriptChanged(handler: (payload: TranscriptChangedPayload) => void): () => void {
  if (!channel) {
    return () => {}
  }

  const listener = (event: MessageEvent<TranscriptChangedPayload>) => {
    const data = event.data

    if (!data || typeof data.sessionId !== 'string' || !data.sessionId) {
      return
    }

    if (data.messageCount !== undefined && typeof data.messageCount !== 'number') {
      return
    }

    if (data.connectionId !== undefined && data.connectionId !== null && typeof data.connectionId !== 'string') {
      return
    }

    if (data.profile !== undefined && data.profile !== null && typeof data.profile !== 'string') {
      return
    }

    handler(data)
  }

  channel.addEventListener('message', listener)

  return () => channel.removeEventListener('message', listener)
}
