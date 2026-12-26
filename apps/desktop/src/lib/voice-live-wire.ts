/**
 * GPT-Live's two data-channel dialects. The API key's Live API (`POST /v1/live/sessions`) speaks
 * `session.*` events; the ChatGPT sign-in's call (`chatgpt.com/backend-api/codex/realtime/calls`,
 * `architecture=avas`) speaks openai/codex's frameless bidi protocol
 * (codex-rs/codex-api/src/endpoint/realtime_websocket/protocol_frameless_bidi.rs and
 * methods_frameless_bidi.rs) and rejects every `session.*.append` with `invalid_value`.
 *
 * The client speaks the Live API shape; these two functions translate at the wire. Inbound
 * decoding takes either dialect (their event names do not overlap), outbound encoding follows the
 * protocol the backend named when it opened the call.
 */

export type LiveWireProtocol = 'frameless_bidi' | 'live'

type WireEvent = Record<string, unknown>

/** Codex's per-append cap (CONTEXT_APPEND_MAX_BYTES). */
const FRAMELESS_APPEND_MAX_BYTES = 500

/** Live API append → frameless channel. Codex sends quiet task status on `commentary` and words
 *  to say on `speakable` (an omitted channel is speakable on this protocol). */
const FRAMELESS_APPEND_CHANNEL: Record<string, 'commentary' | 'speakable'> = {
  'session.commentary.append': 'speakable',
  'session.instructions.append': 'commentary',
  'session.thinking.append': 'commentary'
}

const FRAMELESS_RENAMED: Record<string, string> = {
  'session.input_audio.mute': 'input_audio.pause',
  'session.input_audio.unmute': 'input_audio.resume'
}

export function parseWireProtocol(value: unknown): LiveWireProtocol {
  return value === 'frameless_bidi' ? 'frameless_bidi' : 'live'
}

/** UTF-8-safe pieces of at most `limit` bytes. */
export function chunkUtf8(text: string, limit = FRAMELESS_APPEND_MAX_BYTES): string[] {
  const encoder = new TextEncoder()
  const chunks: string[] = []
  let current = ''
  let bytes = 0

  for (const char of text) {
    const size = encoder.encode(char).length

    if (bytes + size > limit && current) {
      chunks.push(current)
      current = ''
      bytes = 0
    }
    current += char
    bytes += size
  }

  return current ? [...chunks, current] : chunks
}

function framelessAppend(event: WireEvent, channel: 'commentary' | 'speakable'): WireEvent[] {
  const delegation = typeof event.delegation_id === 'string' && event.delegation_id ? event.delegation_id : null
  const text = typeof event.content === 'string' ? event.content : ''

  return chunkUtf8(text).map((piece, index) => ({
    ...(typeof event.event_id === 'string' ? { event_id: index ? `${event.event_id}_${index}` : event.event_id } : {}),
    ...(delegation
      ? { delegation_item_id: delegation, type: 'delegation.context.append' }
      : { type: 'session.context.append' }),
    channel,
    content: [{ text: piece, type: 'input_text' }]
  }))
}

/** The wire frames for one client event (a long append splits into several). */
export function encodeClientEvent(protocol: LiveWireProtocol, event: WireEvent): WireEvent[] {
  if (protocol === 'live') {
    return [event]
  }

  const type = String(event.type ?? '')
  const channel = FRAMELESS_APPEND_CHANNEL[type]

  if (channel) {
    return framelessAppend(event, channel)
  }

  const renamed = FRAMELESS_RENAMED[type]

  return [renamed ? { ...event, type: renamed } : event]
}

function transcriptDelta(type: string, event: WireEvent): WireEvent {
  const item = (event.item ?? {}) as { text?: unknown }

  return {
    delta: typeof item.text === 'string' ? item.text : '',
    end_ms: event.end_ms,
    start_ms: event.start_ms,
    type
  }
}

function delegationCreated(event: WireEvent): WireEvent {
  const item = (event.item ?? {}) as { content?: unknown; id?: unknown; target?: unknown; type?: unknown }

  // Codex hands off only a client-targeted delegation item.
  if (item.type !== 'delegation' || item.target !== 'client' || typeof item.id !== 'string') {
    return { type: 'delegation.ignored' }
  }

  // Only a cross-check for missing transcript words, never a request on the user's behalf.
  const handoffText = Array.isArray(item.content)
    ? item.content
        .map(part => (part?.type === 'input_text' && typeof part.text === 'string' ? part.text : ''))
        .join(' ')
    : ''

  return {
    delegation: { id: item.id, target: 'client', type: 'delegation', handoffText },
    type: 'session.delegation.created'
  }
}

const FRAMELESS_DECODERS: Record<string, (event: WireEvent) => WireEvent> = {
  'delegation.created': delegationCreated,
  'input_transcript.added': event => transcriptDelta('session.input_transcript.delta', event),
  'output_transcript.added': event => transcriptDelta('session.output_transcript.delta', event)
}

/** A server event in the Live API shape the client handles. */
export function decodeServerEvent(event: WireEvent): WireEvent {
  const decode = FRAMELESS_DECODERS[String(event.type ?? '')]

  return decode ? decode(event) : event
}
