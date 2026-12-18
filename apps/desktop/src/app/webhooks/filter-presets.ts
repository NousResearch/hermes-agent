import type { WebhookFilterOp, WebhookFilterSpec } from '@/hermes'

// Typed predicates for the create form. Each preset names the payload fields its
// provider actually sends and ships redacted samples (placeholder IDs, no message
// text) so a preview never needs a real event. Paths start with `payload.` because
// the gateway matcher resolves a bare `event.*` to the event-type header.

export const FILTER_OPS: readonly WebhookFilterOp[] = ['equals', 'not_equals', 'contains', 'regex', 'exists', 'missing']

export const VALUELESS_OPS: ReadonlySet<WebhookFilterOp> = new Set(['exists', 'missing'])

export interface FilterRow {
  field: string
  op: WebhookFilterOp
  value: string
}

export type FilterFieldKey = 'author' | 'channel' | 'thread' | 'type'

export type FilterSampleKey = 'noAuthor' | 'reply' | 'root'

export interface FilterPreset {
  fields: Record<FilterFieldKey, string>
  samples: Record<FilterSampleKey, Record<string, unknown>>
  starter: FilterRow[]
}

const SAMPLE_AUTHOR = 'U_SAMPLE_AUTHOR'

const slackEvent = (event: Record<string, unknown>) => ({
  type: 'event_callback',
  event: { type: 'message', channel: 'C_SAMPLE_CHANNEL', text: '[redacted]', ...event }
})

export const SLACK_MESSAGE_PRESET: FilterPreset = {
  fields: {
    author: 'payload.event.user',
    channel: 'payload.event.channel',
    thread: 'payload.event.thread_ts',
    type: 'payload.event.type'
  },
  samples: {
    root: slackEvent({ user: SAMPLE_AUTHOR, ts: '1700000000.000100' }),
    reply: slackEvent({ user: SAMPLE_AUTHOR, ts: '1700000001.000200', thread_ts: '1700000000.000100' }),
    noAuthor: slackEvent({ subtype: 'bot_message', ts: '1700000002.000300' })
  },
  // "Root messages by one author": a message, from this user, not inside a thread.
  starter: [
    { field: 'payload.event.type', op: 'equals', value: 'message' },
    { field: 'payload.event.user', op: 'equals', value: SAMPLE_AUTHOR },
    { field: 'payload.event.thread_ts', op: 'missing', value: '' }
  ]
}

export function rowsToSpecs(rows: readonly FilterRow[]): WebhookFilterSpec[] {
  return rows
    .filter(row => row.field.trim())
    .map(row => {
      const field = row.field.trim()

      if (row.op === 'exists') {
        return { field, exists: true }
      }

      if (row.op === 'missing') {
        return { field, missing: true }
      }

      return { field, [row.op]: row.value }
    })
}
