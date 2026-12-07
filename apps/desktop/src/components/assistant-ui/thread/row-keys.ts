import { createContext } from 'react'

interface KeyedMessage {
  id: string
  content?: unknown
  metadata?: { custom?: Record<string, unknown> }
}

/** The durable rows a rendered message stands for: its own row, then each part's source row. */
export function renderedRowIds(message: KeyedMessage): number[] {
  const own = message.metadata?.custom?.rowId
  const rows = typeof own === 'number' ? [own] : []

  if (Array.isArray(message.content)) {
    for (const part of message.content as { sourceRowId?: unknown }[]) {
      if (typeof part?.sourceRowId === 'number' && !rows.includes(part.sourceRowId)) {
        rows.push(part.sourceRowId)
      }
    }
  }

  return rows
}

/** One line per message: its renderer id and its durable rows. Feeds `TranscriptRowKeys.resolve`. */
export const transcriptIdentitySignature = (messages: readonly KeyedMessage[]) =>
  messages.map(message => `${message.id}\t${renderedRowIds(message).join(',')}`).join('\n')

/**
 * React identity for transcript messages that outlives their renderer ids.
 *
 * One message changes id several times without changing what it is: the live
 * turn (`user-<uuid>`, `assistant-stream-*`) is bound to its durable rows when
 * it completes, then replaced by the stored rows (`<ts>-<index>-<role>`), and
 * every newest-page re-read hands those rows new ids again. Keyed by id, each
 * swap remounted the whole turn: the reply re-entered, reasoning that was open
 * while it streamed snapped shut, and a reader who had scrolled back lost their
 * place. Off screen, a remounted row is a new element with no remembered size,
 * so it drops to the contain-intrinsic-size placeholder, the transcript height
 * jumps, and the scrollTop clamp reads as a scroll-up to use-stick-to-bottom.
 * A message keeps the key it had when it shares its id or any durable row with
 * a message of the previous list.
 */
export class TranscriptRowKeys {
  private byId = new Map<string, string>()
  private byRow = new Map<number, string>()

  /** Keys for `transcriptIdentitySignature(messages)`, indexed like `messages`. Idempotent per input. */
  resolve(signature: string): string[] {
    const byId = new Map<string, string>()
    const byRow = new Map<number, string>()
    const used = new Set<string>()

    const keys = (signature ? signature.split('\n') : []).map(line => {
      const [id = '', rowList = ''] = line.split('\t')
      const rows = rowList ? rowList.split(',').map(Number) : []

      const carried =
        this.byId.get(id) ?? rows.map(row => this.byRow.get(row)).find(key => key !== undefined)

      const preferred = carried ?? (rows.length ? `row:${rows[0]}` : id)
      // Two messages can share a durable row (hydration renders one stored row in
      // parts); the later one keeps its own id.
      const key = used.has(preferred) ? id : preferred

      used.add(key)
      byId.set(id, key)

      for (const row of rows) {
        if (!byRow.has(row)) {
          byRow.set(row, key)
        }
      }

      return key
    })

    this.byId = byId
    this.byRow = byRow

    return keys
  }

  /** The key `resolve` gave a message id, or the id itself when it has not seen it. */
  keyFor(id: string): string {
    return this.byId.get(id) ?? id
  }
}

/** The list's key ledger, for rows rendered inside a turn. A stable object: reading it never re-renders. */
export const TranscriptRowKeysContext = createContext<Pick<TranscriptRowKeys, 'keyFor'>>({ keyFor: id => id })
