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
  private rowsById = new Map<string, readonly number[]>()

  /** Keys for `transcriptIdentitySignature(messages)`, indexed like `messages`. Idempotent per input. */
  resolve(signature: string): string[] {
    const byId = new Map<string, string>()
    const byRow = new Map<number, string>()
    const rowsById = new Map<string, readonly number[]>()
    const used = new Set<string>()

    const keys = (signature ? signature.split('\n') : []).map(line => {
      const [id = '', rowList = ''] = line.split('\t')
      const rows = rowList ? rowList.split(',').map(Number) : []
      const key = this.carriedKey(id, rows, used)

      used.add(key)
      byId.set(id, key)
      rowsById.set(id, rows)

      for (const row of rows) {
        if (!byRow.has(row)) {
          byRow.set(row, key)
        }
      }

      return key
    })

    this.byId = byId
    this.byRow = byRow
    this.rowsById = rowsById

    return keys
  }

  // A durable row outranks an id: a stored row's renderer id is its timestamp and
  // page position, so rows saved in one batch can hand the same id to a different
  // row after the page slides. An id carries only while the rows it stood for
  // still agree (a live bubble that has none yet, or the same rows).
  private carriedKey(id: string, rows: readonly number[], used: ReadonlySet<string>): string {
    const byRow = rows.map(row => this.byRow.get(row)).find(key => key !== undefined)
    const previousRows = this.rowsById.get(id)

    const idAgrees =
      previousRows !== undefined &&
      (previousRows.length === 0 || rows.length === 0 || previousRows.some(row => rows.includes(row)))

    const preferred = byRow ?? (idAgrees ? this.byId.get(id) : undefined) ?? (rows.length ? `row:${rows[0]}` : id)

    // Two messages can share a durable row (hydration renders one stored row in
    // parts); the later one keeps its own id.
    return preferred && !used.has(preferred) ? preferred : id
  }

  /** The key `resolve` gave a message id, or the id itself when it has not seen it. */
  keyFor(id: string): string {
    return this.byId.get(id) ?? id
  }
}

/**
 * React identity for transcript turns (list rows) that outlives a change of the
 * turn's first message.
 *
 * A turn row is keyed by its first message, but that message can change while
 * the turn's work does not: when a turn longer than one page settles, the
 * stored page re-reads it and the window starts at a later prompt (the
 * iteration-limit notice), so the same 90 step bubbles sat under a new first
 * message. Keyed by that message alone, the whole row remounted: every bubble,
 * every markdown surface, re-rendered and re-measured in one commit. A turn
 * keeps the key of the previous turn its messages belonged to; a turn whose
 * own first message keyed a previous turn keeps that key first.
 */
export class TranscriptGroupKeys {
  private groupByMember = new Map<string, string>()

  /** Keys for turns given as their messages' row keys (first message first), indexed like `groups`. */
  resolve(groups: readonly (readonly string[])[]): string[] {
    const previousKeys = new Set(this.groupByMember.values())
    const used = new Set<string>()
    const keys: (string | undefined)[] = groups.map(members => {
      const own = members[0]

      if (own !== undefined && previousKeys.has(own) && !used.has(own)) {
        used.add(own)

        return own
      }

      return undefined
    })

    const resolved = groups.map((members, index) => {
      const exact = keys[index]

      if (exact !== undefined) {
        return exact
      }

      const carried = members
        .map(member => this.groupByMember.get(member))
        .find(key => key !== undefined && !used.has(key))
      const own = members[0] ?? `group:${index}`
      const key = carried ?? (used.has(own) ? `${own}#${index}` : own)

      used.add(key)

      return key
    })

    this.groupByMember = new Map(groups.flatMap((members, index) => members.map(member => [member, resolved[index]!])))

    return resolved
  }
}

/** The list's key ledger, for rows rendered inside a turn. A stable object: reading it never re-renders. */
export const TranscriptRowKeysContext = createContext<Pick<TranscriptRowKeys, 'keyFor'>>({ keyFor: id => id })
