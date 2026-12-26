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

function unusedKey(key: string, used: ReadonlySet<string>): string {
  let candidate = key

  for (let n = 1; used.has(candidate); n += 1) {
    candidate = `${key}#${n}`
  }

  return candidate
}

/**
 * React identity for transcript messages that outlives their renderer ids.
 *
 * One message changes id several times without changing what it is: the live
 * turn (`user-<uuid>`, `assistant-stream-*`) is bound to its durable rows when
 * it completes, then replaced by the stored rows. Older backends without row
 * identities can also change ids on every page read. Keyed by id, each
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

  /**
   * Session scope mixed into every fallback key. A fresh ledger per session
   * still derives the same key for the same durable row number otherwise, and
   * React then reuses one session's row for another's.
   */
  constructor(private readonly scope = '') {}

  private rowKey(row: number): string {
    return this.scope ? `row:${this.scope}:${row}` : `row:${row}`
  }

  private idKey(id: string): string {
    return this.scope ? `${this.scope}:${id}` : id
  }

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

  // A durable row outranks an id: legacy renderer ids use timestamp and page
  // position, so rows saved in one batch can hand the same id to a different
  // row after the page slides. An id carries only while the rows it stood for
  // still agree (a live bubble that has none yet, or the same rows).
  private carriedKey(id: string, rows: readonly number[], used: ReadonlySet<string>): string {
    const byRow = rows.map(row => this.byRow.get(row)).find(key => key !== undefined)
    const previousRows = this.rowsById.get(id)

    const idAgrees =
      previousRows !== undefined &&
      (previousRows.length === 0 || rows.length === 0 || previousRows.some(row => rows.includes(row)))

    const preferred = byRow ?? (idAgrees ? this.byId.get(id) : undefined) ?? (rows.length ? this.rowKey(rows[0]) : this.idKey(id))

    // Two messages can share a durable row (hydration renders one stored row in
    // parts); the later one keeps its own id. That id can be taken too (an
    // earlier message carried it in through a shared row), and React drops one
    // of two siblings with the same key from its bookkeeping while its DOM
    // stays painted, so the key is never one this list already handed out.
    return unusedKey(preferred && !used.has(preferred) ? preferred : this.idKey(id), used)
  }

  /** The key `resolve` gave a message id, or the id itself when it has not seen it. */
  keyFor(id: string): string {
    return this.byId.get(id) ?? id
  }
}

/**
 * One key per response (a run of assistant bubbles) that outlives the bubbles it is made of.
 *
 * Message keys alone do not hold a response together: a live turn is several
 * bubbles (narration sealed before each tool, drawn from frames, with no stored
 * row) plus a settled reply bound to its stored row, and the newest-page re-read
 * replaces all of them with the stored turn under other ids. No single bubble
 * survives that, so a key taken from the response's first bubble changed and
 * state the reader set on the response (an opened "Worked for" fold) was lost.
 * The response keeps the key it had while it shares any message key or durable
 * row with a response seen before. Durable rows are per session, hence `scope`.
 */
export class ResponseKeys {
  private byScope = new Map<string, Map<string, string>>()

  key(scope: string, messageKeys: readonly string[], rows: readonly number[]): string {
    const known = this.byScope.get(scope) ?? new Map<string, string>()
    this.byScope.set(scope, known)
    const identities = [...messageKeys, ...rows.map(row => `row:${row}`)]

    const key =
      identities.map(identity => known.get(identity)).find(value => value !== undefined) ??
      (rows.length ? `row:${Math.min(...rows)}` : (messageKeys[0] ?? ''))

    for (const identity of identities) {
      known.set(identity, key)
    }

    return key
  }
}

/** Response keys for the whole app: they hold reader state that lives in app-wide stores. */
export const responseKeys = new ResponseKeys()

interface ReceiptMessage extends KeyedMessage {
  role: string
}

const rowList = (value: unknown): number[] =>
  Array.isArray(value) ? value.filter((row): row is number => typeof row === 'number') : []

const receiptRowsCache = new WeakMap<readonly ReceiptMessage[], Map<string, number[]>>()

/**
 * The stored rows each live bubble of a receipted turn stands for, by message id.
 *
 * A turn's completion receipt (`turnRowIds`, `turnUserRowIds` on its last
 * bubble) names every stored row of the turn. Walking back from it, the bubbles
 * after each user row of the turn stand for the turn's rows between that user
 * row and the next, so a steered turn's first answer and its steered answer each
 * get their own rows. `isUser` says which messages are human prompts.
 */
export function receiptRows<M extends ReceiptMessage>(
  messages: readonly M[],
  isUser: (message: M) => boolean
): Map<string, number[]> {
  const cached = receiptRowsCache.get(messages)

  if (cached) {
    return cached
  }

  const result = new Map<string, number[]>()

  for (let end = messages.length - 1; end >= 0; end -= 1) {
    const custom = messages[end]!.metadata?.custom
    const rows = rowList(custom?.turnRowIds)

    if (!rows.length || result.has(messages[end]!.id)) {
      continue
    }

    const users = rowList(custom?.turnUserRowIds).sort((a, b) => a - b)
    let user = users.length - 1
    let upper = Number.POSITIVE_INFINITY

    for (let index = end; index >= 0; index -= 1) {
      const message = messages[index]!

      if (isUser(message)) {
        if (user <= 0) {
          break
        }

        upper = users[user]!
        user -= 1
        continue
      }

      const lower = users[user] ?? Number.NEGATIVE_INFINITY

      result.set(
        message.id,
        rows.filter(row => row > lower && row < upper)
      )
    }
  }

  receiptRowsCache.set(messages, result)

  return result
}

/** The list's key ledger, for rows rendered inside a turn. A stable object: reading it never re-renders. */
export const TranscriptRowKeysContext = createContext<Pick<TranscriptRowKeys, 'keyFor'>>({ keyFor: id => id })
