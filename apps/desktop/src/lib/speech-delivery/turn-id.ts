/**
 * TurnId — names a turn by its OWNING USER ROW, which never moves.
 *
 *   turn:uid-<messageUid>    the row's logical uid (compaction gives the row a new id, not a new uid)
 *   turn:<rowId>             the row id, when the gateway sends no uid
 *   turn:live-<nonce>        a send from this window whose row is not known yet; bound to the durable
 *                            id when the row lands
 *   turn:pending:<index>     a placeholder for a turn that cannot be named yet: deferred, never spoken
 *
 * The session id is NOT part of the identity. It changes across a reload or restart, so a key that
 * carried it would lose the turn's cursor and read the whole reply again. It only gates WHETHER a
 * turn may speak: both resolvers defer while it is unknown.
 */

import { canonicalUserMessageRef, isTransientUserMessageId, owningUserTurn, type SpokenReplyMessage } from '@/lib/spoken-reply'

import type { SpeechLedger, TurnId } from './types'

export interface TurnIdentity {
  /** The TurnId to use right now. */
  turnId: TurnId
  /** The placeholder that was bound to `turnId`, when this resolve crossed the seam. */
  bound?: { pendingTurnId: TurnId; turnId: TurnId }
  /** True when only a transient identity exists — callers may DEFER, never key on the live form. */
  deferred: boolean
  /** Earlier ids of this same turn whose spans this resolve carried onto `turnId` (a provisional
   *  `live-` id, or a row-named id gaining its uid). Anything still keyed by them must follow. */
  carriedFrom?: TurnId[]
}

/** A session id is USABLE only when it is a real, non-empty string. */
function hasKnownSession(sessionId: string | null | undefined): sessionId is string {
  return typeof sessionId === 'string' && sessionId.length > 0
}

/**
 * The placeholder a turn wears until its session and its owning row are known. It is deferred —
 * never claimed, never committed — so two unnamed turns that share an index cannot read one
 * another's cursor.
 */
function pendingTurnId(index: number): TurnId {
  return `turn:pending:${index}`
}

/**
 * SCOPED by the owning `<connection>/<profile>`: a row id is unique only inside one database, and
 * every profile and gateway has its own.
 */
function durableTurnId(owner: number | string, scope: string): TurnId {
  return scope ? `turn:${owner}@${scope}` : `turn:${owner}`
}

/** Index of the owning user row among all user rows in the list (stable across the
 *  live->durable id rewrite, because only ids move, not the row's position). */
function ownerRowIndex(messages: readonly SpokenReplyMessage[], assistantId: string): number {
  let index = -1

  for (const message of messages) {
    if (message.role === 'user') {
      index += 1
    }

    if (message.id === assistantId) {
      return message.role === 'assistant' ? index : -1
    }
  }

  return -1
}

/**
 * The owning user row's identity, or null while it has none. The submit receipt and hydration deliver
 * the uid and the row id together, so a turn rarely switches between the two forms; when it does,
 * the resolver carries its spans over.
 */
function ownerIdentity(
  messages: readonly SpokenReplyMessage[],
  assistantId: string
): { id: number | string; row: number | null; provisional?: true } | null {
  const owner = owningUserTurn(messages, assistantId)
  const ref = owner ? canonicalUserMessageRef(owner) : null

  // A send from THIS window whose row is not known yet. A receipt without a row id leaves it unknown
  // until the turn ends, and deferring until then would read the reply only once it is finished. The
  // optimistic id is unique to this send, so it names the turn until the row lands.
  if (owner && !ref && typeof owner.id === 'string' && isTransientUserMessageId(owner.id) && owner.rowId === undefined) {
    const nonce = owner.id.slice('user-'.length)

    return /^[\w-]+$/.test(nonce) ? { id: `live-${nonce}`, row: null, provisional: true } : null
  }

  if (!owner || !ref) {
    return null
  }

  // canonicalUserMessageRef returns `#<rowId>` for the persisted form.
  const numeric = ref.startsWith('#') ? Number(ref.slice(1)) : Number.NaN
  const row = Number.isSafeInteger(numeric) && numeric > 0 ? numeric : null

  if (typeof owner.messageUid === 'string' && /^[\w-]+$/.test(owner.messageUid)) {
    return { id: `uid-${owner.messageUid}`, row }
  }

  return row === null ? null : { id: row, row }
}

/** Pure: the identity a turn resolves to right now, plus whether a durable id exists. */
export function resolveTurnIdentity(
  sessionId: string | null | undefined,
  messages: readonly SpokenReplyMessage[],
  assistantId: string,
  scope = ''
): TurnIdentity {
  const index = ownerRowIndex(messages, assistantId)
  const owner = ownerIdentity(messages, assistantId)

  if (!hasKnownSession(sessionId) || owner === null) {
    return { turnId: pendingTurnId(index), deferred: true }
  }

  return { turnId: durableTurnId(owner.id, scope), deferred: false }
}

/** Seconds a persisted row may predate the send its provisional turn first spoke under (clock skew). */
const PROVISIONAL_SKEW_S = 120

/** The send time, in epoch seconds, a hydrated user id carries (`<sec>.<frac>-<idx>-user`). */
function rowSentAt(id: string): number | null {
  const match = /^(\d+(?:\.\d+)?)-\d+-user$/.exec(id)

  return match ? Number(match[1]) : null
}

/**
 * Resolves a turn's id and, when a provisional or row-named turn gains its durable id, binds the two
 * once so the durable id inherits everything already heard.
 */
export function createTurnIdResolver(ledger: Pick<SpeechLedger, 'bind'>, now: () => number = Date.now) {
  /** Durable TurnIds already bound — each is bound once. */
  const bound = new Set<TurnId>()
  /** The provisional (`live-`) TurnId a not-yet-persisted turn spoke under, by session and owner
   *  position: when that position's row lands, the provisional cursor is bound to it. */
  const provisionalAt = new Map<string, { turnId: TurnId; since: number }>()
  /** The TurnId each stored reply was last resolved under, by session, scope and the reply's own row. A
   *  regenerated answer runs under the prompt's old row until a refresh shows the new one. */
  const replyTurn = new Map<string, TurnId>()

  return {
    async resolve(
      sessionId: string | null | undefined,
      messages: readonly SpokenReplyMessage[],
      assistantId: string,
      scope = ''
    ): Promise<TurnIdentity> {
      const index = ownerRowIndex(messages, assistantId)
      const pending = pendingTurnId(index)
      const owner = ownerIdentity(messages, assistantId)

      if (!hasKnownSession(sessionId) || owner === null) {
        return { turnId: pending, deferred: true }
      }

      const durable = durableTurnId(owner.id, scope)
      const position = `${sessionId}#${index}`

      if (owner.provisional) {
        if (provisionalAt.get(position)?.turnId !== durable) {
          provisionalAt.set(position, { turnId: durable, since: now() / 1000 })
        }

        return { turnId: durable, deferred: false }
      }

      const provisional = provisionalAt.get(position)
      const carriedFrom: TurnId[] = []
      // A position can name a different row in another view of the session (paged, compacted): a row
      // sent before the provisional turn first spoke is not that send.
      const sentAt = rowSentAt(owningUserTurn(messages, assistantId)?.id ?? '')
      const predates = provisional !== undefined && sentAt !== null && sentAt < provisional.since - PROVISIONAL_SKEW_S

      if (provisional && !predates) {
        provisionalAt.delete(position)
        await ledger.bind(provisional.turnId, durable)
        carriedFrom.push(provisional.turnId)
      }

      const replyRow = messages.find(message => message.id === assistantId)?.rowId

      if (typeof replyRow === 'number') {
        const reply = `${sessionId}@${scope}#${replyRow}`
        const before = replyTurn.get(reply)

        if (before !== undefined && before !== durable && !carriedFrom.includes(before)) {
          await ledger.bind(before, durable)
          carriedFrom.push(before)
        }

        replyTurn.set(reply, durable)
      }

      const carried = carriedFrom.length ? { carriedFrom } : {}

      if (bound.has(durable)) {
        return { turnId: durable, deferred: false, ...carried }
      }

      bound.add(durable)

      // A uid-named turn may already hold spans under its row-named id (spoken before the uid
      // reached this app): carry them over once, so the switch cannot re-speak the turn.
      if (owner.row !== null && owner.id !== owner.row) {
        await ledger.bind(durableTurnId(owner.row, scope), durable)
        carriedFrom.push(durableTurnId(owner.row, scope))
      }

      return { turnId: durable, deferred: false, bound: { pendingTurnId: pending, turnId: durable }, carriedFrom }
    }
  }
}
