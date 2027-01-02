/**
 * LIVE-TURN GATE — read-aloud speaks the replies that arrive while you watch, not a session's
 * history. Without it, opening a session whose turns are not in the ledger (never spoken, or pruned)
 * would read them all.
 *
 * A turn is live when ANY of these holds:
 *   • its reply was seen STREAMING in this window;
 *   • it is the session's newest turn;
 *   • its owning user row is newer than every user row present when the session was entered;
 *   • its owning user row is not persisted yet (an optimistic local send).
 *
 * The baseline is the first NON-EMPTY transcript of a session, so history that hydrates after the
 * session id appears is still history. It is remembered per session for the life of the app, so
 * replies that arrived while another session was open are read on return. A new chat acquiring its
 * first session id is the same conversation and keeps its baseline.
 *
 * That is the rule while `readsUnheard` holds. Otherwise the newest turn is history too when its stored
 * reply was already there, and the baseline is taken afresh each time the chat comes on screen: only
 * replies that arrive while you watch are live.
 */

import {
  isLiveTailReplyId,
  isTransientUserMessageId,
  owningUserTurn,
  type SpokenReplyMessage,
  spokenUid
} from '@/lib/spoken-reply'

export interface LiveTurnGate {
  /** Feed every transcript snapshot (including empty ones) with the session it belongs to. `away`:
   *  nobody is listening to this chat now (its tab is hidden, or read-aloud is off). */
  observe(sessionKey: null | string, messages: readonly SpokenReplyMessage[], away?: boolean): void
  /** May the turn owning `assistantId` be spoken? `pending`: its reply is streaming now. */
  admits(messages: readonly SpokenReplyMessage[], assistantId: string, pending: boolean): boolean
  /** Why `admits` answers as it does, for the desktop log. */
  explain(messages: readonly SpokenReplyMessage[], assistantId: string): string
}

export interface SessionBaseline {
  key: null | string
  /** Newest user row present at entry; undefined until the first non-empty transcript. */
  floor?: number
  /** Owner turns (uid, else row) whose reply was seen streaming in this window. */
  live: Set<number | string>
  /** `messageUid`s of the user rows present at entry. In-place compaction gives rows fresh, higher
   *  ids but keeps the uid, so by row id alone an old turn would look new. */
  entryUids?: Set<string>
  /** The newest turn's stored reply at entry (see `replyKey`). */
  entryReply?: number | string
}

/** What stays the same for one stored reply: the uid of its last text, else its row, else its id. */
const replyKey = (reply: SpokenReplyMessage): number | string => spokenUid(reply) ?? reply.rowId ?? reply.id

const isReply = (message: SpokenReplyMessage) => message.role === 'assistant' && !message.hidden

/** The last reply bubble of the turn `owner` opens. A turn grows at its end, so this one tells whether
 *  anything was added to it. */
function lastReplyOf(messages: readonly SpokenReplyMessage[], owner: SpokenReplyMessage): SpokenReplyMessage | undefined {
  const start = messages.indexOf(owner) + 1
  const end = messages.findIndex((message, index) => index >= start && message.role === 'user')

  return messages.slice(start, end < 0 ? undefined : end).findLast(isReply)
}

/** The newest turn's reply, when it is stored and finished. */
function storedNewestReply(messages: readonly SpokenReplyMessage[]): number | string | undefined {
  const owner = messages.findLast(message => message.role === 'user')
  const reply = owner && lastReplyOf(messages, owner)

  return reply?.rowId !== undefined && !reply.pending && !isLiveTailReplyId(reply.id) ? replyKey(reply) : undefined
}

function newestUserRow(messages: readonly SpokenReplyMessage[]): number {
  let newest = 0

  for (const message of messages) {
    if (message.role === 'user' && typeof message.rowId === 'number' && message.rowId > newest) {
      newest = message.rowId
    }
  }

  return newest
}

/** Every session's baseline seen in this app run, shared by every pane (see header). */
const remembered = new Map<string, SessionBaseline>()

export function createLiveTurnGate(
  memory: Map<string, SessionBaseline> = remembered,
  readsUnheard: () => boolean = () => true
): LiveTurnGate {
  let session: SessionBaseline = { key: null, live: new Set() }

  return {
    observe(sessionKey, messages, away = false) {
      if (away && !readsUnheard()) {
        session = { key: sessionKey, live: new Set() }
      } else if (sessionKey !== session.key) {
        const newChatGotItsId = session.key === null && session.floor !== undefined

        session = newChatGotItsId
          ? { ...session, key: sessionKey }
          : ((sessionKey !== null && readsUnheard() && memory.get(sessionKey)) || { key: sessionKey, live: new Set() })
      }

      if (session.floor === undefined && messages.length > 0) {
        session.floor = newestUserRow(messages)
        session.entryReply = storedNewestReply(messages)
        session.entryUids = new Set(
          messages.flatMap(message => (message.role === 'user' && message.messageUid ? [message.messageUid] : []))
        )
      }

      if (session.key !== null && session.floor !== undefined) {
        memory.set(session.key, session)
      }
    },

    admits(messages, assistantId, pending) {
      const owner = owningUserTurn(messages, assistantId)

      if (!owner) {
        return false
      }

      const row = owner.rowId

      if (typeof row !== 'number') {
        return isTransientUserMessageId(owner.id)
      }

      const key = owner.messageUid ?? row

      if (pending) {
        session.live.add(key)
      }

      if (session.live.has(key)) {
        return true
      }

      const reply = lastReplyOf(messages, owner)

      if (!readsUnheard() && reply && session.entryReply === replyKey(reply)) {
        return false
      }

      // The newest turn is eligible: a reply that finished while you were elsewhere, or before
      // a restart, is read when you open the chat. The ledger still never repeats what was heard.
      if (owner.id === messages.findLast(message => message.role === 'user')?.id) {
        return true
      }

      // Present at entry under its uid: history, whatever row id a compaction gave it since.
      if (owner.messageUid && session.entryUids?.has(owner.messageUid)) {
        return false
      }

      return session.floor !== undefined && row > session.floor
    },
    explain(messages, assistantId) {
      const owner = owningUserTurn(messages, assistantId)

      if (!owner) {
        return 'owner=none'
      }

      const key = owner.messageUid ?? owner.rowId

      return [
        `session=${session.key ?? '-'}`,
        `owner=${owner.id}`,
        `row=${owner.rowId ?? '-'}`,
        `uid=${owner.messageUid ?? '-'}`,
        `floor=${session.floor ?? '-'}`,
        `entryReply=${session.entryReply ?? '-'}`,
        `live=${key !== undefined && session.live.has(key)}`,
        `atEntry=${Boolean(owner.messageUid && session.entryUids?.has(owner.messageUid))}`,
        `liveCount=${session.live.size}`
      ].join(' ')
    }
  }
}
