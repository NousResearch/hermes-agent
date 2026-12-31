/**
 * Where a Library item came from: the request that asked for it, the reply that delivered it and
 * everything else that same request made. Read from the item's own chat when its details open, on the
 * machine and profile that own it, and never stored: the item index keeps extracted records only.
 */
import {
  ARTIFACT_MESSAGE_PAGE_SIZE,
  type ArtifactRecord,
  collectArtifactsForSession,
  loadArtifactPageWithFallback
} from '@/app/artifacts/artifact-utils'
import type { IndexedChat } from '@/app/artifacts/item-index-snapshot'
import { getSessionMessages } from '@/hermes'
import { type ChatMessage, chatMessageText, toChatMessages } from '@/lib/chat-messages'
import type { SessionInfo, SessionMessage } from '@/types/hermes'

export interface ItemSource {
  /** What the user asked; null when nothing the user wrote started the turn (a scheduled run). */
  request: null | { hasAttachments: boolean; rowId?: number; text: string }
  /** The reply that delivered the item: its words without the file tags, and its transcript row. */
  reply: null | { rowId?: number; text: string }
  /** The tool whose result first named the item. */
  toolName: string
  /** The other items made for the same request, in the order they were made. */
  related: ArtifactRecord[]
}

/** A file or image tag as the chat renders it: a link the details list below as an item instead. */
const MEDIA_LINK_RE = /!?\[[^\]]*\]\(#media:[^)]*\)/g

const rowIdOf = (message: SessionMessage) => message.row_id ?? (typeof message.id === 'number' ? message.id : undefined)

/** The user's own message in this row; notices and mid-turn corrections do not start a request. */
function requestOf(message: SessionMessage): ChatMessage | undefined {
  if (message.role !== 'user' || message.display_kind === 'steer') {
    return undefined
  }

  return toChatMessages([message]).find(
    shown =>
      shown.role === 'user' &&
      !shown.legacyProcessNotice &&
      Boolean(chatMessageText(shown).trim() || shown.attachmentRefs?.length)
  )
}

const replyText = (message: ChatMessage) =>
  chatMessageText(message)
    .replace(MEDIA_LINK_RE, '')
    .replace(/\n\s*\n/g, '\n\n')
    .trim()

/** The bubble that carries row `producer` of `turn`: its own, else the first one after it (a tool's
 *  result shows inside the reply that follows), else the turn's last. */
function deliveringReply(turn: readonly SessionMessage[], producer: number): ChatMessage | undefined {
  const order = new Map(turn.map((message, index) => [rowIdOf(message), index]))
  const replies = toChatMessages([...turn]).filter(message => message.role === 'assistant')

  return replies.find(message => (order.get(message.rowId) ?? -1) >= producer) ?? replies.at(-1)
}

function sourceOfTurn(
  item: ArtifactRecord,
  session: SessionInfo,
  turn: SessionMessage[],
  producer: number
): ItemSource {
  const request = turn[0] && requestOf(turn[0])
  const reply = deliveringReply(turn, producer)
  const made = turn[producer]!

  return {
    request: request
      ? {
          hasAttachments: Boolean(request.attachmentRefs?.length),
          rowId: rowIdOf(turn[0]!),
          text: chatMessageText(request).trim()
        }
      : null,
    reply: reply ? { rowId: reply.rowId, text: replyText(reply) } : null,
    toolName: made.role === 'tool' ? (made.tool_name || made.name || '').trim() : '',
    related: collectArtifactsForSession(session, turn).filter(other => other.id !== item.id)
  }
}

/** Walk the item's chat, oldest first and one page at a time, to the message that first named it
 *  (the one the index dates it by), then to the end of that turn. Null when the chat no longer has it. */
export async function loadItemSource(
  item: ArtifactRecord,
  chat: IndexedChat | undefined,
  signal: AbortSignal
): Promise<ItemSource | null> {
  const profile = chat?.profile ?? item.profile ?? 'default'
  // Read the chat on the machine that owns it. An explicit `local` must stay on this computer: an
  // unnamed scope would follow whichever gateway is active. Only a chat the index no longer has
  // leaves the owner unknown.
  const scope = chat ? { connectionId: chat.connectionId, profile } : profile
  const session = { id: item.sessionId, profile: item.profile, title: chat?.title ?? item.sessionTitle } as SessionInfo
  let turn: SessionMessage[] = []
  let producer = -1
  let offset = 0
  let pageSize = ARTIFACT_MESSAGE_PAGE_SIZE

  while (true) {
    const loaded = await loadArtifactPageWithFallback(
      session,
      (row, page) => getSessionMessages(row.id, scope, { ...page, includeCompacted: true, order: 'oldest' }),
      offset,
      pageSize
    )

    signal.throwIfAborted()
    pageSize = loaded.pageSize

    const { messages, pagination } = loaded.page

    for (const message of messages) {
      if (requestOf(message)) {
        if (producer >= 0) {
          return sourceOfTurn(item, session, turn, producer)
        }

        turn = []
      }

      turn.push(message)

      if (producer < 0 && collectArtifactsForSession(session, [message]).some(made => made.id === item.id)) {
        producer = turn.length - 1
      }
    }

    offset += messages.length

    // A backend without pagination answered with the whole transcript.
    if (!pagination || messages.length === 0 || messages.length < pagination.limit) {
      return producer >= 0 ? sourceOfTurn(item, session, turn, producer) : null
    }
  }
}
