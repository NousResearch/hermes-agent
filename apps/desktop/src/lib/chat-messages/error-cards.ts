import { errorSurfaceRouteLeft, type SessionRoute } from '@/lib/error-surface'

import type { ChatMessage } from './types'

const isVisibleUser = (message: ChatMessage): boolean => message.role === 'user' && !message.hidden

const isFailedCard = (message: ChatMessage): boolean =>
  message.role === 'assistant' && !message.hidden && Boolean(message.error)

const hasContent = (message: ChatMessage): boolean => message.parts.length > 0

// One shed copy per stored row, so a streamed delta elsewhere in the transcript
// does not hand the runtime repository a fresh object (and a re-normalize) for it.
const shedCopies = new WeakMap<ChatMessage, ChatMessage>()

function shedError(message: ChatMessage): ChatMessage {
  let copy = shedCopies.get(message)

  if (!copy) {
    copy = { ...message, error: undefined, errorSurface: undefined, pending: false }
    shedCopies.set(message, copy)
  }

  return copy
}

// A finished reply with visible words: proof the chat got past an earlier failure.
const isCompletedReply = (message: ChatMessage): boolean =>
  message.role === 'assistant' &&
  !message.hidden &&
  !message.error &&
  !message.pending &&
  !message.interim &&
  !message.interrupted &&
  !message.recovered &&
  message.durableComplete !== false &&
  message.parts.some(part => part.type === 'text' && part.text.trim().length > 0)

const resolvedCopies = new WeakMap<ChatMessage, ChatMessage>()

// The failure stays in the transcript as history (one muted line), without the live card's
// Retry / dismiss, because a later reply already went through.
function resolveError(message: ChatMessage): ChatMessage {
  let copy = resolvedCopies.get(message)

  if (!copy) {
    copy = {
      ...shedError(message),
      resolvedError: { error: message.error ?? '', ...(message.errorSurface ? { surface: message.errorSurface } : {}) }
    }
    resolvedCopies.set(message, copy)
  }

  return copy
}

/**
 * The error cards this transcript should still paint as live. A failed turn's card
 * is the way forward for the conversation's latest turn on the route that failed;
 * it is history once the user sent a later turn, or switched off that route. A card
 * with no later prompt but a later completed reply (a hidden wake, or the same turn
 * recovering after the user fixed the cause) is resolved: it stays as one muted line
 * (`resolvedError`) with no Retry or dismiss. The
 * stored failed-turn notice ("Your request was not processed…") stays as the
 * record either way.
 *
 * View-only: the session state keeps `error` on these rows, because the
 * backend-facing user-ordinal space (`isFailedUserTurn`) and the refresh merge
 * (`preserveLocalAssistantErrors`) read it. Returns `messages` itself when no card
 * retires, so the runtime repository's identity cache stays warm.
 *
 * `latestUser` is the conversation's newest visible prompt (the live store's tail),
 * because `messages` may be an older display page that stops before it. A later
 * prompt counts only on proof: one in `messages`, or a stored row id after the
 * row of the prompt the card answers. Without proof (a receipt still pending) the
 * card stays.
 */
export function retireSupersededErrorCards(
  messages: ChatMessage[],
  route: SessionRoute,
  latestUser?: ChatMessage
): ChatMessage[] {
  const lastUserIndex = messages.findLastIndex(isVisibleUser)
  const lastReplyIndex = messages.findLastIndex(isCompletedReply)
  const latestRow = latestUser?.rowId
  let askedRow: number | undefined
  let retired: ChatMessage[] | null = null

  for (let index = 0; index < messages.length; index += 1) {
    const message = messages[index]

    if (isVisibleUser(message)) {
      askedRow = message.rowId
    }

    const turnRow = askedRow ?? message.rowId
    const laterPrompt =
      index < lastUserIndex || (latestRow !== undefined && turnRow !== undefined && latestRow > turnRow)
    const failedCard = isFailedCard(message)
    const stale = failedCard && (laterPrompt || errorSurfaceRouteLeft(message.errorSurface, route))
    // No later prompt (a hidden wake or the same turn recovered), but a later reply went
    // through: the failure is history. A card after the newest reply stays live.
    const resolved = failedCard && !stale && index < lastReplyIndex && message.errorSurface?.code === 'rate_limit'

    if ((stale || resolved) && !retired) {
      retired = messages.slice(0, index)
    }

    if (!retired) {
      continue
    }

    if (resolved) {
      retired.push(resolveError(message))
    } else if (!stale) {
      retired.push(message)
    } else if (hasContent(message)) {
      retired.push(shedError(message))
    }
  }

  return retired ?? messages
}
