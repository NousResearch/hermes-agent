import { TranscriptTooLargeError } from '@/api/sessions'
import type { Translations } from '@/i18n/types'
import { type ChatMessage, messageRowIds } from '@/lib/chat-messages'

import { type BranchMessage, selectBranchMessages, toBranchMessages } from './utils'

/**
 * The durable row a message-level branch keeps through: the highest row id the selected bubble
 * shows. An assistant bubble folds several rows (tool-call turns, then its answer), and each
 * text part keeps the row it came from, so the bubble's own `rowId` (its FIRST row) would cut the
 * answer off. The authority pulls in the tool results that directly answer an assistant boundary.
 * Undefined when the bubble has no durable row yet (an optimistic, unsettled message).
 */
export function branchThroughRowId(messages: readonly BranchMessage[]): number | undefined {
  const source = messages.at(-1)?.source
  const ids = source ? messageRowIds(source) : []

  return ids.length ? Math.max(...ids) : undefined
}

/**
 * The transcript a message-level branch copies. A live bubble resolves against the
 * loaded transcript (selectBranchMessages). A history-page bubble is not in it: the
 * page is a display window, so its branch is the full transcript through the bubble
 * that shows the clicked bubble's last durable row (`historyRowId`). The page can fold
 * a long turn at another row than the full read, so the row is looked up among every
 * row a bubble shows. No full transcript or no bubble showing the row means nothing to
 * branch: a page position or the live prefix would copy a different conversation.
 */
export function selectMessageBranch(
  messages: ChatMessage[],
  authoritativeMessages: ChatMessage[] | null,
  messageId: string | undefined,
  historyRowId?: null | number
): BranchMessage[] {
  if (!messageId) {
    return []
  }

  if (historyRowId === undefined) {
    return selectBranchMessages(messages, authoritativeMessages, messageId)
  }

  const transcript = authoritativeMessages ?? []
  const index =
    historyRowId === null ? -1 : transcript.findIndex(message => messageRowIds(message).includes(historyRowId))

  return index < 0 ? [] : toBranchMessages(transcript.slice(0, index + 1))
}

type NothingToBranchCopy = Pick<
  Translations['desktop'],
  'branchHistoryMissing' | 'branchHistoryTooLarge' | 'branchHistoryUnreadable' | 'branchNoText'
>

/**
 * Why a message-level branch found nothing, for its warning. A live bubble falls back to the
 * loaded transcript, so only an empty bubble ends here. A history-page bubble needs the full
 * transcript: the read hit the safe-load cap, failed, or holds no bubble showing the row.
 */
export function noBranchText(
  copy: NothingToBranchCopy,
  historyRowId: null | number | undefined,
  transcriptReadError: unknown
): string {
  if (historyRowId === undefined) {
    return copy.branchNoText
  }

  if (transcriptReadError instanceof TranscriptTooLargeError) {
    return copy.branchHistoryTooLarge
  }

  return transcriptReadError ? copy.branchHistoryUnreadable : copy.branchHistoryMissing
}
