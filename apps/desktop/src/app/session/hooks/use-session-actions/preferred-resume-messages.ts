/** Which transcript a finished cold resume shows, from what is on screen, the history page and the resume reply. */

import { type ChatMessage, toChatMessages } from '@/lib/chat-messages'
import type { SessionMessage, SessionResumeResult } from '@/types/hermes'

import { paintedWithLiveTurn } from './late-history'
import { liveTurnSettledDuringResume, reconcileAuthoritativeChatMessages, reconcileAuthoritativeMessages } from './resume-reconcile'
import { chatMessageArraysEquivalent, dedupeInflightUserAgainstTranscript, overlayConcurrentMessageChanges, preserveLocalPendingTurnMessages, removeRepresentedLocalLiveProjection } from './utils'

interface PreferredResumeInput {
  authoritative: boolean | undefined
  currentMessages: ChatMessage[]
  hasLiveProjection: boolean
  historyLate: boolean
  localSnapshot: ChatMessage[]
  pageRows: SessionMessage[] | undefined
  /** The history page was read and belongs to the resumed session. */
  pageServes: boolean
  resumed: SessionResumeResult
  resumeStartedAt: number
  resumeStartMessages: ChatMessage[]
  /** A re-resume of the chat already on screen. */
  sameSelected: boolean
  transcript: ChatMessage[] | null
}

export function preferredResumeMessages(input: PreferredResumeInput): ChatMessage[] {
  const { currentMessages, hasLiveProjection, historyLate, localSnapshot, pageServes, resumed, transcript } = input

  if (
    (input.authoritative && resumed.messages.length === 0 && !hasLiveProjection) ||
    // A reply the live stream settled during the RPC is newer than this snapshot (resume-reconcile.ts).
    liveTurnSettledDuringResume(resumed, input.resumeStartedAt, input.sameSelected)
  ) {
    return currentMessages
  }

  if (historyLate) {
    return paintedWithLiveTurn(currentMessages, resumed)
  }

  if (pageServes && !hasLiveProjection) {
    return localSnapshot
  }

  if (pageServes && transcript) {
    // An omitted-messages resume has no anchor row, so the dedupe helper returns
    // the live projection unchanged and it is grafted onto the page.
    const resumedMessages = reconcileAuthoritativeChatMessages(
      transcript,
      removeRepresentedLocalLiveProjection(currentMessages, resumed),
      dedupeInflightUserAgainstTranscript(transcript, toChatMessages(resumed.messages), resumed),
      input.pageRows
    )

    const withConcurrentChanges = overlayConcurrentMessageChanges(resumedMessages, localSnapshot, currentMessages)

    return chatMessageArraysEquivalent(currentMessages, withConcurrentChanges) ? currentMessages : withConcurrentChanges
  }

  const previousMessages = input.sameSelected
    ? preserveLocalPendingTurnMessages(currentMessages, input.resumeStartMessages)
    : currentMessages

  const resumedMessages = reconcileAuthoritativeMessages(resumed.messages, previousMessages, resumed)

  return chatMessageArraysEquivalent(currentMessages, resumedMessages) ? currentMessages : resumedMessages
}
