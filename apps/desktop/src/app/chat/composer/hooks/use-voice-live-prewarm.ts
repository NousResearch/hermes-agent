import { useStore } from '@nanostores/react'
import { useCallback, useEffect } from 'react'

import { type ChatMessage, chatMessageText } from '@/lib/chat-messages'
import { type LiveHistoryMessage, toLiveHistory } from '@/lib/voice-live'
import { $voiceLiveStatus, claimVoiceLiveStatus, prewarmVoiceLive } from '@/store/voice-live'

import { useComposerScope } from '../scope'

/** A chat's recent text turns, as the live voice model's startup history. */
export function chatLiveHistory(messages: ChatMessage[]): LiveHistoryMessage[] {
  return toLiveHistory(
    messages
      .filter(m => !m.hidden && (m.role === 'user' || m.role === 'assistant'))
      .map(m => ({ role: m.role as 'assistant' | 'user', text: chatMessageText(m) }))
  )
}

/**
 * Prewarm the next voice call's session grant for this composer's chat and
 * owner: once when the start button shows (and the engine status is known),
 * and again on hover/focus, which also points the engine status at this owner. The grant cache makes repeats free, so the
 * returned callback can go straight on `onPointerEnter`/`onFocus`.
 */
export function useVoiceLivePrewarm(enabled: boolean): () => void {
  const { $messages, connectionId, profile } = useComposerScope()
  const status = useStore($voiceLiveStatus)

  const prewarm = useCallback(() => {
    if (enabled) {
      prewarmVoiceLive({ connectionId, profile }, () => chatLiveHistory($messages.get()))
    }
  }, [$messages, connectionId, enabled, profile])

  useEffect(() => {
    if (status) {
      prewarm()
    }
  }, [prewarm, status])

  // The press reads the shared status: make it this composer's agent's first.
  return useCallback(() => {
    claimVoiceLiveStatus({ connectionId, profile })
    prewarm()
  }, [connectionId, prewarm, profile])
}
