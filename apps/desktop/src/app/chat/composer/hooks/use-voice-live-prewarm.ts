import { useCallback, useEffect } from 'react'

import { type ChatMessage, chatMessageText } from '@/lib/chat-messages'
import { type LiveHistoryMessage, toLiveHistory } from '@/lib/voice-live'
import { prewarmVoiceLive } from '@/store/voice-live'

import { useComposerScope } from '../scope'

import { useVoiceLiveStatus } from './use-voice-live-status'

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
 * and again on hover/focus. The grant cache makes repeats free, so the
 * returned callback can go straight on `onPointerEnter`/`onFocus`.
 */
export function useVoiceLivePrewarm(enabled: boolean): () => void {
  const { $messages, connectionId, profile } = useComposerScope()
  // This owner's status: the effect warms the engine THIS composer's next press starts.
  const status = useVoiceLiveStatus()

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

  return prewarm
}
