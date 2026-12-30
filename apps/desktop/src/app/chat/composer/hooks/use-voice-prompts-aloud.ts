import { type RefObject, useCallback, useEffect, useRef } from 'react'

import type { OwnerScope } from '@/api/client'
import { playSpeechText } from '@/lib/voice-playback'
import { $voicePlayback } from '@/store/voice-playback'
import type { VoicePrompts } from '@/store/voice-prompts'

/** How often a voice conversation looks for a card (clarify, approval) to ask aloud. */
const VOICE_PROMPT_POLL_MS = 300

interface VoicePromptsAloudOptions {
  ackGate: { stopWatching: () => void }
  enabled: boolean
  ownerRef: RefObject<OwnerScope>
  voicePrompts?: VoicePrompts
}

/** Asks a card the turn is blocked on out loud, once, between other speech. Returns the check
 *  whether an utterance answers the card just asked: true when it did (nothing else may use it). */
export function useVoicePromptsAloud({ ackGate, enabled, ownerRef, voicePrompts }: VoicePromptsAloudOptions) {
  const voicePromptsRef = useRef(voicePrompts)
  voicePromptsRef.current = voicePrompts
  // The card asked aloud (its key): the next utterance answers it.
  const askedPromptRef = useRef<null | string>(null)

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- records which card was asked (a key), not an atom mirror
  useEffect(() => {
    if (!enabled) {
      return undefined
    }

    const timer = window.setInterval(() => {
      const prompts = voicePromptsRef.current
      const prompt = prompts?.pending() ?? null

      if (!prompts || !prompt || prompt.key === askedPromptRef.current || $voicePlayback.get().status === 'speaking') {
        return
      }

      askedPromptRef.current = prompt.key
      ackGate.stopWatching()
      void playSpeechText(prompts.speech(prompt), { ...ownerRef.current, source: 'voice-conversation' })
    }, VOICE_PROMPT_POLL_MS)

    return () => window.clearInterval(timer)
  }, [ackGate, enabled, ownerRef])

  return useCallback(async (transcript: string): Promise<boolean> => {
    const prompts = voicePromptsRef.current
    const prompt = prompts?.pending() ?? null

    if (!prompts || !prompt || prompt.key !== askedPromptRef.current) {
      return false
    }

    return prompts.answer(prompt, transcript).catch(() => false)
  }, [])
}
