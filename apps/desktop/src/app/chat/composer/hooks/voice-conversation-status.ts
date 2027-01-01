import { useStore } from '@nanostores/react'
import { computed } from 'nanostores'

import { $voicePlayback } from '@/store/voice-playback'

/** `blocked`: the reply waits for the tap that lets the browser play it, so nobody is talking yet. */
export type ConversationStatus = 'blocked' | 'idle' | 'listening' | 'transcribing' | 'thinking' | 'speaking'

/** The call's own phase; `blocked` is only how it shows. */
export type CallPhase = Exclude<ConversationStatus, 'blocked'>

const $replyBlocked = computed($voicePlayback, playback => playback.status === 'blocked')

export function useShownStatus(phase: CallPhase): ConversationStatus {
  const replyBlocked = useStore($replyBlocked)

  return replyBlocked && phase === 'speaking' ? 'blocked' : phase
}

/** Playback options for a reply spoken in parts: each part knows whether an earlier one was heard. */
export function spokenParts(onFirstAudio: () => void) {
  let heardBefore = false

  return () => ({
    heardBefore,
    onFirstAudio: () => {
      heardBefore = true
      onFirstAudio()
    }
  })
}
