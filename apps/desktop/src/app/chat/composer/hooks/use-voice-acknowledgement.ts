import { atom, type ReadableAtom } from 'nanostores'
import { useRef } from 'react'

import {
  createVoiceAckGate,
  type VoiceAckGate,
  type VoiceAckKind,
  type VoiceAckPhase
} from '@/lib/voice-acknowledgement'
import type { VoiceProgressKind } from '@/lib/voice-progress'

interface VoiceAcknowledgementOptions {
  activeTool: () => null | string
  copy: () => Record<VoiceAckKind, string>
  hasReplyText: () => boolean
  /** The progress lines said while a long tool runs, by kind. */
  progressCopy: () => Record<VoiceProgressKind, string>
  /** The line confirming words that joined the running turn ("Got it."). */
  steerCopy: () => string
  speak: (text: string) => Promise<unknown>
}

interface VoiceAcknowledgement {
  gate: VoiceAckGate
  /** The gate's phase, for the thinking blips. An atom, not state: a phase change mid-barge
   *  must not re-render the conversation loop. */
  $phase: ReadableAtom<VoiceAckPhase>
}

/** One acknowledgement gate for the conversation (lib/voice-acknowledgement.ts). The options
 *  are read at call time through a ref: the gate outlives the render that created it. */
export function useVoiceAcknowledgement(options: VoiceAcknowledgementOptions): VoiceAcknowledgement {
  const optionsRef = useRef(options)
  optionsRef.current = options
  const ackRef = useRef<null | VoiceAcknowledgement>(null)

  if (!ackRef.current) {
    const $phase = atom<VoiceAckPhase>('idle')

    const gate = createVoiceAckGate({
      activeTool: () => optionsRef.current.activeTool(),
      hasReplyText: () => optionsRef.current.hasReplyText(),
      onPhase: phase => $phase.set(phase),
      speak: kind => optionsRef.current.speak(optionsRef.current.copy()[kind]),
      speakProgress: kind => optionsRef.current.speak(optionsRef.current.progressCopy()[kind]),
      speakSteer: () => optionsRef.current.speak(optionsRef.current.steerCopy())
    })

    ackRef.current = { $phase, gate }
  }

  return ackRef.current
}
