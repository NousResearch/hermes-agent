import { atom, type ReadableAtom } from 'nanostores'
import { useRef } from 'react'

import {
  createVoiceAckGate,
  type VoiceAckGate,
  type VoiceAckKind,
  type VoiceAckPhase
} from '@/lib/voice-acknowledgement'
import { markVoiceTiming } from '@/lib/voice-timing'

let turnCounter = 0

/** Per-turn latency marks (lib/voice-timing.ts) for one voice conversation. `begin`
 *  opens a new turn id at the end of the user's speech; `mark` stamps the current one. */
export function useVoiceTurnTiming() {
  const turnIdRef = useRef('')

  const timing = useRef({
    begin: () => {
      turnCounter += 1
      turnIdRef.current = `voice-${Date.now().toString(36)}-${turnCounter}`
    },
    mark: (stage: string) => {
      if (turnIdRef.current) {
        markVoiceTiming(turnIdRef.current, stage)
      }
    }
  })

  return timing.current
}

interface VoiceAcknowledgementOptions {
  activeTool: () => null | string
  copy: () => Record<VoiceAckKind, string>
  hasReplyText: () => boolean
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
      speak: kind => optionsRef.current.speak(optionsRef.current.copy()[kind])
    })

    ackRef.current = { $phase, gate }
  }

  return ackRef.current
}
