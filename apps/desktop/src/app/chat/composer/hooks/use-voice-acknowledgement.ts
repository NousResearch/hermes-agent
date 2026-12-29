import { atom, type ReadableAtom } from 'nanostores'
import { useEffect, useRef } from 'react'

import { startThinkingSound, stopThinkingSound } from '@/lib/thinking-sound'
import {
  createVoiceAckGate,
  type VoiceAckGate,
  type VoiceAckKind,
  type VoiceAckPhase
} from '@/lib/voice-acknowledgement'
import type { VoiceProgressKind } from '@/lib/voice-progress'
import { $voicePlayback } from '@/store/voice-playback'

interface VoiceAcknowledgementOptions {
  activeTool: () => null | string
  copy: () => Record<VoiceAckKind, string>
  hasReplyText: () => boolean
  /** The progress lines said while a long tool runs, by kind: its first line and the one that
   *  follows it, so the same words are never said twice in a row. */
  progressCopy: () => Record<VoiceProgressKind, readonly [string, string]>
  /** The line confirming words that joined the running turn ("Got it, adding that."). */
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
      speakProgress: (kind, later) => optionsRef.current.speak(optionsRef.current.progressCopy()[kind][later ? 1 : 0]),
      speakSteer: () => optionsRef.current.speak(optionsRef.current.steerCopy())
    })

    ackRef.current = { $phase, gate }
  }

  return ackRef.current
}

// Ambient "thinking" sound: while the agent works (status 'thinking') no
// audio flows, which reads as dead air mid-conversation. Calm bubble blips
// fill the gap; they stop the INSTANT speech starts, the mic re-arms, or the
// conversation ends. Gated by voice.thinking_sound + the shared sound mute.
// They wait for the acknowledgement's decision and never follow a spoken one:
// "Checking that now." then blips would be two fillers for one wait.
export function useVoiceThinkingSound(
  $ackPhase: ReadableAtom<VoiceAckPhase>,
  enabled: boolean,
  muted: boolean,
  status: string
): void {
  useEffect(() => {
    if (!enabled || muted || (status !== 'thinking' && status !== 'speaking')) {
      stopThinkingSound()

      return undefined
    }

    // 'speaking' starts with the reply's first text; the blips hold until its audio does.
    const follow = () =>
      $ackPhase.get() === 'skipped' && (status === 'thinking' || $voicePlayback.get().status !== 'speaking')
        ? startThinkingSound()
        : stopThinkingSound()

    follow()
    const unsubscribePlayback = $voicePlayback.listen(follow)
    const unsubscribePhase = $ackPhase.listen(follow)

    return () => {
      unsubscribePlayback()
      unsubscribePhase()
      stopThinkingSound()
    }
  }, [$ackPhase, enabled, muted, status])
}
