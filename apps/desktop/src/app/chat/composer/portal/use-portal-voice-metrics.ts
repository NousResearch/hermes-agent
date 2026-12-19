import { useStore } from '@nanostores/react'
import { useEffect, useRef } from 'react'

import { $wakeDetectedCount } from '@/lib/wake-indicator'
import { recordFeatureUse } from '@/store/desktop-metrics'
import { $voicePlayback } from '@/store/voice-playback'
import { $wakeWord } from '@/store/wake-word'

/**
 * Voice adoption, reported from the redesign composer only (classic's rows stay exactly as they
 * were). All four are feature_use areas, which the metrics store latches once per UTC day, so
 * "while active/enabled" needs no extra bookkeeping here.
 */
// A detection can land while the composer is unmounted (Settings, Routines). A ref seeded at mount
// would swallow it, so the last-seen counter outlives the component.
let lastSeenWakeDetection = 0

export function usePortalVoiceMetrics({ autoSpeak }: { autoSpeak: boolean }): void {
  const wake = useStore($wakeWord)
  const wakeDetected = useStore($wakeDetectedCount)
  const playback = useStore($voicePlayback)
  const seenWake = useRef(lastSeenWakeDetection)
  const seenPlayback = useRef(0)

  useEffect(() => {
    if (wake.enabled || wake.listening) {
      recordFeatureUse('voice_wake_word_on')
    }
  }, [wake.enabled, wake.listening])

  useEffect(() => {
    if (autoSpeak) {
      recordFeatureUse('voice_read_aloud_on')
    }
  }, [autoSpeak])

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- local, non-atom bookkeeping (waveform smoothing / rotation cursor / metric edge)
  useEffect(() => {
    if (wakeDetected > seenWake.current) {
      recordFeatureUse('voice_wake_word_fired')
      seenWake.current = wakeDetected
      lastSeenWakeDetection = wakeDetected
    }

    seenWake.current = wakeDetected
    lastSeenWakeDetection = wakeDetected
  }, [wakeDetected])

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- local, non-atom bookkeeping (waveform smoothing / rotation cursor / metric edge)
  useEffect(() => {
    // `sequence` increments per playback and is published on BOTH 'preparing' and 'speaking' with
    // the same value, so the edge must be the transition TO speaking of a NEW sequence — and only
    // for Read Aloud, never the Talk-to-Hermes voice conversation.
    const started =
      playback.source === 'read-aloud' &&
      playback.status === 'speaking' &&
      playback.sequence !== seenPlayback.current

    if (started) {
      seenPlayback.current = playback.sequence
      recordFeatureUse('voice_read_aloud_played')
    }
  }, [playback.sequence, playback.source, playback.status])
}
