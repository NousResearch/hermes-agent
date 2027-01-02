// Whether a listening take is worth sending to speech-to-text, and the wake
// handoff lease that replaces a take's microphone. Extracted from
// use-voice-conversation.ts so the hook stays within its line budget.

import type { WakeUtteranceLease } from '@/lib/wake-audio-handoff'

import type { MicRecording } from './use-mic-recorder'

/** A take whose level meter died is sent to STT (the meter can't say whether
 *  it heard speech) unless it is shorter than this. */
export const METER_FAILURE_MIN_CLIP_MS = 750

/** Back-to-back takes with a dead meter mean the device isn't recovering;
 *  stop and say so rather than re-arm forever. */
export const METER_FAILURE_LIMIT = 2

/** `heardSpeech` comes from the level meter alone. When the meter died
 *  (AudioContext device error) it is unknown, not false — let STT judge the
 *  clip instead of silently dropping the turn (#75329). */
export function isTranscribable(result: MicRecording | null, forceTranscribe: boolean): result is MicRecording {
  if (!result) {
    return false
  }

  return (
    result.heardSpeech ||
    forceTranscribe ||
    (Boolean(result.meterFailed) && result.durationMs >= METER_FAILURE_MIN_CLIP_MS)
  )
}

/** First-utterance wake handoff lease for this take, when the offer is still
 *  live. The provider is single-consumption: call it once per listening start. */
export function offeredWakeLease(provider?: () => WakeUtteranceLease | null): WakeUtteranceLease | undefined {
  const lease = provider?.() ?? undefined

  return lease && lease.state === 'offered' ? lease : undefined
}
