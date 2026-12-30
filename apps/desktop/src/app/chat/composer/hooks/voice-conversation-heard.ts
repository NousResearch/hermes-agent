// Whether what the microphone heard was the user at all: the reply's own sound, a noise
// speech-to-text wrote a caption for, or their words.

import { audibleSpeechBetween } from '@/lib/voice-audible-speech'
import { DOUBT_SOUND_MS } from '@/lib/voice-barge-in'
import { PRE_ROLL_MS } from '@/lib/voice-shared-mic'
import { saysMoreThanWasHeard } from '@/lib/voice-silent-take'
import { isVoiceStopCommand } from '@/lib/voice-stop-word'
import { isTtsEcho, MIN_FRAGMENT_LENGTH_FOR_ECHO } from '@/lib/voice-tts-echo'

import type { MicRecording } from './use-mic-recorder'
import type { ListenTake } from './voice-conversation-listener'

/** A listening take that opens this soon after a reply finished playing can
 *  still hear it: speaker latency (Bluetooth, the OS mixer) and room reverb
 *  keep the reply's last words audible after playback reports done. Such a
 *  take is checked against that reply with the barge-in echo guard. */
const POST_PLAYBACK_ECHO_WINDOW_MS = 3_000

/** A take whose transcript is reply audio that was audible just before the
 *  take heard it (its tail over speakers), not something the user said. Only
 *  text whose playback actually started counts (voice-audible-speech), and
 *  the window is measured from when speech was captured, not when the mic
 *  opened: an answer given 8 s into a take is the user's, whatever it says. */
function heardOwnReply(transcript: string, take: MicRecording, takeEndedAt: number) {
  // A short answer is never treated as echo here, even when the reply was the
  // same word ("Yes." → "yes"): that is a genuine reply, not the tail.
  if (transcript.trim().length < MIN_FRAGMENT_LENGTH_FOR_ECHO) {
    return false
  }

  // Unknown onset (dead meter, forced take): only a take that ENDED inside
  // the window is certain to have been captured inside it.
  const heardAt = take.speechStartedAt ?? takeEndedAt
  const audible = audibleSpeechBetween(heardAt - POST_PLAYBACK_ECHO_WINDOW_MS, heardAt)

  return Boolean(audible) && isTtsEcho(transcript, audible)
}

/** The transcript holds more words than the take has sound for: a caption speech-to-text made up for
 *  a noise. A live-STT take also heard the pre-roll from before it opened. */
function heardNobody(transcript: string, result: MicRecording, take: ListenTake | null): boolean {
  const preRollMs = take?.timing.stt === 'stream' ? PRE_ROLL_MS : 0

  return saysMoreThanWasHeard(transcript, result.soundMs === undefined ? undefined : result.soundMs + preRollMs)
}

/** A short sound over the reply was the user after all: words that fit into it and that the reply
 *  did not say just then. A stop command always counts. */
export function isDoubtAnswered(heard: string, spoken: string): boolean {
  const words = heard.trim().toLowerCase().replace(/[\s.,!?]+$/, '')

  if (isVoiceStopCommand(heard)) {
    return true
  }

  return (
    words !== '' &&
    !spoken.toLowerCase().includes(words) &&
    !isTtsEcho(heard, spoken) &&
    !saysMoreThanWasHeard(heard, DOUBT_SOUND_MS)
  )
}

interface ClosedTake {
  /** The user ended the take themselves: its length judges nothing. */
  forced: boolean
  result: MicRecording
  take: ListenTake | null
  takeEndedAt: number
  transcript: string
}

/** Silence, a caption made up for a noise, or the reply's own tail heard by a take that opened
 *  right after it finished playing over speakers. */
export function isNoTurn({ forced, result, take, takeEndedAt, transcript }: ClosedTake): boolean {
  return (
    !transcript ||
    (!forced && heardNobody(transcript, result, take)) ||
    heardOwnReply(transcript, result, takeEndedAt)
  )
}
