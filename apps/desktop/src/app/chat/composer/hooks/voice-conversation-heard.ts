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

const wordSegments = new Intl.Segmenter(undefined, { granularity: 'word' })

/** The spoken words of `text`, one space between them and around them: lowercase, no punctuation, no
 *  accents on Latin letters. Words are found by dictionary where a language writes none apart
 *  (Japanese, Chinese), so a word is never matched inside a longer one. */
function spokenWords(text: string): string {
  const plain = text
    .normalize('NFKD')
    .replace(/(\p{Script=Latin})\p{M}+/gu, '$1')
    .normalize('NFC')
    .toLowerCase()
    .replace(/['’]/g, ' ')

  const words = [...wordSegments.segment(plain)].filter(part => part.isWordLike).map(part => part.segment)

  return ` ${words.join(' ')} `
}

/** Yes and no: an answer even when the reply used the same word ("There is no train." "No."). */
const PLAIN_ANSWERS = new Set(
  [
    'yes, yeah, yep, yup, no, nope, nah, ok, okay, sure',
    'ja, nein, doch, oui, non, si',
    'да, нет, نعم, لا',
    'はい, いいえ, うん, ううん, いや',
    '是, 是的, 对, 對, 好, 好的, 行, 可以, 不, 不是, 不要, 不用, 不行'
  ]
    .join(', ')
    .split(', ')
    .map(spokenWords)
)

/** The question the reply ends on, if any: a short answer may well repeat a word of it ("Tuesday or
 *  Wednesday?" "Tuesday."). */
const CLOSING_QUESTION = /[^.!?。！？]*[?？]["'”’»)\s]*$/u

/** A short sound over the reply was the user after all: words that fit into it and that the reply
 *  did not say just then. A stop command, a yes and a no always count. */
export function isDoubtAnswered(heard: string, spoken: string): boolean {
  const words = spokenWords(heard)

  if (isVoiceStopCommand(heard)) {
    return true
  }

  if (!words.trim() || isTtsEcho(heard, spoken) || saysMoreThanWasHeard(heard, DOUBT_SOUND_MS)) {
    return false
  }

  const short = heard.trim().length < MIN_FRAGMENT_LENGTH_FOR_ECHO

  return PLAIN_ANSWERS.has(words) || !spokenWords(short ? spoken.replace(CLOSING_QUESTION, '') : spoken).includes(words)
}

interface HeldWords {
  /** The reply they were said over (null: something else was playing). */
  reply: null | string
  settled: Promise<string>
  /** null until speech-to-text answered. */
  text: null | string
}

/** What short sounds over a reply said, from the end of the sound until it goes out exactly once:
 *  in front of the words the user says next, or on its own. */
export function createHeldWords() {
  let held: HeldWords | null = null

  return {
    drop: () => {
      held = null
    },
    /** `words` resolves to '' for an echo or a noise. True once there are words to deliver. */
    hold: async (reply: null | string, words: Promise<string>): Promise<boolean> => {
      const settled = Promise.all([held?.settled ?? '', words]).then(parts => parts.filter(Boolean).join(' '))
      const mine: HeldWords = { reply, settled, text: null }
      held = mine
      mine.text = await settled

      if (held === mine && !mine.text) {
        held = null
      }

      return held === mine
    },
    ready: () => (held?.text ? held : null),
    /** `said` with the held words in front, which are taken; null once the call ended (`live`). */
    lead: async (said: null | string, live: () => boolean): Promise<null | string> => {
      const mine = held
      const before = await mine?.settled

      if (said === null || !live()) {
        return null
      }

      if (!before || held !== mine) {
        return said
      }

      held = null

      return `${before} ${said}`.trim()
    }
  }
}

interface ClosedTake {
  /** The user ended the take themselves: its length judges nothing. */
  forced: boolean
  result: MicRecording
  take: ListenTake | null
  takeEndedAt: number
  /** null: the call ended meanwhile. */
  transcript: null | string
}

/** What the user said in a listening take: '' for silence, a caption made up for a noise, or the
 *  reply's own tail heard by a take that opened right after it finished playing over speakers. */
export function takenWords({ forced, result, take, takeEndedAt, transcript }: ClosedTake): null | string {
  const nobody =
    transcript &&
    ((!forced && heardNobody(transcript, result, take)) || heardOwnReply(transcript, result, takeEndedAt))

  return nobody ? '' : transcript
}

/** What the user said in an interruption: '' when it is the reply `spoken` then, bleeding from the
 *  speakers into the microphone (fail-closed, speech/voice_mode_transcript.is_tts_echo). A stop
 *  command always counts. */
export function capturedWords(transcript: null | string, spoken: string): null | string {
  return transcript && !isVoiceStopCommand(transcript) && isTtsEcho(transcript, spoken) ? '' : transcript
}
