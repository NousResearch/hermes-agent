// Spoken stop-word detection for the voice conversation loop.
//
// When someone is in a hands-free "Hey Hermes" voice chat, the natural way to
// end it is to SAY "stop" — not reach for the mouse. Without this, a spoken
// "stop" is just transcribed and sent to the agent as a normal turn, so the
// conversation never ends (the reported bug). This matcher recognises a short
// utterance whose entire content is a stop command and ends the conversation
// instead of submitting it.
//
// Deliberately conservative: it only fires when the WHOLE utterance is a stop
// phrase, said once or repeated (optionally addressed to Hermes), so a real turn that merely contains
// the word "stop" — e.g. "stop the docker container" or "how do I stop a
// running process" — is never swallowed.
//
// Config: a customised `voice.stop_phrases` replaces the built-in English list
// (any language). Absent or left at the backend default, the English list below
// is used. An explicit empty list disables spoken stop entirely (#117801).
//
// Python twin: `is_voice_stop_phrase` (speech/voice_mode_transcript.py).
// tests/fixtures/voice_stop_phrases.json holds both to the same answers.

import { $voiceStopPhraseConfig, type VoiceStopPhraseConfig } from '@/store/voice-prefs'

// Canonical English stop commands used while `voice.stop_phrases` is unset or
// still the backend default (see `applyVoiceStopPhraseFromConfig`).
const STOP_PHRASES: readonly string[] = [
  'stop',
  'stop listening',
  'stop it',
  'stop please',
  'please stop',
  'that is all',
  "that's all",
  'never mind',
  'nevermind',
  'end conversation',
  'end the conversation',
  'goodbye',
  'good bye',
  'bye',
  'cancel'
]

// Optional address prefixes so "hermes stop" / "ok stop" / "hey hermes, stop"
// still count. Stripped before matching the core phrase; longest first.
const ADDRESS_PREFIXES: readonly string[] = ['hey hermes', 'hermes', 'okay', 'ok', 'hey']

// Normalise: Unicode-compose (so an NFD "отбой" from STT equals the NFC phrase
// in config.yaml), lowercase, turn punctuation from ANY script into spaces
// ("стоп!", "«отбой»", "停止。"), collapse whitespace. Transcripts and
// configured phrases go through the same function, so the match stays exact,
// just punctuation-insensitive.
function normalize(text: string): string {
  return text
    .normalize('NFKC')
    .toLowerCase()
    .replace(/\p{P}+/gu, ' ')
    .replace(/\s+/g, ' ')
    .trim()
}

function stripAddress(text: string): string {
  for (const prefix of ADDRESS_PREFIXES) {
    if (text === prefix) {
      // Bare address ("hermes") is not a stop command on its own.
      continue
    }

    if (text.startsWith(`${prefix} `)) {
      return text.slice(prefix.length + 1).trim()
    }
  }

  return text
}

/** What follows `phrase` at the start of `words`; `null` when it is not there as words of its own
 *  ("bonbon" is not "bon"). Scripts without capital letters may write no space ("停止停止"). */
function afterPhrase(words: string, phrase: string): null | string {
  const rest = words.slice(phrase.length)

  if (!words.startsWith(phrase) || (rest && !rest.startsWith(' ') && phrase !== phrase.toUpperCase())) {
    return null
  }

  return rest.trimStart()
}

/** True when `words` is `phrase` one or more times, each time optionally addressed to Hermes. Both
 *  arguments are normalized. */
function onlyRepeats(words: string, phrase: string): boolean {
  let rest: null | string = words

  while (rest) {
    rest = afterPhrase(rest, phrase) ?? afterPhrase(stripAddress(rest), phrase)
  }

  return rest === ''
}

const DEFAULT_PHRASES = STOP_PHRASES.map(normalize)

function phrasesForConfig(config: VoiceStopPhraseConfig): readonly string[] | null {
  if (config.mode === 'disabled') {
    return null
  }

  if (config.mode === 'custom') {
    return config.phrases.map(normalize).filter(phrase => phrase.length > 0)
  }

  return DEFAULT_PHRASES
}

/**
 * True when the entire spoken utterance is a stop command, said once or repeated
 * (optionally addressed to Hermes). Returns false for anything that merely contains "stop" as part of
 * a longer, substantive request.
 *
 * Pass `config` in tests; production reads `$voiceStopPhraseConfig`.
 */
export function isVoiceStopCommand(
  transcript: string,
  config: VoiceStopPhraseConfig = $voiceStopPhraseConfig.get()
): boolean {
  // A typed "/stop" is the command, not the phrase.
  if (!transcript || transcript.trimStart().startsWith('/')) {
    return false
  }

  const phrases = phrasesForConfig(config)

  if (phrases == null || phrases.length === 0) {
    return false
  }

  const normalized = normalize(transcript)

  return normalized.length > 0 && phrases.some(phrase => onlyRepeats(normalized, phrase))
}

// Said while a task runs, these stop the TASK (the chat goes on). English only, like the defaults.
const TASK_CANCEL_PHRASES: readonly string[] = [
  'cancel that',
  'cancel it',
  'cancel the task',
  'stop that',
  'stop the task',
  'never mind',
  'nevermind',
  'forget it',
  'forget that',
  'scrap that',
  'abort',
  'abort that'
].map(normalize)

/** True when an utterance said mid-task means "stop the task": a stop command or a cancel phrase. */
export function isVoiceTaskCancel(transcript: string): boolean {
  const normalized = normalize(transcript)

  return (
    isVoiceStopCommand(transcript) ||
    TASK_CANCEL_PHRASES.includes(normalized) ||
    TASK_CANCEL_PHRASES.includes(stripAddress(normalized))
  )
}

// Said while a task runs, these ask how it is going: the voice answers them from the task's state,
// they never become work. Whole utterance only (after normalize: "how's" is "how s"), English only,
// like the cancel phrases.
const STATUS_QUESTIONS: readonly string[] = [
  'how far(?: along| on| in)? (?:are you|are we|is it|have you got)(?: with (?:it|that|this))?',
  'how (?:s|is) (?:it|that|this) (?:going|coming|coming along)',
  '(?:are you|is it) (?:done|finished|ready)',
  '(?:any|got any) (?:update|updates|news|progress)',
  'what (?:s|is) the (?:status|update|progress)',
  'status(?: update| check)?',
  '(?:are you )?still (?:working|on it|working on it)',
  'how much longer',
  'what s taking so long',
  'where are you (?:at|with (?:it|that))'
]

const STATUS_QUESTION = new RegExp(
  // A leading reaction ("Okay.", "Thanks.") does not make a status question a request.
  `^(?:(?:so|and|um|uh|okay|ok|hey|hermes|thanks|thank you|great|cool|nice|alright|all right|got it|perfect) )*(?:${STATUS_QUESTIONS.join('|')})(?: (?:yet|now|so far|there))?$`
)

/** True when the whole utterance asks how the running task is going ("how far along are you?"). */
export function isVoiceStatusQuestion(transcript: string): boolean {
  return STATUS_QUESTION.test(normalize(transcript))
}

/** "Okay." / "Thanks!" is a reaction: fewer words than this never make a request. */
const REQUEST_MIN_WORDS = 3

/** The user said something that can be a request of its own: not a reaction, a stop phrase or a
 *  status question. */
export function isVoiceRequestWords(transcript: string): boolean {
  const words = transcript.split(/\s+/).filter(Boolean).length

  return words >= REQUEST_MIN_WORDS && !isVoiceStopCommand(transcript) && !isVoiceStatusQuestion(transcript)
}

/** `transcript` without its sentences that only ask how the task is going: "Actually swap Paris for
 *  Rome. How's it going?" said in one breath is a change for Hermes and a status question for the
 *  voice. */
export function withoutStatusQuestions(transcript: string): string {
  return transcript
    .split(/(?<=[.?!])\s+/)
    .filter(sentence => !isVoiceStatusQuestion(sentence))
    .join(' ')
    .trim()
}

/**
 * Typed-stop interception decision for the composer: a bare stop command
 * typed while the voice conversation is live ends the conversation instead of
 * being sent as a turn. Attachments mean the message is a real payload —
 * never intercepted. Outside a voice conversation typed text always passes
 * through unchanged.
 */
export function interceptsTypedVoiceStop(conversationActive: boolean, text: string, attachmentCount = 0): boolean {
  return conversationActive && attachmentCount === 0 && isVoiceStopCommand(text)
}
