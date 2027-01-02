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
// they never become work. Whole utterance only (after normalize: "how's" is "how s"). English is
// spelled as patterns because it inflects little; other languages are whole sentences below.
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

// A question the task answers itself, in languages whose phrasing the English patterns above do not
// cover. Written as `normalize` leaves a sentence (no capitals, no punctuation, no Chinese particle
// at the end) and compared whole, like voice-fixed-phrases.ts: a pattern loose enough to also match a
// real request ("how far is it to the trailhead") would answer that request from the task's state
// instead of running it, so every phrasing is listed rather than guessed. A missed one is a question
// Hermes runs as work: in a script that writes no spaces it has the words of a request.
const STATUS_QUESTIONS_ELSEWHERE: readonly string[] = [
  // German
  'wie weit bist du',
  'wie weit sind sie',
  'bist du fertig',
  'bist du schon fertig',
  'wie lange dauert das noch',
  'wie lange dauert es noch',
  'läuft das noch',
  // French
  'où en es tu',
  'où en êtes vous',
  'tu as fini',
  'c est bientôt fini',
  'ça avance',
  'combien de temps encore',
  // Spanish
  'cómo vas',
  'cómo va',
  'cuánto falta',
  'cuánto falta todavía',
  'ya terminaste',
  // Japanese
  'あとどのくらい',
  'あとどのくらいですか',
  'あとどれくらいですか',
  'どのくらいかかる',
  'どのくらいかかりますか',
  'どれくらいかかりますか',
  'まだかかる',
  'まだかかりますか',
  'まだやってる',
  'まだやってますか',
  'まだやっていますか',
  'もう終わりましたか',
  'もう終わりますか',
  '進捗はどうですか',
  'どうなっていますか',
  'どうなってますか',
  // Korean
  '다 됐어',
  '다 됐어요',
  '다 됐나요',
  '다 끝났어',
  '다 끝났어요',
  '끝났어',
  '끝났어요',
  '끝났나요',
  '아직 멀었어',
  '아직 멀었어요',
  '얼마나 남았어',
  '얼마나 남았어요',
  '얼마나 더 걸려',
  '얼마나 더 걸려요',
  '진행 상황 어때',
  '진행 상황 어때요',
  '어디까지 됐어',
  '어디까지 됐어요',
  '어떻게 되고 있어',
  '어떻게 되고 있어요',
  // Chinese
  '还要多久',
  '還要多久',
  '还有多久',
  '還有多久',
  '进度怎么样',
  '進度怎麼樣',
  '进度如何',
  '進度如何',
  '完成了吗',
  '完成了嗎',
  '做好了吗',
  '做好了嗎',
  '好了吗',
  '好了嗎',
  '好了没',
  '好了沒',
  '快好了吗',
  '快好了嗎',
  '还在做吗',
  '還在做嗎'
]

const STATUS_QUESTION = new RegExp(
  // A leading reaction ("Okay.", "Thanks.") does not make a status question a request.
  `^(?:(?:so|and|um|uh|okay|ok|hey|hermes|thanks|thank you|great|cool|nice|alright|all right|got it|perfect) )*(?:${STATUS_QUESTIONS.join('|')})(?: (?:yet|now|so far|there))?$`
)

// Where one sentence ends and the next starts: after a full-width 。！？ with or without a space, and
// after a Latin [.?!] only when a space follows, so a dot inside "api.example.com", "./status.md" or
// ".env" ends nothing.
const SENTENCE_END = /(?<=[。！？]\s*|[.!?]\s+)(?![\s。！？])/

// Where one clause ends and the next starts: a comma the speaker paused at, in any script, neither
// side of it a sentence of its own ("好的，还要多久？").
const CLAUSE_END = /[，、,]+/u

// A Chinese question or answer often ends on a particle ("还要多久呢？", "好的呀") that adds nothing the
// phrase does not already say.
const TRAILING_PARTICLES = /[呢啊吧呀]+$/u

// One of those particles, wherever it lands: a phrase can end on one in the middle of the utterance
// ("好的呀，谢谢！").
const PARTICLE = /[呢啊吧呀]/u

/** `normalize`, with that particle and the space it leaves dropped. */
function normalizedPhrase(transcript: string): string {
  return normalize(transcript).replace(TRAILING_PARTICLES, '').trim()
}

/** True when this one sentence asks how the running task is going ("how far along are you?"). */
function asksStatus(sentence: string): boolean {
  const normalized = normalizedPhrase(sentence)

  return STATUS_QUESTION.test(normalized) || STATUS_QUESTIONS_ELSEWHERE.includes(normalized)
}

/** True when the utterance only asks how the running task is going: one question, or several said
 *  back to back ("还要多久？进度怎么样？", "How's it going? Are you done yet?"), a reaction in front of
 *  them included ("Thanks. How's it going?", "好的，还要多久？"), with or without a pause between them
 *  ("好的还要多久"), and with the Chinese particle a question may end on ("还要多久呢？"). Every part of
 *  it is the voice's to answer from the task's state, so none of it is a request — an utterance with
 *  anything else in it ("换成星期三。还要多久？") is a request.
 */
export function isVoiceStatusQuestion(transcript: string): boolean {
  // One question with its reaction attached ("Thanks. How's it going?") already reads whole: the
  // English patterns allow the reaction in front of them.
  if (asksStatus(transcript)) {
    return true
  }

  // Said without a pause between them, or in a script whose question is one listed phrase after
  // another ("はい、まだかかる？", "还要多久？谢谢！"): walk the whole utterance as answers.
  if (walkPhrases(ANSWERABLE_PHRASES, transcript).hasStatus) {
    return true
  }

  // Split both ways: a sentence may end on 。 or on a comma the speaker paused at, and what sits
  // beside the question has to be a whole reaction either way.
  return [SENTENCE_END, CLAUSE_END].some(boundary => {
    const parts = transcript.split(boundary).filter(part => normalizedPhrase(part).length > 0)

    return parts.length > 0 && parts.some(asksStatus) && parts.every(part => asksStatus(part) || onlyReactions(part))
  })
}

/** "Okay." / "Thanks!" is a reaction: fewer words than this never make a request. */
const REQUEST_MIN_WORDS = 3

// One character of a script that writes no space between words is one word of speech: "不是明天，
// 是後天" is seven units where its whitespace-delimited word count is two. ー only occurs inside a
// kana word, so it is one of its characters.
const WIDE_CHAR = /[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Hangul}\u30fc]/gu

// A reaction to the last answer ("okay", "明白了") is never a request, however few words it takes to
// say: in a script that writes no spaces, three characters are as short as "okay". Several of them in
// a row are still one ("好的，谢谢。" / "okay thanks, got it"), so `onlyReactions` walks the utterance
// whole. Written as `normalize` leaves them, without a Chinese particle at the end ("好的呀").
const REACTIONS: readonly string[] = [
  // English
  'okay',
  'ok',
  'thanks',
  'thank you',
  'got it',
  'great',
  'cool',
  'nice',
  'perfect',
  'alright',
  'all right',
  'sure',
  'yes',
  'yeah',
  'yep',
  'no',
  'nope',
  'right',
  'exactly',
  'sounds good',
  'good',
  'fine',
  'well done',
  // Chinese
  '好的',
  '好',
  '嗯',
  '嗯嗯',
  '哦',
  '喔',
  '了解',
  '了解了',
  '知道了',
  '明白',
  '明白了',
  '我明白了',
  '懂了',
  '收到',
  '谢谢',
  '謝謝',
  '谢谢你',
  '謝謝你',
  '谢谢您',
  '謝謝您',
  '多谢',
  '多謝',
  // Japanese
  'はい',
  'うん',
  'ええ',
  'わかりました',
  '分かりました',
  '了解です',
  '了解しました',
  '承知しました',
  '承知いたしました',
  'ありがとう',
  'ありがとうございます',
  'どうも',
  'なるほど',
  'そうですね',
  'いいです',
  '大丈夫です',
  'わかりましたよ',
  '了解しましたよ',
  // Korean
  '네',
  '알겠습니다',
  '알겠어요',
  '감사합니다',
  '고마워요',
  '고마워',
  '좋아요',
  '맞아요'
]

type Phrase = { phrase: string; status: boolean }

const REACTION_PHRASES: readonly Phrase[] = REACTIONS.map(phrase => ({ phrase, status: false }))

// Everything the call answers on its own, listed as whole phrases: a reaction, or a status question
// in a language the English patterns do not cover.
const ANSWERABLE_PHRASES: readonly Phrase[] = [
  ...REACTION_PHRASES,
  ...STATUS_QUESTIONS_ELSEWHERE.map(phrase => ({ phrase, status: true }))
]

/** Reads the utterance as those phrases, said one after another with any punctuation, spacing or
 *  Chinese particle between them ("好的，还要多久？", "はい、まだかかる？", "还要多久？谢谢！", "好的还要
 *  多久"): whether they cover it, and whether one of them asks about the task. */
function walkPhrases(phrases: readonly Phrase[], transcript: string): { hasStatus: boolean; matched: boolean } {
  const said = normalizedPhrase(transcript)
  const reached = new Array<boolean>(said.length + 1).fill(false)
  const asked = new Array<boolean>(said.length + 1).fill(false)

  reached[0] = said.length > 0

  for (let end = 0; end < said.length; end += 1) {
    if (reached[end] !== true) {
      continue
    }

    for (const { phrase, status } of phrases) {
      if (!said.startsWith(phrase, end)) {
        continue
      }

      let next = end + phrase.length

      // A particle that ends this phrase belongs to it, not to the phrase after ("好吧，谢谢").
      while (next < said.length && PARTICLE.test(said.charAt(next))) {
        next += 1
      }

      reached[next] = true
      asked[next] = asked[next] === true || asked[end] === true || status

      // One phrase follows another one space apart, once normalized.
      if (said.charAt(next) === ' ') {
        reached[next + 1] = true
        asked[next + 1] = asked[next + 1] === true || asked[next] === true
      }
    }
  }

  return { hasStatus: asked[said.length] === true, matched: reached[said.length] === true }
}

/** True when the utterance is nothing but reactions: "好的，谢谢。" is "好的 谢谢" once normalized, and
 *  a Chinese particle at the end is dropped. */
function onlyReactions(transcript: string): boolean {
  return walkPhrases(REACTION_PHRASES, transcript).matched
}

/** The utterance's length in words: whitespace-delimited ones as English counts them, plus one unit
 *  per character of a script that writes no spaces, punctuation left out of both. A run of other
 *  characters between those is a word of its own ("PDF转Word" is three), and NFKC makes a composed
 *  and a decomposed syllable count the same. */
function spokenUnits(transcript: string): number {
  let units = 0

  for (const word of transcript.normalize('NFKC').split(/\s+/).filter(Boolean)) {
    const parts = word.split(WIDE_CHAR).filter(part => part.replace(/\p{P}+/gu, '').length > 0)

    units += parts.length + (word.match(WIDE_CHAR)?.length ?? 0)
  }

  return units
}

/** The user said something that can be a request of its own: not a reaction, a stop phrase or a
 *  status question. */
export function isVoiceRequestWords(transcript: string): boolean {
  return (
    spokenUnits(transcript) >= REQUEST_MIN_WORDS &&
    !isVoiceStopCommand(transcript) &&
    !isVoiceStatusQuestion(transcript) &&
    !onlyReactions(transcript)
  )
}

/** `transcript` without its sentences that only ask how the task is going: "Actually swap Paris for
 *  Rome. How's it going?" said in one breath is a change for Hermes and a status question for the
 *  voice. What stays keeps the separators it was said with (no character outside the removed
 *  questions is dropped), so a mixed utterance reads as it did.
 *
 *  An utterance that is nothing but status questions (and the reaction to them) leaves nothing at
 *  all: the empty string is how the call tells "nothing here for Hermes" from "these words are". */
export function withoutStatusQuestions(transcript: string): string {
  if (isVoiceStatusQuestion(transcript)) {
    return ''
  }

  return transcript
    .split(SENTENCE_END)
    .filter(sentence => !isVoiceStatusQuestion(sentence))
    .join('')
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
