/**
 * Which option of a question card a spoken answer picks. A wrong pick can approve what the user just
 * refused, and no list of refusing words is ever complete ("skip the second", "I'd avoid Send"). So
 * an answer picks an option only when it is essentially that option: its label or position, with
 * nothing around it but words known to choose, agree or be polite (spoken-choice-words.ts). Any other
 * word makes it unclear: `unclearChoice` then keeps the card open and it is read again.
 */
import { isVoiceTaskCancel } from '@/lib/voice-stop-word'

import {
  AFTER,
  AFTER_NO,
  AGREEING,
  BEFORE,
  EITHER,
  NUMBERED,
  NUMBERS,
  ORDINALS,
  REFUSALS,
  UNSPACED_AFTER,
  UNSPACED_BEFORE,
  UNSPACED_EITHER,
  UNSPACED_ORDINALS,
  UNSPACED_REFUSAL
} from './spoken-choice-words'

const UNSPACED_CHARS = '\\p{Script=Han}\\p{Script=Hiragana}\\p{Script=Katakana}ー'
const UNSPACED = new RegExp(`[${UNSPACED_CHARS}]`, 'u')
/** A letter or digit of a language that puts spaces between words: a word ends where these end. */
const IN_WORD = `(?![${UNSPACED_CHARS}])[\\p{L}\\p{M}\\p{N}]`

const escaped = (text: string) => text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
/** Longest first, so "do that for me" is never read as "do that" and an unknown "for me". */
const longestFirst = (words: string) =>
  words
    .split('|')
    .sort((a, b) => b.length - a.length)
    .join('|')
/** `words` where they stand as whole words; `unspaced` ones anywhere. */
const matcher = (words: string, unspaced = '') =>
  new RegExp(`(?<!${IN_WORD})(?:${words})(?!${IN_WORD})${unspaced && `|${unspaced}`}`, 'gu')

const known = (lists: string[], unspaced: string) => matcher(longestFirst(lists.join('|')), longestFirst(unspaced))
const KNOWN_BEFORE = known([...EITHER, ...BEFORE], `${UNSPACED_EITHER}|${UNSPACED_BEFORE}`)
const KNOWN_AFTER = known([...EITHER, ...AFTER], `${UNSPACED_EITHER}|${UNSPACED_AFTER}`)
const KNOWN_AFTER_NO = known([...EITHER, ...AFTER, ...AFTER_NO], `${UNSPACED_EITHER}|${UNSPACED_AFTER}`)
const KNOWN_AGREEING = matcher(longestFirst(AGREEING.join('|')))
const ORDINAL_RES = [
  ...ORDINALS.map(([words, at]) => [matcher(words), at] as const),
  ...UNSPACED_ORDINALS.map(([words, at]) => [new RegExp(words, 'gu'), at] as const)
]
const NUMBER_RES = NUMBERS.map(([words, at]) => [matcher(words), at] as const)
const NUMBERED_RES = NUMBERS.map(
  ([words, at]) => [new RegExp(`(?:${NUMBERED})\\s*(?:${words})(?![\\p{L}\\p{M}\\p{N}])`, 'gu'), at] as const
)

/** An option that is only a "no". */
const PLAIN_NO = /^(?:no|nope|nein|non|нет|لا|いいえ|不)$/
/** An option worded as a refusal ("Don't send"): the "no" before it agrees with it. */
const NEGATIVE_LABEL = /^(?:do not|not|no|nicht|keine?n?|ne|non|не|لا) |^n'|^不|ない$/
const LEADING_NO = /^(?:(?:no|nope|nah|nein|non|нет|لا) )+/
/** "No, cancel it": the pause makes it a refusal and then a pick ("no cancelar" is "don't cancel"). */
const NO_THEN = /^\s*(?:no|nope|nah|nein|non|нет|لا|いいえ|不|不是)\s*[,.;:!،。、！，；—–]/iu
const ASKS = /[?？؟]/

/** Words too common to tell two options apart. */
const COMMON = new Set('the it that this one option i to for me do die der das den es la le el lo il les'.split(' '))
/** Words that add nothing to a bare refusal ("no, don't do that", "non merci"). */
const FILLERS = new Set(
  'do it that this so please thanks thank you i um uh well oh okay ok hermes danke bitte das merci ça gracias eso grazie'.split(
    ' '
  )
)
/** A share of a label too short to say the label was meant ("the", "for"). */
const LABEL_WORD_MIN_CHARS = 4

/** Text as words to compare: "Don’t send!", "dont send" and "do not send" are the same words. */
const plain = (text: string) =>
  text
    .normalize('NFKC')
    .toLowerCase()
    .replace(/[\u2018\u2019]/g, "'")
    .replace(/[^\p{L}\p{M}\p{N}\s']/gu, ' ')
    .replace(/\b(ai|are|ca|could|did|do|does|had|has|have|is|must|should|was|were|wo|would) ?n'?t\b/g, '$1 not')
    .replace(/\bcannot\b/g, 'ca not')
    .replace(/\s+/g, ' ')
    .trim()

const wordsOf = (text: string) => text.split(' ').filter(Boolean)
const refuses = (said: string) =>
  wordsOf(said).some(word => REFUSALS.has(word) || word.startsWith("n'")) || UNSPACED_REFUSAL.test(said)

/** A private-use character standing for the option at `index` where the answer names it. */
const MARK = 0xe000
const MARKED = /[\ue000-\ue0ff]/gu
const mark = (index: number) => ` ${String.fromCharCode(MARK + index)} `

interface Named {
  /** The answer with every option it names replaced by its mark. */
  marked: string
  /** The options named, by label or position. */
  options: Set<number>
}

const named = (marked: string): Named => ({
  marked,
  options: new Set([...marked.matchAll(MARKED)].map(([char]) => char.charCodeAt(0) - MARK))
})

/** Where the answer names options: by label (the longest first: "Paris, Texas" is not "Paris"), by
 *  ordinal and by "option 2". A position past the last option names nothing. */
function nameOptions(said: string, choices: readonly string[]): Named {
  const labels = choices
    .map((choice, index) => ({ index, label: plain(choice) }))
    .filter(({ label }) => label)
    .sort((a, b) => b.label.length - a.label.length)

  const at = (position: 'last' | number, match: string) => {
    const index = position === 'last' ? choices.length - 1 : position

    return index < choices.length ? mark(index) : match
  }

  let marked = said

  for (const { index, label } of labels) {
    const unspaced = UNSPACED.test(label)
    marked = marked.replace(unspaced ? new RegExp(escaped(label), 'gu') : matcher(escaped(label)), mark(index))
  }

  for (const [re, position] of [...NUMBERED_RES, ...ORDINAL_RES]) {
    marked = marked.replace(re, match => at(position, match))
  }

  return named(marked)
}

/** A number alone ("two", "2 please"), when nothing else names an option. Not one that is a word of
 *  another option: "two" of "2 people / 4 people" is no position. */
function nameByNumber(said: string, choices: readonly string[]): Named {
  let marked = said

  for (const [re, index] of NUMBER_RES) {
    const elsewhere = choices.some((choice, other) => other !== index && plain(choice).search(re) >= 0)

    if (index < choices.length && !elsewhere) {
      marked = marked.replace(re, mark(index))
    }
  }

  return named(marked)
}

/** Nothing but known words stands around the one option named. */
function onlyPicks({ marked, options }: Named, choices: readonly string[]): null | string {
  const [index, ...others] = options

  if (index === undefined || others.length) {
    return null
  }

  const label = plain(choices[index])
  const [before, ...after] = marked.split(String.fromCharCode(MARK + index)).map(piece => piece.trim())
  const lead = NEGATIVE_LABEL.test(label) ? `${before} `.replace(LEADING_NO, '') : before
  const follows = PLAIN_NO.test(label) ? KNOWN_AFTER_NO : KNOWN_AFTER

  const unknown =
    lead.replace(KNOWN_BEFORE, ' ').trim() ||
    after.some(piece => piece.replace(follows, ' ').replace(KNOWN_BEFORE, ' ').trim())

  // "Send it now" of Send / Send now: a word only another option has.
  const own = new Set(wordsOf(label))
  const theirs = new Set(choices.flatMap((choice, other) => (other === index ? [] : wordsOf(plain(choice)))))
  const otherWord = [lead, ...after]
    .flatMap(wordsOf)
    .some(word => theirs.has(word) && !own.has(word) && !COMMON.has(word))

  return unknown || otherWord ? null : choices[index]
}

/** The choice an answer clearly picks: its label, its ordinal or its number, with only choosing and
 *  polite words around it. Null for everything else: a refusal, a question, two options, or any
 *  word not known to agree. */
export function spokenChoice(transcript: string, choices: readonly string[]): null | string {
  const said = plain(transcript)

  if (!said || (ASKS.test(transcript) && !choices.some(choice => ASKS.test(choice)))) {
    return null
  }

  // The whole label said wins, also when it refuses ("Cancel", "Don't send").
  const whole = choices.find(choice => plain(choice) === said)

  if (whole !== undefined) {
    return whole
  }

  const agreed = choices.some(choice => plain(choice).search(KNOWN_AGREEING) >= 0)
    ? said
    : said.replace(KNOWN_AGREEING, ' ').trim()
  const names = nameOptions(agreed, choices)
  const picked = onlyPicks(names.options.size ? names : nameByNumber(agreed, choices), choices)

  if (picked !== null || !NO_THEN.test(transcript)) {
    return picked
  }

  const rest = transcript.replace(NO_THEN, '')
  const afterNo = rest.trim() ? spokenChoice(rest, choices) : null

  return afterNo !== null && refuses(plain(afterNo)) && !choices.some(choice => PLAIN_NO.test(plain(choice)))
    ? afterNo
    : null
}

/** For an answer that picked nothing: whether it is about the options (it names one, or is a bare
 *  "no"), so the card must be asked again. Anything else ("somewhere quieter", "none of those",
 *  "cancel that") is an answer of the user's own. */
export function unclearChoice(transcript: string, choices: readonly string[]): boolean {
  const said = plain(transcript)

  if (!choices.length || !said) {
    return false
  }

  if (nameOptions(said, choices).options.size) {
    return true
  }

  if (isVoiceTaskCancel(transcript)) {
    return false
  }

  if (!refuses(said)) {
    // "Two" of "2 people / 4 people": it could be either.
    return NUMBER_RES.some(([re]) => said.replace(re, '') === '') && spokenChoice(transcript, choices) === null
  }

  const words = wordsOf(said)
  const labelWords = choices
    .flatMap(choice => wordsOf(plain(choice)))
    .filter(word => word.length >= LABEL_WORD_MIN_CHARS)

  return (
    words.every(word => FILLERS.has(word) || refuses(word)) ||
    nameByNumber(said, choices).options.size > 0 ||
    labelWords.some(word => words.includes(word))
  )
}

/** A run of the card's own words this long is the card heard through the speakers. */
const ECHO_MIN_WORDS = 3
/** Of a run's words, the share that must be the card's: speech-to-text mishears an echo. */
const ECHO_SHARE = 0.8

/** How many of `said` come in order in `words`. */
function inOrder(said: readonly string[], words: readonly string[]): number {
  let row = words.map(() => 0)

  for (const word of said) {
    const next: number[] = []

    words.forEach((other, at) => {
      next.push(word === other ? (row[at - 1] ?? 0) + 1 : Math.max(row[at], next[at - 1] ?? 0))
    })
    row = next
  }

  return row.at(-1) ?? 0
}

/** Whether what was heard while (or just after) `read` was read aloud is that text itself, not an
 *  answer: a run of its words, or an item of its list ("2, Send"). An option's label alone is an answer. */
export function repeatsCard(transcript: string, read: string, choices: readonly string[]): boolean {
  const said = plain(transcript)
  const text = plain(read)

  if (!said || !text || choices.some(choice => plain(choice) === said)) {
    return false
  }

  if (choices.some((choice, index) => said === `${index + 1} ${plain(choice)}`)) {
    return true
  }

  // Without spaces between words, the characters are what is compared.
  const unspaced = UNSPACED.test(said)
  const split = (all: string) => (unspaced ? [...all.replaceAll(' ', '')] : wordsOf(all))
  const heard = split(said)
  const words = split(text)
  const long = heard.length >= (unspaced ? 2 * ECHO_MIN_WORDS : ECHO_MIN_WORDS)

  return long && words.some((_, at) => inOrder(heard, words.slice(at, at + heard.length)) >= heard.length * ECHO_SHARE)
}
