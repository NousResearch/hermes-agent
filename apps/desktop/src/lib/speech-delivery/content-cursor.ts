/**
 * CONTENT CURSOR — what a turn has HEARD, and the next region of its current text it has not. Pure:
 * no ledger, no sink, no timers.
 *
 * What to say next is decided from what was heard, never from a stored character position: a turn's
 * text is rebuilt while it runs (interim bubbles merge, separators change, a section appears twice),
 * and any rebuild moves the text under an offset.
 *
 * Every sync splits the CURRENT text into units (sentences, cut again at line breaks), gives each a
 * FIXED ID (its words + which occurrence of them it is in the turn), and reads the first run of
 * units this turn has not heard. A unit is heard when its ID was consumed, or — for text re-laid
 * out since — by word-run overlap (long units) or neighbour adjacency (short ones).
 */

import { sanitizeTextForSpeech } from '@/lib/speech-text'

import type { LedgerCursor } from './types'

/** Stable content hash for a span (djb2, hex). Not cryptographic — identity only. */
export function spanHash(text: string): string {
  let hash = 5381

  for (let i = 0; i < text.length; i += 1) {
    hash = ((hash << 5) + hash) ^ text.charCodeAt(i)
  }

  return (hash >>> 0).toString(16)
}

/** Words per run: a unit is compared with what was heard by its runs of SHINGLE words, so how
 *  the text was cut into sentences does not matter. */
const SHINGLE = 4
/** Share of a unit's word runs already heard for the unit to count as heard. */
export const HEARD_SHARE = 0.6
/** Units shorter than this ("Done.", "Repair round:") are judged by their neighbours instead. */
const MIN_DEDUPE_WORDS = 5
/** A unit that GREW in place after being heard (markdown reflow) speaks only its new tail; its
 *  heard prefix must be at least this long, so a sentence that merely opens like an earlier one
 *  ("Gate exit 0 …") is read whole. */
const MIN_GROWN_PREFIX_WORDS = 8
/** A unit that continues the turn's LAST heard words reads from after them when they are at least
 *  this long: a lead-in ("One problem:") is often heard before its sentence has grown. */
const MIN_CONTINUED_PREFIX_WORDS = 2

const WORD_RE = /[\p{L}\p{N}]+/gu

export const wordsOf = (text: string): string[] =>
  sanitizeTextForSpeech(text)
    .toLowerCase()
    .replace(/[^\p{L}\p{N}]+/gu, ' ')
    .trim()
    .split(' ')
    .filter(Boolean)

export const shinglesOf = (words: readonly string[]): string[] => {
  const runs: string[] = []

  for (let i = 0; i + SHINGLE <= words.length; i += 1) {
    runs.push(words.slice(i, i + SHINGLE).join(' '))
  }

  return runs
}

/** What this turn has heard: its word runs, its words in order (for short units), and the
 *  FIXED IDs of the units it consumed. */
export interface Heard {
  runs: Set<string>
  words: string[]
  stream: string
  units: Set<string>
}

const emptyHeard = (): Heard => ({ runs: new Set(), words: [], stream: ' ', units: new Set() })

export const copyHeard = (heard: Heard): Heard => ({
  runs: new Set(heard.runs),
  words: [...heard.words],
  stream: heard.stream,
  units: new Set(heard.units)
})

/** Add text as heard. `before` is the words the listener heard just ahead of it in the CURRENT
 *  text, so a short unit read on its own still sits next to its neighbour in the heard stream.
 *  `units` are the fixed IDs of the units the text consumed. */
export function hear(heard: Heard, text: string, before: readonly string[] = [], units: readonly string[] = []): void {
  units.forEach(id => heard.units.add(id))

  const words = wordsOf(text)

  if (words.length === 0) {
    return
  }

  const lead = before.length ? [...before] : heard.words.slice(-(SHINGLE - 1))

  shinglesOf([...lead, ...words]).forEach(run => heard.runs.add(run))
  heard.words.push(...(before.length ? [...before, ...words] : words))
  heard.stream = ` ${heard.words.join(' ')} `
}

export const heardFrom = (text: string): Heard => {
  const heard = emptyHeard()

  hear(heard, text)

  return heard
}

/** What a turn has heard, rebuilt from its ledger cursor: span by span WITH each span's `before`
 *  and unit IDs when the ledger has them, so a reload judges a short unit exactly as the sync
 *  that heard it did. */
export const heardFromCursor = (cursor: LedgerCursor): Heard => {
  if (!cursor.heardSpans?.length) {
    return heardFrom(cursor.heardText ?? cursor.spokenText ?? '')
  }

  const heard = emptyHeard()

  cursor.heardSpans.forEach(span => hear(heard, span.text, span.before ?? [], span.units ?? []))

  return heard
}

const heardSequence = (heard: Heard, words: readonly string[]): boolean =>
  words.length > 0 && heard.stream.includes(` ${words.join(' ')} `)

/** One unit of the CURRENT text: a sentence, cut again at line breaks. Offsets index this
 *  snapshot only — recomputed every sync, never stored. */
export interface Unit {
  start: number
  end: number
  words: string[]
  /** FIXED ID: the unit's words and which occurrence of those words it is in the turn. The same
   *  sentence keeps its ID however the turn's text is re-laid out around it; a sentence that
   *  genuinely repeats later is a new occurrence, so a new ID. */
  id: string
}

/** A unit ends after sentence punctuation (and any closing quote/bracket/markdown) that is
 *  followed by whitespace, or at a line break. `cutSentences` is not used: it merges short
 *  sentences, and a unit must be the smallest thing that is spoken or skipped. */
const UNIT_RE = /[^\n]*?(?:[.!?…]+["'”’)\]*_`]*(?=\s)|(?=\n)|$)/gy

export function unitsOf(text: string): Unit[] {
  const units: Unit[] = []
  const seen = new Map<string, number>()

  UNIT_RE.lastIndex = 0

  while (UNIT_RE.lastIndex < text.length) {
    const from = UNIT_RE.lastIndex
    const match = UNIT_RE.exec(text)

    if (!match || UNIT_RE.lastIndex === from) {
      UNIT_RE.lastIndex = from + 1 // a separator character: step over it

      continue
    }

    const raw = match[0]
    const trimmed = raw.trim()

    if (trimmed) {
      const start = from + raw.indexOf(trimmed)

      const words = wordsOf(trimmed)
      const key = words.join(' ')
      const occurrence = seen.get(key) ?? 0

      seen.set(key, occurrence + 1)
      units.push({ start, end: start + trimmed.length, words, id: `${spanHash(key)}.${occurrence}` })
    }
  }

  return units
}

/** IDs of the units a clip consumes: every unit that ENDS inside its range (a unit it starts
 *  mid-way through — a grown tail — ends inside it too). */
export const unitIdsIn = (units: readonly Unit[], range: { start: number; end: number }): string[] =>
  units.filter(unit => unit.words.length > 0 && unit.end > range.start && unit.end <= range.end).map(unit => unit.id)

export const isShort = (unit: Unit): boolean => unit.words.length < MIN_DEDUPE_WORDS

function unitHeard(units: readonly Unit[], index: number, heard: Heard): boolean {
  const unit = units[index]

  if (unit.words.length === 0) {
    return true // nothing to say (a rule, an emoji, a bare code fence)
  }

  if (heard.units.has(unit.id)) {
    return true // this very sentence was consumed — whatever now sits around it
  }

  if (!isShort(unit)) {
    if (continuesLastHeard(unit, heard)) {
      return false
    }

    const runs = shinglesOf(unit.words)
    const known = runs.filter(run => heard.runs.has(run)).length

    return known >= HEARD_SHARE * runs.length && (known === runs.length || !resemblesHeardUnit(units, index, heard))
  }

  // A short unit is heard when it was heard NEXT TO one of its neighbours: "Repair round:"
  // after "…in a burst." was heard; a new "Done." after the same sentence was not.
  const before = units[index - 1]?.words.slice(-(SHINGLE - 1)) ?? []
  const after = units[index + 1]?.words.slice(0, SHINGLE - 1) ?? []

  if (index === 0 && heard.stream.startsWith(` ${unit.words.join(' ')} `)) {
    return true // the turn opened with it
  }

  if (before.length === 0 && after.length === 0) {
    return heardSequence(heard, unit.words)
  }

  if (before.length > 0 && heardSequence(heard, [...before, ...unit.words])) {
    return true
  }

  if (after.length > 0 && heardSequence(heard, [...unit.words, ...after])) {
    return true
  }

  // Inside an already-heard region: the next long unit was heard, so this one was read with it.
  const nextLong = units.slice(index + 1).findIndex(next => !isShort(next))

  return nextLong >= 0 && unitHeard(units, index + 1 + nextLong, heard)
}

/** Is this unit only a LOOK-ALIKE of a heard one ("Step 2 passed on every machine." after "Step 1
 *  …")? True when the unit that was heard still stands elsewhere in the text: the overlap is that
 *  sentence's own, so this one is new. When it is gone, this unit is that sentence, reworded.
 *  Swapping a word keeps a sentence's length; a rebuild that glued or cut one does not, and that
 *  copy is still a repeat. */
function resemblesHeardUnit(units: readonly Unit[], index: number, heard: Heard): boolean {
  const { words } = units[index]
  const runs = shinglesOf(words)

  return units.some((other, at) => {
    if (at === index || isShort(other) || Math.abs(other.words.length - words.length) > 1) {
      return false
    }

    const theirs = new Set(shinglesOf(other.words))

    return (
      runs.filter(run => theirs.has(run)).length >= HEARD_SHARE * runs.length &&
      (heard.units.has(other.id) || [...theirs].every(run => heard.runs.has(run)))
    )
  })
}

/** The turn's last heard words are a strict PREFIX of this unit (at least MIN_GROWN_PREFIX_WORDS
 *  long): the unit was cut mid-sentence while streaming and has grown since, so its tail is unread
 *  however much of it was heard. */
function continuesLastHeard(unit: Unit, heard: Heard): boolean {
  for (let k = unit.words.length - 1; k >= MIN_GROWN_PREFIX_WORDS; k -= 1) {
    if (heard.stream.endsWith(` ${unit.words.slice(0, k).join(' ')} `)) {
      return true
    }
  }

  return false
}

/** How many opening words of `unit` are exactly the last words this turn heard (0 when fewer
 *  than MIN_CONTINUED_PREFIX_WORDS): the unit was cut there while streaming and has grown since. */
function continuedPrefix(unit: Unit, heard: Heard): number {
  for (let k = unit.words.length - 1; k >= MIN_CONTINUED_PREFIX_WORDS; k -= 1) {
    if (heard.stream.endsWith(` ${unit.words.slice(0, k).join(' ')} `)) {
      return k
    }
  }

  return 0
}

/** How many opening words of `unit` are a whole unit this turn already heard (0 when fewer than
 *  MIN_CONTINUED_PREFIX_WORDS): the turn's text was rebuilt with no break after that unit, so it
 *  joined the next one ("Building now:**Build passed.**"). */
function mergedHeardPrefix(unit: Unit, heard: Heard): number {
  for (let k = unit.words.length - 1; k >= MIN_CONTINUED_PREFIX_WORDS; k -= 1) {
    const words = unit.words.slice(0, k)

    if (heard.units.has(`${spanHash(words.join(' '))}.0`) && heardSequence(heard, words)) {
      return k
    }
  }

  return 0
}

/** Where a not-heard long unit should start: its own start, or — when it grew in place after a
 *  long prefix was heard — the first word of its new tail (`unit.end` when that tail is too
 *  short to be worth a clip). */
function unheardStart(text: string, units: readonly Unit[], index: number, heard: Heard): number {
  const unit = units[index]

  if (continuedPrefix(unit, heard) === 0 && resemblesHeardUnit(units, index, heard)) {
    return unit.start
  }

  const runs = shinglesOf(unit.words)
  let lead = 0

  while (lead < runs.length && heard.runs.has(runs[lead])) {
    lead += 1
  }

  const continued = Math.max(continuedPrefix(unit, heard), mergedHeardPrefix(unit, heard))
  const fromWord = Math.max(lead === 0 ? 0 : lead + SHINGLE - 1, continued)

  // A heard prefix counts when it is long, or when it is the last thing this turn heard or a whole
  // unit it heard.
  if (fromWord === 0 || (fromWord < MIN_GROWN_PREFIX_WORDS && fromWord !== continued)) {
    return unit.start
  }

  // A short tail is skipped as reflow — unless the heard prefix is the LAST thing this turn heard:
  // then the unit was cut mid-sentence while streaming and the tail is its genuine ending.
  if (
    unit.words.length - fromWord < MIN_DEDUPE_WORDS &&
    !heard.stream.endsWith(` ${unit.words.slice(0, fromWord).join(' ')} `)
  ) {
    return unit.end
  }

  const at = rawWordOffset(text.slice(unit.start, unit.end), unit.words, fromWord)

  // No raw word lines up with the first unheard word: read the unit whole rather than guess.
  return at === null ? unit.start : unit.start + at
}

/** How far ahead to look for a sanitised word among the raw words before treating it as one the
 *  sanitiser added (a spelled-out symbol) rather than one the raw text carries. */
const ALIGN_WINDOW = 6

/**
 * Offset in `raw` of the word that sanitised word `target` came from. Sanitising (markdown, code,
 * links, braces) adds and drops words, so the two word lists are ALIGNED, not indexed: each
 * sanitised word is matched to the next equal raw word within a small window. Null when no later
 * sanitised word aligns either.
 */
function rawWordOffset(raw: string, words: readonly string[], target: number): number | null {
  const rawWords = [...raw.matchAll(WORD_RE)].map(match => ({ at: match.index ?? 0, word: match[0].toLowerCase() }))
  let next = 0

  for (let index = 0; index < words.length; index += 1) {
    const found = rawWords.slice(next, next + ALIGN_WINDOW).findIndex(candidate => candidate.word === words[index])

    if (found < 0) {
      continue // a word the sanitiser added: no raw counterpart
    }

    next += found

    if (index >= target) {
      return rawWords[next].at
    }

    next += 1
  }

  return null
}

/** The next region to read: the first run of unheard, CLOSED units. While the turn streams the
 *  last unit may still be growing, so a unit is closed only once more text follows it. */
interface Selection {
  start: number
  end: number
  /** False while the region runs into text still streaming — the chunker then holds its tail. */
  final: boolean
  /** The heard words just ahead of the region, for `hear`. */
  before: string[]
}

export function selectNext(
  text: string,
  pending: boolean,
  heard: Heard,
  silenced: (unit: Unit) => boolean = () => false
): Selection | null {
  const units = unitsOf(text)
  let start = -1
  let end = -1
  let before: string[] = []

  for (let index = 0; index < units.length; index += 1) {
    const unit = units[index]
    const closed = !pending || unit.end < text.length
    const regionEnd = units[index + 1]?.start ?? text.length

    if (start < 0) {
      if (silenced(unit) || unitHeard(units, index, heard)) {
        continue
      }

      if (!closed) {
        return null
      }

      const from = isShort(unit) ? unit.start : unheardStart(text, units, index, heard)

      if (from >= unit.end) {
        continue
      }

      start = from
      end = regionEnd
      before = units[index - 1]?.words.slice(-(SHINGLE - 1)) ?? []

      continue
    }

    if (!closed) {
      return { start, end, final: false, before }
    }

    if (silenced(unit) || unitHeard(units, index, heard)) {
      return { start, end, final: true, before }
    }

    end = regionEnd
  }

  return start < 0 ? null : { start, end, final: !pending, before }
}

/** Every unheard unit of `text` — what a 'current' Stop silences. */
export function unheardUnits(text: string, heard: Heard): Unit[] {
  const units = unitsOf(text)

  return units.filter((_, index) => !unitHeard(units, index, heard))
}
