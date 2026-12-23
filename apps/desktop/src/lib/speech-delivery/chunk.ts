/**
 * Span chunking for the delivery core. The core takes its chunker injected, so it stays pure and
 * unit-testable; production uses `continuousSentenceChunker`.
 */

import { aggregateSentenceUnits, CONTINUOUS_SPEECH_POLICY, cutSentences, isDegenerateSpeechUnit } from '@/lib/speech-text'
import type { SpeechUnit, SpeechUnitPolicy } from '@/lib/speech-text'

export interface DeliverySpan {
  text: string
  /** Span index, absolute and 0-based within the turn. */
  seq: number
  charRange: { start: number; end: number }
}

/** Chunking options. `final: false` means the turn text is still STREAMING: a trailing
 *  partial WORD (the character range the model has not finished emitting) is HELD BACK and
 *  re-chunked on a later sync, so no span boundary can fall inside a word. */
export interface ChunkOptions {
  final?: boolean
  /** Nothing is playing or warmed: the listener waits on this clip's synthesis, so cut it at the
   *  first sentence (`firstTargetChars`), as the turn's very first clip is. */
  burst?: boolean
}

/** Injected chunker. `startSeq` is the first uncommitted span index; `charBase` is the
 *  char offset of `text` within the turn's published text. */
export type SpanChunker = (
  text: string,
  startSeq: number,
  charBase: number,
  opts?: ChunkOptions
) => DeliverySpan[]

/** One span per sentence (`cutSentences`), flushing the tail so the last
 *  fragment is speakable. Offsets are recovered by locating each sentence in the
 *  source (sentences are trimmed substrings of it). */
export const sentenceChunker: SpanChunker = (text, startSeq, charBase) => {
  const { sentences } = cutSentences(text, true)
  const spans: DeliverySpan[] = []
  let cursor = 0

  for (const sentence of sentences) {
    const at = text.indexOf(sentence, cursor)
    const start = at >= 0 ? at : cursor
    const end = start + sentence.length
    cursor = end

    spans.push({
      text: sentence,
      seq: startSeq + spans.length,
      charRange: { start: charBase + start, end: charBase + end }
    })
  }

  return spans
}

/** A paragraph separator: a run containing a blank line. */
const PARAGRAPH_BREAK_RE = /\n[ \t]*\n[ \t]*/g

/** Offset just past the LAST complete paragraph (0 when none has completed yet). */
function lastParagraphBreak(text: string): number {
  let at = 0
  let match: RegExpExecArray | null

  PARAGRAPH_BREAK_RE.lastIndex = 0

  while ((match = PARAGRAPH_BREAK_RE.exec(text)) !== null) {
    at = PARAGRAPH_BREAK_RE.lastIndex
  }

  return at
}

/**
 * Offset just past the first COMPLETE sentence whose end reaches `target` characters from
 * the start of `text`. Returns 0 when no complete sentence is that far yet. The returned
 * offset always lands on a sentence boundary (word-safe) and swallows the trailing
 * whitespace so the next span does not begin with a space.
 */
function firstSentenceCut(text: string, target: number): number {
  const { sentences } = cutSentences(text, false)
  let scan = 0

  for (const sentence of sentences) {
    const at = text.indexOf(sentence, scan)
    const start = at >= 0 ? at : scan
    let end = start + sentence.length

    scan = end

    while (end < text.length && /\s/.test(text[end])) {
      end += 1
    }

    if (end >= target) {
      return end
    }
  }

  return 0
}

/** How much of a reply that is still streaming may be cut now (0 = hold). */
function streamingCut(text: string, firstUnit: boolean): number {
  const { firstTargetChars, targetChars } = CONTINUOUS_SPEECH_POLICY

  if (firstUnit) {
    // Fast first unit: the first sentence boundary that reaches `firstTargetChars`. If the
    // first sentence is not that long yet, HOLD — the next sync will have more.
    return firstSentenceCut(text, firstTargetChars)
  }

  // Rule 2: only complete paragraphs may be emitted while streaming; the in-progress
  // paragraph is held. A reply with no blank lines falls back to a sentence boundary.
  return lastParagraphBreak(text) || firstSentenceCut(text, targetChars)
}

/** Each speakable unit as its [first sentence start, last sentence end) range in `text`. */
function locateUnits(
  text: string,
  sentences: readonly string[],
  units: readonly SpeechUnit[]
): Array<{ start: number; end: number }> {
  let scan = 0

  const segments = sentences.map(sentence => {
    const start = Math.max(text.indexOf(sentence, scan), scan)

    scan = start + sentence.length

    return { start, end: scan }
  })

  let eaten = 0

  return units.flatMap(unit => {
    const first = segments[eaten]
    const last = segments[eaten + unit.sentenceCount - 1]

    eaten += unit.sentenceCount

    return first && last && !isDegenerateSpeechUnit(unit.text) ? [{ start: first.start, end: last.end }] : []
  })
}

/**
 * The production chunker: sentences aggregated into paragraph-sized spans.
 *
 * Each span is its own synthesis session, so every extra span is an audible gap; a reply should be
 * a handful of spans, not one per sentence. The core passes only the UNHEARD text and calls this on
 * every streaming snapshot, which gives three rules:
 *   1. The small first span (`firstTargetChars`, so speech starts promptly) is used once per turn,
 *      not once per call.
 *   2. While the turn streams, only complete paragraphs are cut; a reply with no blank line falls
 *      back to the first sentence end that reaches `targetChars`.
 *   3. While the turn streams, a trailing unit below `targetChars` is held to pack with later text.
 *
 * Every span is exactly `source.slice(charRange.start, charRange.end)` and consecutive spans touch,
 * so the spans joined together reproduce the source and no boundary falls inside a word.
 */
export const continuousSentenceChunker: SpanChunker = (text, startSeq, charBase, opts) => {
  const final = opts?.final ?? true

  if (!text) {
    return []
  }

  // Rule 1: the small first unit fires once per turn (startSeq === 0 = nothing committed), and
  // again when a later burst starts in silence (`burst`).
  const firstUnit = startSeq === 0 || Boolean(opts?.burst)
  const { firstTargetChars, targetChars } = CONTINUOUS_SPEECH_POLICY

  const headEnd = final ? text.length : streamingCut(text, firstUnit)

  if (headEnd <= 0) {
    return []
  }

  const head = text.slice(0, headEnd)
  const { sentences } = cutSentences(head, true)

  const policy: SpeechUnitPolicy = {
    ...CONTINUOUS_SPEECH_POLICY,
    firstTargetChars: firstUnit ? firstTargetChars : targetChars
  }

  const units = aggregateSentenceUnits(sentences, policy)

  const retained = locateUnits(text, sentences, units)

  if (retained.length === 0) {
    return []
  }

  // Rule 3 (FLOOR): while streaming, hold a trailing unit that has not reached the target
  // so it packs with the next sync's text instead of sounding as a short clip. The fast
  // first unit is exempt — it is small on purpose, once per turn.
  if (!final && !firstUnit && retained.length > 0) {
    const tail = retained[retained.length - 1]

    if (tail.end - tail.start < targetChars) {
      retained.pop()
    }

    if (retained.length === 0) {
      return []
    }
  }

  const emitEnd = final ? text.length : retained[retained.length - 1].end
  const spans: DeliverySpan[] = []

  for (let index = 0; index < retained.length; index += 1) {
    const start = index === 0 ? 0 : retained[index].start
    // CONTIGUOUS: a span ends exactly where the next begins, so the whitespace that
    // separates two sentences survives in one of the two spans.
    const end = index + 1 < retained.length ? retained[index + 1].start : emitEnd

    if (end <= start) {
      continue
    }

    spans.push({
      text: text.slice(start, end),
      seq: startSeq + spans.length,
      charRange: { start: charBase + start, end: charBase + end }
    })
  }

  return spans
}

/** Test/fallback chunker: one span per non-empty line — deterministic and offset-exact. */
export const lineChunker: SpanChunker = (text, startSeq, charBase) => {
  const spans: DeliverySpan[] = []
  let charCursor = 0

  for (const segment of text.split('\n')) {
    const start = charCursor
    const end = start + segment.length
    charCursor = end + 1

    if (segment.trim()) {
      spans.push({ text: segment, seq: startSeq + spans.length, charRange: { start: charBase + start, end: charBase + end } })
    }
  }

  return spans
}
