// Repetitive-transcript hallucination guard — lockstep with
// speech/voice_mode_transcript.is_repetitive_hallucination.
//
// Background video, music, or ambient audio can cause Whisper/STT to fall into
// a decoding loop (or capture a looped background phrase) where the same short
// phrase is repeated many times in a single transcript. Treat transcripts
// dominated by such repetition as ambient noise rather than a user turn while
// leaving genuine human speech (including emphatic 2-3x interjections like
// "wait wait wait" or "no no no") untouched.

const MIN_REPETITIVE_TOKENS = 6
const MAX_PHRASE_TOKENS = 12
const MIN_PHRASE_REPEATS = 4
const MIN_SINGLE_TOKEN_REPEATS = 6
const LONG_SINGLE_WORD_CLAUSE_CHARS = 8

const TOKEN_RE = /[\p{L}\p{N}]+/gu
const CLAUSE_SPLIT_RE = /[.!?,;:\n。！？、،]+/u
const EDGE_NOISE_RE = /^[\s"'«»“”‘’\-—–]+|[\s"'«»“”‘’\-—–]+$/gu

function hasConsecutiveTokenLoop(tokens: readonly string[]): boolean {
  if (tokens.length < MIN_REPETITIVE_TOKENS) {
    return false
  }

  // Exact integer ceiling of 80% coverage (4/5) avoids floating-point drift.
  const minCovered = Math.ceil((tokens.length * 4) / 5)
  const maxStart = tokens.length - minCovered
  const maxPhraseLen = Math.min(MAX_PHRASE_TOKENS, Math.floor(tokens.length / MIN_PHRASE_REPEATS))

  for (let phraseLen = 1; phraseLen <= maxPhraseLen; phraseLen += 1) {
    const minRepeats = phraseLen === 1 ? MIN_SINGLE_TOKEN_REPEATS : MIN_PHRASE_REPEATS

    for (let start = 0; start <= maxStart; start += 1) {
      let repeats = 1

      while (start + (repeats + 1) * phraseLen <= tokens.length) {
        let matches = true

        for (let offset = 0; offset < phraseLen; offset += 1) {
          if (tokens[start + offset] !== tokens[start + repeats * phraseLen + offset]) {
            matches = false
            break
          }
        }

        if (!matches) {
          break
        }

        repeats += 1
      }

      if (repeats >= minRepeats && repeats * phraseLen >= minCovered) {
        return true
      }
    }
  }

  return false
}

function hasRepeatedClauseLoop(cleaned: string): boolean {
  const clauses = cleaned
    .split(CLAUSE_SPLIT_RE)
    .map(part => part.replace(EDGE_NOISE_RE, '').replace(/\s+/gu, ' ').trim())
    .filter(Boolean)

  if (clauses.length < MIN_PHRASE_REPEATS) {
    return false
  }

  const counts = new Map<string, number>()
  let totalChars = 0

  for (const clause of clauses) {
    counts.set(clause, (counts.get(clause) ?? 0) + 1)
    totalChars += Array.from(clause).length
  }

  if (totalChars === 0) {
    return false
  }

  const minCoveredChars = Math.ceil((totalChars * 4) / 5)

  for (const [clause, count] of counts) {
    const clauseChars = Array.from(clause).length
    const wordCount = (clause.match(TOKEN_RE) ?? []).length
    const minCount =
      wordCount >= 2 || clauseChars >= LONG_SINGLE_WORD_CLAUSE_CHARS ? MIN_PHRASE_REPEATS : MIN_SINGLE_TOKEN_REPEATS

    if (count >= minCount && count * clauseChars >= minCoveredChars) {
      return true
    }
  }

  return false
}

/**
 * True when `transcript` is dominated (>=80%) by a short phrase repeated many
 * times consecutively (or as repeated clauses across punctuation/CJK scripts).
 */
export function isRepetitiveTranscriptHallucination(transcript: string): boolean {
  const cleaned = (transcript || '').trim().toLowerCase()

  if (!cleaned) {
    return false
  }

  const tokens = cleaned.match(TOKEN_RE) ?? []

  if (hasConsecutiveTokenLoop(tokens)) {
    return true
  }

  return hasRepeatedClauseLoop(cleaned)
}
