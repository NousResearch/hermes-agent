// End-of-turn timing for the Voice Chat listener. A fixed silence hold is
// either dead air after a finished question or a cut-off mid-thought; the
// live transcript says which. A turn that reads as finished ends after the
// short hold, one that trails off ("and…", "um", "the") or has no transcript
// yet waits for the long one.

export const DEFAULT_ENDPOINT_MS = 600
export const DEFAULT_ENDPOINT_MAX_MS = 1_400

export type UtteranceShape = 'complete' | 'incomplete'

// A trailing word that promises more: conjunctions, fillers, articles,
// prepositions and possessives never end a thought.
const TRAILING_INCOMPLETE = new Set([
  'a',
  'about',
  'actually',
  'after',
  'ah',
  'an',
  'and',
  'as',
  'at',
  'because',
  'before',
  'but',
  'by',
  'cause',
  'er',
  'erm',
  'for',
  'from',
  'hmm',
  'if',
  'in',
  'into',
  'is',
  'like',
  'mm',
  'my',
  'of',
  'on',
  'or',
  'our',
  'so',
  'than',
  'that',
  'the',
  'their',
  'then',
  'to',
  'uh',
  'um',
  'unless',
  'until',
  'was',
  'what',
  'when',
  'where',
  'which',
  'while',
  'with',
  'your'
])

// Opening words of a question or a command: such an utterance is usually
// whole once the speaker pauses, even when the live transcript has no
// punctuation yet.
const COMPLETE_OPENERS = new Set([
  'are',
  'call',
  'can',
  'check',
  'could',
  'did',
  'do',
  'does',
  'find',
  'give',
  'how',
  'is',
  'open',
  'play',
  'read',
  'remind',
  'search',
  'send',
  'set',
  'should',
  'show',
  'start',
  'tell',
  'turn',
  'was',
  'what',
  'when',
  'where',
  'which',
  'who',
  'why',
  'will',
  'would'
])

const SENTENCE_END = /[.!?。！？]["'”’)\]]*$/u
const TRAILING_CONTINUATION = /[,;:\-–—…]$/u

function words(text: string): string[] {
  return text
    .toLowerCase()
    .replace(/[’']s\b/g, '')
    .split(/[^\p{L}\p{N}']+/u)
    .filter(Boolean)
}

/** Does the live transcript read as a finished turn? A bare stop phrase
 *  (`isStopPhrase`) is incomplete on purpose: "Stop. Actually, …" must not
 *  end at the period. */
export function utteranceShape(
  transcript: string,
  isStopPhrase: (text: string) => boolean = () => false
): UtteranceShape {
  const text = transcript.trim()
  const spoken = words(text)

  if (!spoken.length || isStopPhrase(text) || TRAILING_CONTINUATION.test(text)) {
    return 'incomplete'
  }

  if (TRAILING_INCOMPLETE.has(spoken[spoken.length - 1])) {
    return 'incomplete'
  }

  return SENTENCE_END.test(text) || COMPLETE_OPENERS.has(spoken[0]) ? 'complete' : 'incomplete'
}

export interface EndpointPrefs {
  /** A user-set `voice.silence_duration` (ms): a fixed hold that wins. */
  fixedMs: null | number
  endpointMs: number
  endpointMaxMs: number
  isStopPhrase?: (text: string) => boolean
}

const HOLD_FOR_SHAPE: Record<UtteranceShape, (prefs: EndpointPrefs) => number> = {
  complete: prefs => prefs.endpointMs,
  incomplete: prefs => Math.max(prefs.endpointMs, prefs.endpointMaxMs)
}

/** Silence (ms) that ends the turn, given the latest live transcript. */
export function endpointHoldMs(transcript: string, prefs: EndpointPrefs): number {
  return prefs.fixedMs ?? HOLD_FOR_SHAPE[utteranceShape(transcript, prefs.isStopPhrase)](prefs)
}
