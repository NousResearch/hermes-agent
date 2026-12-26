import { normalize } from './text'

/** One searchable row: its visible name, the words it also answers to, and its place in the UI. */
export interface SearchDocument {
  /** Curated natural-language names (`"subagent model"`, `"backup model"`). An exact alias
   *  ranks just under an exact label, above every partial label match. */
  aliases?: readonly string[]
  /** Breadcrumb the row belongs to (`Model`, `Settings › Appearance`). */
  context?: string
  description?: string
  keywords?: readonly string[]
  label: string
}

/** A query normalized once, then scored against every row on a keystroke. */
export interface SearchQuery {
  needle: string
  terms: readonly string[]
}

const WORD_SPLIT = /[^\p{L}\p{M}\p{N}]+/u
const EMPTY_ALIASES: readonly string[] = []
const EMPTY_WORDS: readonly string[] = []

/**
 * Split and lower-case the query once per render pass. Every row reuses it, so a keystroke
 * does not allocate a query string per candidate.
 */
export function normalizeSearchQuery(query: string): SearchQuery {
  const needle = normalize(query).replace(/\s+/g, ' ')

  return { needle, terms: needle ? needle.split(' ') : [] }
}

/**
 * True when `a` and `b` differ by one edit. Only words of six characters or more and sharing
 * their first character qualify, so five-letter words cannot fuzzy into unrelated rows
 * ("theme"/"there", "light"/"right").
 */
function withinOneEdit(a: string, b: string): boolean {
  if (a.length < 6 || b.length < 6 || a[0] !== b[0] || Math.abs(a.length - b.length) > 1) {
    return false
  }

  let i = 0
  let j = 0
  let edits = 0

  while (i < a.length && j < b.length) {
    if (a[i] === b[j]) {
      i += 1
      j += 1
      continue
    }

    if (++edits > 1) {
      return false
    }

    if (a.length > b.length) {
      i += 1
    } else if (b.length > a.length) {
      j += 1
    } else {
      i += 1
      j += 1
    }
  }

  return edits + (a.length - i) + (b.length - j) <= 1
}

/**
 * `fallbk` → fallback: an ordered-character abbreviation of a longer word. The first character
 * must agree and a fifth of the word may not be skipped, so `agent` never matches `argument`.
 */
function isOrderedAbbreviation(term: string, word: string): boolean {
  if (term.length < 6 || word.length <= term.length || term[0] !== word[0]) {
    return false
  }

  if (term.length / word.length < 0.6 || word.length - term.length > 2) {
    return false
  }

  let index = 1

  for (let i = 1; i < word.length && index < term.length; i += 1) {
    if (word[i] === term[index]) {
      index += 1
    }
  }

  return index === term.length
}

/** A typed term is a typo/abbreviation of a whole word in a label or alias. */
function wordLooksLike(term: string, word: string): boolean {
  return withinOneEdit(term, word) || isOrderedAbbreviation(term, word)
}

/**
 * One term against one row: 2 when a literal substring appears anywhere, 1 when only the
 * label or an alias fuzzily resembles it, 0 when it does not match. Fuzzy matching never reads
 * keyword, context, or description prose.
 */
function termMatchRank(
  term: string,
  label: string,
  keywords: string,
  context: string,
  description: string,
  aliases: readonly string[],
  labelWords: readonly string[],
  aliasWords: readonly string[]
): 0 | 1 | 2 {
  if (
    label.includes(term) ||
    keywords.includes(term) ||
    context.includes(term) ||
    description.includes(term) ||
    aliases.some(alias => alias.includes(term))
  ) {
    return 2
  }

  if (term.length < 6) {
    return 0
  }

  return labelWords.some(word => wordLooksLike(term, word)) ||
    aliasWords.some(word => wordLooksLike(term, word))
    ? 1
    : 0
}

/** 0 when a term is missing, 1 when every term matched literally, 2 when any needed a fuzzy match. */
function documentMatchRank(
  terms: SearchQuery['terms'],
  label: string,
  keywords: string,
  context: string,
  description: string,
  aliases: readonly string[],
  labelWords: readonly string[],
  aliasWords: readonly string[]
): 0 | 1 | 2 {
  let fuzzy = false

  for (const term of terms) {
    const rank = termMatchRank(term, label, keywords, context, description, aliases, labelWords, aliasWords)

    if (rank === 0) {
      return 0
    }

    if (rank === 1) {
      fuzzy = true
    }
  }

  return fuzzy ? 2 : 1
}

/** The relevance grade for a row whose every term already matched. */
function rankMatchedDocument({
  aliases,
  context,
  fuzzy,
  keywords,
  label,
  labelWords,
  needle,
  terms
}: {
  aliases: readonly string[]
  context: string
  fuzzy: boolean
  keywords: string
  label: string
  labelWords: readonly string[]
  needle: string
  terms: SearchQuery['terms']
}): number {
  if (label === needle) {
    return 1
  }

  if (aliases.includes(needle)) {
    return 0.96
  }

  if (label.startsWith(needle)) {
    return 0.9
  }

  if (aliases.some(alias => alias.startsWith(needle))) {
    return 0.88
  }

  if (labelWords.includes(needle)) {
    return 0.85
  }

  if (labelWords.some(word => word.startsWith(needle))) {
    return 0.8
  }

  if (label.includes(needle)) {
    return 0.7
  }

  if (terms.every(term => label.includes(term))) {
    return 0.66
  }

  if (aliases.some(alias => terms.every(term => alias.includes(term)))) {
    return 0.62
  }

  // One term in the label, the rest in the breadcrumb (e.g. "subagent model" on "Subagents").
  if (
    terms.some(term => label.includes(term)) &&
    terms.every(term => label.includes(term) || context.includes(term))
  ) {
    return 0.58
  }

  if (keywords && terms.every(term => keywords.includes(term))) {
    return 0.5
  }

  if (context && terms.every(term => context.includes(term))) {
    return 0.5
  }

  return fuzzy ? 0.35 : 0.4
}

/**
 * Relevance grade: exact label > exact curated alias > label prefix > alias prefix > whole word >
 * word prefix > label substring > every term in the label > every term in an alias > label +
 * context > keyword/context only > description-only > fuzzy label/alias.
 */
export function scoreSearchDocument(doc: SearchDocument, query: SearchQuery): number {
  const { needle, terms } = query

  if (!needle || terms.length === 0) {
    return 0
  }

  const label = normalize(doc.label)
  const keywords = normalize(doc.keywords?.join(' ') ?? '')
  const context = normalize(doc.context ?? '')
  const description = normalize(doc.description ?? '')
  const aliases = doc.aliases?.length ? doc.aliases : EMPTY_ALIASES
  const labelWords = label.split(WORD_SPLIT).filter(Boolean)
  const aliasWords = aliases.length
    ? aliases.flatMap(alias => alias.split(WORD_SPLIT).filter(Boolean))
    : EMPTY_WORDS
  const match = documentMatchRank(
    terms,
    label,
    keywords,
    context,
    description,
    aliases,
    labelWords,
    aliasWords
  )

  if (match === 0) {
    return 0
  }

  return rankMatchedDocument({
    aliases,
    context,
    fuzzy: match === 2,
    keywords,
    label,
    labelWords,
    needle,
    terms
  })
}
