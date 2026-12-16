/**
 * Long answers are not read out whole: a voice says the start of a long reply (the intro and first
 * item of a list; the intro of a table or code answer) and then that the rest is in the chat. The cut
 * is a sentence or line boundary in the raw reply that does not move as more text streams in, so a
 * streaming feed that already spoke part of it stays a prefix of what it speaks.
 *
 * What the dropped tail asks the user is never dropped: a voice that stops before "Which one would you
 * like?" leaves the user waiting on a call that waits on them. Its last question is spoken after the
 * pointer to the chat, and when it asks for a pick, each dropped option is named first.
 */

/** Default word budget for an ordinary reply. */
export const LONG_REPLY_WORDS = 60
// Finished prose is cut only once it runs well past the cap (90 words by default).
const WORD_CUT_SLACK = 1.5

const LIST_ITEM_RE = /^[ \t]*(?:[-*•]|\d+[.)])[ \t]+\S.*$/gm
const LIST_LINE_RE = /^[ \t]*(?:[-*•]|\d+[.)])[ \t]+\S/
const TABLE_OR_CODE_RE = /^[ \t]*(?:\||```)/m
// A sentence end followed by white space (not a list number's "1."), or a line break.
const BOUNDARY_RE = /(?<!\d)[.!?…](?=\s)|\n/g

export interface CappedReply {
  /** The part to speak. */
  text: string
  /** Text follows the cut (the rest is left to the chat). */
  cut: boolean
  /** List items (or table rows) after the cut. */
  remainingItems: number
  /** The last sentence of the dropped tail that asks the user something ('' if none). Read it only
   *  once the reply is whole: a later question replaces it as text streams in. */
  ask: string
  /** When that ask is a pick: each dropped option as its name and first clause. */
  options: string[]
}

const wordCount = (text: string): number => text.split(/\s+/).filter(Boolean).length

// A direct request for a decision that does not end in "?" ("Let me know which one you want.").
const REQUEST_RE = /^(?:please\s+)?(?:let me know|tell me|confirm|choose|pick|select|decide|reply with)\b/i
const CHOICE_RE = /\b(?:which|choose|pick|prefer|select)\b/i
const MARKUP_RE = /\*\*|__|`|^[ \t]*(?:[-*•]|\d+[.)]|#+)[ \t]+/gm
const LINK_RE = /\[([^\]]+)\]\([^)]*\)/g
/** Characters that end a sentence, as a regex class body. Full-width and Arabic terminators too:
 *  a cut CJK or Arabic answer keeps its closing question, and a live reply keeps its paragraphs. */
export const SENTENCE_END_CHARS = '.!?…。！？؟'
const SENTENCE_RE = new RegExp(`[^${SENTENCE_END_CHARS}]+(?:[${SENTENCE_END_CHARS}]+|$)`, 'g')
const QUESTION_END_RE = /[?？؟]$/
const TABLE_ROW_RE = /^[ \t]*\|/
const TABLE_RULE_RE = /^[ \t]*\|?[ \t:|-]+$/
// "Name — what it is" / "Name: what it is".
const NAMED_RE = /^(.+?)(?:\s[—–-]\s|:\s)(.+)$/
const OPTION_CLAUSE_WORDS = 8

const plain = (text: string): string => text.replace(LINK_RE, '$1').replace(MARKUP_RE, '').replace(/\s+/g, ' ').trim()

const firstClause = (text: string, stop: RegExp): string =>
  text.split(stop)[0].trim().split(' ').slice(0, OPTION_CLAUSE_WORDS).join(' ')

function lastAsk(tail: string): string {
  const sentences = tail.split('\n').flatMap(line => (plain(line).match(SENTENCE_RE) ?? []).map(s => s.trim()))

  return sentences.reverse().find(s => QUESTION_END_RE.test(s) || REQUEST_RE.test(s)) ?? ''
}

/** One dropped option, short: "Hestia, contemporary American." (null: the line is not an option). */
function optionDigest(line: string, isListItem: boolean): null | string {
  if (TABLE_ROW_RE.test(line)) {
    const cells = line.split('|').map(plain).filter(Boolean)

    return cells.length > 1 ? `${cells[0]}, ${firstClause(cells[1], /[,;.(]/)}.` : null
  }

  const text = plain(line)
  const named = NAMED_RE.exec(text)

  if (named) {
    return `${named[1]}, ${firstClause(named[2], /[,;.(]/)}.`
  }

  return isListItem && text ? `${firstClause(text, /[;.(]|\s[—–]\s/)}.` : null
}

function tailOptions(tail: string, ask: string): string[] {
  const lines = tail.split('\n').filter(line => line.trim() && !plain(line).includes(ask))

  // A table's header is the row just above its rule; neither is an option.
  return lines
    .filter((line, i) => !TABLE_RULE_RE.test(line) && !TABLE_RULE_RE.test(lines[i + 1] ?? ''))
    .map(line => optionDigest(line, LIST_LINE_RE.test(line)))
    .filter((digest): digest is string => digest !== null)
}

function cutAt(raw: string, end: number, remainingItems: number): CappedReply | null {
  const tail = raw.slice(end)

  if (!tail.trim()) {
    return null
  }

  const ask = lastAsk(tail)
  const options = ask && CHOICE_RE.test(ask) ? tailOptions(tail, ask) : []

  return { ask, cut: true, options, remainingItems, text: raw.slice(0, end).trimEnd() }
}

/** The intro and the first item of a list, once anything follows that item. */
function listCut(raw: string): CappedReply | null {
  const items = [...raw.matchAll(LIST_ITEM_RE)]
  const first = items[0]

  return first ? cutAt(raw, first.index + first[0].length, items.length - 1) : null
}

/** A table or code block is not speakable: the intro before it. */
function blockCut(raw: string): CappedReply | null {
  const block = TABLE_OR_CODE_RE.exec(raw)

  if (!block) {
    return null
  }

  const rows = raw
    .slice(block.index)
    .split('\n')
    .filter(line => line.trim().startsWith('|')).length

  return cutAt(raw, block.index, Math.max(0, rows - 2))
}

/** An ordinary long reply: whole sentences up to the one that reaches the word budget. */
function wordCut(raw: string, streaming: boolean, maxWords: number): CappedReply | null {
  // Cutting a finished reply only a little past the cap saves seconds and costs the sentences that
  // matter. A streaming one holds at the cap instead: speaking past it and cutting back once the
  // slack is crossed would leave the spoken text ahead of the cut, and the speech paths only append.
  if (wordCount(raw) < maxWords * (streaming ? 1 : WORD_CUT_SLACK)) {
    return null
  }

  for (const match of raw.matchAll(BOUNDARY_RE)) {
    const end = match.index + match[0].length

    if (wordCount(raw.slice(0, end)) >= maxWords) {
      return cutAt(raw, end, 0)
    }
  }

  return null
}

interface SpokenReplyOptions {
  /** Raw voice.spoken_reply_max_words. Only zero and explicit null disable all cuts. */
  maxWords?: unknown
  streaming?: boolean
}

/** `streaming`: the reply is still being written; what it returns then is always a prefix of
 *  what any longer stream, or the finished reply, returns. */
export function capSpokenReply(raw: string, { maxWords, streaming = false }: SpokenReplyOptions = {}): CappedReply {
  const whole = { ask: '', cut: false, options: [], remainingItems: 0, text: raw }

  if (maxWords === 0 || maxWords === null) {
    return whole
  }

  const limit = typeof maxWords === 'number' && Number.isInteger(maxWords) && maxWords > 0 ? maxWords : LONG_REPLY_WORDS

  return listCut(raw) ?? blockCut(raw) ?? wordCut(raw, streaming, limit) ?? whole
}

/** What follows the spoken start of a cut reply: the options to pick from, the pointer to the chat,
 *  then its question, so the voice ends on what the user must answer. */
export function cutReplyClosing(capped: CappedReply, fullAnswerLine: string): string {
  return [...capped.options, fullAnswerLine, capped.ask].filter(Boolean).join(' ')
}
