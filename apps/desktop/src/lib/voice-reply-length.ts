/**
 * Long answers are not read out whole: a voice says the start of a long reply (the intro and first
 * item of a list; the intro of a table or code answer) and then that the rest is in the chat. The cut
 * is a sentence or line boundary in the raw reply that does not move as more text streams in, so a
 * streaming feed that already spoke part of it stays a prefix of what it speaks.
 */

/** Words of an ordinary reply spoken before the cut. */
export const LONG_REPLY_WORDS = 60

const LIST_ITEM_RE = /^[ \t]*(?:[-*•]|\d+[.)])[ \t]+\S.*$/gm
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
}

const wordCount = (text: string): number => text.split(/\s+/).filter(Boolean).length

function cutAt(raw: string, end: number, remainingItems: number): CappedReply | null {
  return raw.slice(end).trim() ? { cut: true, remainingItems, text: raw.slice(0, end).trimEnd() } : null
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

/** An ordinary long reply: whole sentences up to the one that reaches LONG_REPLY_WORDS. */
function wordCut(raw: string): CappedReply | null {
  for (const match of raw.matchAll(BOUNDARY_RE)) {
    const end = match.index + match[0].length

    if (wordCount(raw.slice(0, end)) >= LONG_REPLY_WORDS) {
      return cutAt(raw, end, 0)
    }
  }

  return null
}

export function capSpokenReply(raw: string): CappedReply {
  return listCut(raw) ?? blockCut(raw) ?? wordCut(raw) ?? { cut: false, remainingItems: 0, text: raw }
}
