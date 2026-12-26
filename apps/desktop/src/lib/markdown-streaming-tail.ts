/**
 * Fast-path splitter for actively streaming markdown with a large unclosed
 * fenced code block at the tail (#173869).
 *
 * While a fenced block is still open and growing, re-running remark -> rehype
 * -> parse5 -> sanitize on the entire tail on every 40 ms flush causes 75-127 ms
 * main-thread long tasks. Splitting the unclosed tail lets Streamdown keep an
 * exact cache hit on the settled prefix while the growing code body renders in
 * a lightweight `<pre><code>` element until the closing fence arrives.
 */

import { REASONING_TAGS } from '@/lib/reasoning-blocks'

export interface StreamingUnclosedFence {
  codeBody: string
  language: string
  settledPrefix: string
}

const FENCE_OPEN_RE = /^[ ]{0,3}(`{3,}|~{3,})([^\n]*)$/
const REASONING_BLOCK_RE = new RegExp(`(?:<(${REASONING_TAGS})>[\\s\\S]*?<\\/\\1>\\s*)+`, 'gi')
const OPEN_REASONING_BLOCK_RE = new RegExp(`(^|\\n)[ \\t]*<(${REASONING_TAGS})>[\\s\\S]*$`, 'i')
const ANY_REASONING_TAG_RE = new RegExp(`</?(?:${REASONING_TAGS})\\b`, 'i')
const PREVIEW_MARKER_RE = /\[Preview:[^\]]+\]\(#preview[:/][^)]+\)/i

function hasOpenReasoningBlock(text: string): boolean {
  if (!ANY_REASONING_TAG_RE.test(text)) {
    return false
  }

  const closed = text.replace(REASONING_BLOCK_RE, '')

  return OPEN_REASONING_BLOCK_RE.test(closed) || ANY_REASONING_TAG_RE.test(closed)
}

function parseFenceOpen(line: string): { char: string; language: string; len: number } | null {
  const match = FENCE_OPEN_RE.exec(line)

  if (!match) {
    return null
  }

  const marker = match[1]
  const info = match[2]

  // Per CommonMark, backtick fence info strings cannot contain backticks.
  if (marker[0] === '`' && info.includes('`')) {
    return null
  }

  return {
    char: marker[0],
    len: marker.length,
    language: info.trim().split(/\s+/)[0] || ''
  }
}

function isFenceClose(line: string, openChar: string, openLen: number): boolean {
  let spaces = 0

  while (spaces < 3 && line[spaces] === ' ') {
    spaces++
  }

  if (line[spaces] !== openChar) {
    return false
  }

  let count = 0

  while (line[spaces + count] === openChar) {
    count++
  }

  return count >= openLen && line.slice(spaces + count).trim() === ''
}

function isSafeStreamingTailCodeBody(codeBody: string, minTailChars: number): boolean {
  if (codeBody.length < minTailChars) {
    return false
  }

  return !ANY_REASONING_TAG_RE.test(codeBody) && !PREVIEW_MARKER_RE.test(codeBody)
}

/**
 * If `text` ends inside an unclosed CommonMark fenced code block whose body is
 * at least `minTailChars` long, return the settled prefix, language tag, and
 * raw code body. Returns `null` whenever an open reasoning block (`<think>`,
 * `<thought>`, `<reasoning>`, ...) or preview marker is present so hidden
 * reasoning content can never leak into the fast-path `<pre><code>` element.
 */
export function splitStreamingUnclosedFence(text: string, minTailChars = 512): StreamingUnclosedFence | null {
  if (!text || text.length < minTailChars || hasOpenReasoningBlock(text)) {
    return null
  }

  let openChar = ''
  let openLen = 0
  let openLineStart = -1
  let bodyStart = -1
  let language = ''

  let pos = 0
  const len = text.length

  while (pos < len) {
    const nl = text.indexOf('\n', pos)
    const lineEnd = nl === -1 ? len : nl
    const rawLine = text.slice(pos, lineEnd)
    const line = rawLine.endsWith('\r') ? rawLine.slice(0, -1) : rawLine

    if (openChar === '') {
      const opened = parseFenceOpen(line)

      if (opened) {
        openChar = opened.char
        openLen = opened.len
        openLineStart = pos
        bodyStart = nl === -1 ? len : nl + 1
        language = opened.language
      }
    } else if (isFenceClose(line, openChar, openLen)) {
      openChar = ''
      openLen = 0
      openLineStart = -1
      bodyStart = -1
      language = ''
    }

    if (nl === -1) {
      break
    }

    pos = nl + 1
  }

  if (openChar === '' || openLineStart === -1 || bodyStart === -1) {
    return null
  }

  const codeBody = text.slice(bodyStart)

  return isSafeStreamingTailCodeBody(codeBody, minTailChars)
    ? { settledPrefix: text.slice(0, openLineStart), language, codeBody }
    : null
}
