// Spoken block (`voice.spoken_reply`): on a voice-conversation turn the model
// may open its reply with `<spoken>…</spoken>`, a short conversational version
// written to be heard. The voice reads only that block; the chat shows only
// the rest. A reply without the block is spoken and shown whole, exactly as
// before. The model contract lives in speech/voice/spoken_reply.py.

const OPEN = '<spoken>'
const CLOSE = '</spoken>'

/** Index where a leading `<spoken>` starts (only whitespace before it), -1
 *  while the text is still a prefix of the tag (undecided), null for none. */
function leadingBlockStart(text: string): number | null {
  const start = text.length - text.trimStart().length
  const head = text.slice(start, start + OPEN.length).toLowerCase()

  if (head.length < OPEN.length) {
    return OPEN.startsWith(head) ? -1 : null
  }

  return head === OPEN ? start : null
}

/** Length of the longest suffix of `text` that is a proper prefix of `tag`. */
function partialSuffix(text: string, tag: string): number {
  // Compare the original tail, never an index into a lowercased copy: some
  // characters (`İ`) change length when lowercased and would shift offsets.
  for (let n = Math.min(tag.length - 1, text.length); n > 0; n--) {
    if (text.slice(text.length - n).toLowerCase() === tag.slice(0, n)) {
      return n
    }
  }

  return 0
}

const CLOSE_RE = /<\/spoken>/i

function closeIndex(body: string): number {
  return body.search(CLOSE_RE)
}

/** Whether the reply opens with a spoken block (complete or still streaming). */
export function hasSpokenBlock(text: string): boolean {
  const start = leadingBlockStart(text)

  return start !== null && start >= 0
}

/** Whether the reply's leading spoken block has been closed, so everything
 *  the voice will say is already in `speakableReplyText`. */
export function spokenBlockClosed(text: string): boolean {
  const start = leadingBlockStart(text)

  return start !== null && start >= 0 && closeIndex(text.slice(start + OPEN.length)) >= 0
}

/** The part of a (possibly still streaming) reply the voice should read.
 *  Only grows as `text` grows, so callers can feed it to a speech session by
 *  slicing past what they already sent. */
export function speakableReplyText(text: string): string {
  const start = leadingBlockStart(text)

  if (start === null) {
    return text
  }

  if (start === -1) {
    return ''
  }

  const body = text.slice(start + OPEN.length)
  const close = closeIndex(body)

  return close >= 0 ? body.slice(0, close) : body.slice(0, body.length - partialSuffix(body, CLOSE))
}

/** The reply without its leading spoken block (what the chat shows). While
 *  streaming, a block still arriving (or a block with nothing after it yet) is
 *  hidden whole, like a reasoning preamble. Once the message is `final`, the
 *  chat never goes blank: a reply that is only the block, or whose block never
 *  closed (barge-in, truncation), shows the block's text. */
export function stripSpokenBlock(text: string, final = false): string {
  const start = leadingBlockStart(text)

  if (start === null) {
    return text
  }

  if (start === -1) {
    return final ? text : ''
  }

  const body = text.slice(start + OPEN.length)
  const close = closeIndex(body)

  if (close < 0) {
    return final ? body.trim() : ''
  }

  const rest = body.slice(close + CLOSE.length).replace(/^\s+/, '')

  return rest || !final ? rest : body.slice(0, close).trim()
}
