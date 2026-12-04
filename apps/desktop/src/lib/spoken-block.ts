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
  const lower = text.toLowerCase()

  for (let n = Math.min(tag.length - 1, lower.length); n > 0; n--) {
    if (lower.endsWith(tag.slice(0, n))) {
      return n
    }
  }

  return 0
}

function closeIndex(body: string): number {
  return body.toLowerCase().indexOf(CLOSE)
}

/** Whether the reply opens with a spoken block (complete or still streaming). */
export function hasSpokenBlock(text: string): boolean {
  const start = leadingBlockStart(text)

  return start !== null && start >= 0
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

/** The reply without its leading spoken block (what the chat shows). A block
 *  still streaming is hidden whole, like a reasoning preamble. */
export function stripSpokenBlock(text: string): string {
  const start = leadingBlockStart(text)

  if (start === null) {
    return text
  }

  if (start === -1) {
    return ''
  }

  const body = text.slice(start + OPEN.length)
  const close = closeIndex(body)

  return close >= 0 ? body.slice(close + CLOSE.length).replace(/^\s+/, '') : ''
}
