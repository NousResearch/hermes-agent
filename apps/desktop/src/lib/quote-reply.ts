/**
 * Quote-reply: turn a message (or a selection inside one) into a Markdown
 * blockquote the composer can seed. The quote travels as plain text — the
 * model reads a `> ` block as a citation, so no message id, RPC field, or
 * backend change is needed, and the draft survives reloads, queueing, and
 * rejected sends like any other text.
 */

/** Long replies are quoted as an excerpt: the model already has the full
 *  message in context, the quote only has to anchor which one. */
export const QUOTE_REPLY_MAX_CHARS = 1500

export function quoteBlock(text: string, maxChars = QUOTE_REPLY_MAX_CHARS): string {
  let body = text.replace(/\r\n?/g, '\n').trim()

  if (!body) {
    return ''
  }

  if (body.length > maxChars) {
    body = `${body.slice(0, maxChars).trimEnd()}…`
  }

  return body
    .split('\n')
    .map(line => (line.trim() ? `> ${line.trimEnd()}` : '>'))
    .join('\n')
}
