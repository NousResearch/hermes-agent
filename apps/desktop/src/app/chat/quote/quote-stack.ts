import { atom } from 'nanostores'

/**
 * Quote stack — the pending "quote + comment" pairs a user has built up in the
 * composer before sending.
 *
 * The flow (Codex-style quoting):
 *  1. The user selects a fragment of an assistant message.
 *  2. A floating "Quote" action turns that fragment into a {@link PendingQuote}
 *     and pushes it onto the stack (in selection order).
 *  3. Optionally the user attaches a free-text comment to any quote in the stack.
 *  4. The user types one shared request in the composer and sends.
 *  5. A `composer.middleware` contribution folds the whole stack + the request
 *     into a single outgoing message (see `quote-middleware.ts`), preserving the
 *     order of the quotes and each quote's association with its own comment.
 *
 * Everything format-related lives here as pure functions so the whole feature is
 * unit-testable without a DOM; the UI layers only read/write this store.
 */

/** One selected fragment, plus the user's optional comment about it. */
export type PendingQuote = {
  /** Stable id for React keys and per-quote edits. */
  id: string
  /** The message the fragment was selected from, when known. */
  messageId: string | null
  /** The selected fragment, trimmed. This is the only text quoted — never the
   *  whole message (the original bug quoted `getMessageText()`). */
  text: string
  /** The user's free-text comment about this specific quote; '' when none. */
  comment: string
}

/** The stack, in the order the quotes were added. Empty = nothing pending. */
export const $quoteStack = atom<PendingQuote[]>([])

let quoteCounter = 0

/** Monotonic, collision-safe id. Date keeps ids readable; the counter breaks
 *  ties when two quotes are added in the same millisecond. */
function nextQuoteId(): string {
  quoteCounter += 1
  return `quote-${Date.now()}-${quoteCounter}`
}

/**
 * Format arbitrary text as a Markdown blockquote, line by line. Blank lines
 * become a bare `>` so the quote keeps its paragraph structure. This is the
 * single place text becomes quoted — used for every pending quote.
 */
export function formatBlockquote(text: string): string {
  return text
    .split('\n')
    .map(line => (line.trim() ? `> ${line}` : '>'))
    .join('\n')
}

/**
 * Format one stack entry: the blockquoted fragment, then (when present) the
 * user's comment as a separate paragraph that follows it. Keeping the comment
 * out of the blockquote marks it as the user's own words, not quoted material,
 * while the blank-line adjacency ties it to the quote above it.
 */
export function formatQuoteEntry(quote: PendingQuote): string {
  const quoted = formatBlockquote(quote.text.trim())
  const comment = quote.comment.trim()
  return comment ? `${quoted}\n\n${comment}` : quoted
}

/**
 * Fold the stack + the shared request into the single message that goes to the
 * agent. Quote order is preserved (stack order), each comment stays glued to
 * its own quote, and the shared request — the actual instruction — comes last.
 *
 * Returns '' when there is nothing to send (empty stack and empty request), so
 * callers can treat it as "no-op".
 */
export function composeQuotedMessage(quotes: readonly PendingQuote[], commonRequest: string): string {
  const parts = quotes.map(formatQuoteEntry)
  const request = commonRequest.trim()
  if (request) {
    parts.push(request)
  }
  return parts.join('\n\n')
}

/**
 * Read a fragment out of a Selection-like object. Pure (takes the getter) so it
 * can be tested with a fake selection; the UI passes `() => window.getSelection()`.
 * Returns '' when there is no selection or it is collapsed.
 */
export function selectionQuoteText(getSelection: () => { toString(): string } | null): string {
  const selection = getSelection()
  return selection ? selection.toString().trim() : ''
}

/** Push a new quote (already-extracted fragment text) onto the stack. */
export function addQuote(messageId: string | null, text: string): PendingQuote {
  const quote: PendingQuote = { comment: '', id: nextQuoteId(), messageId, text: text.trim() }
  $quoteStack.set([...$quoteStack.get(), quote])
  return quote
}

/** Attach / replace the comment on one quote, by id. */
export function setQuoteComment(id: string, comment: string): void {
  $quoteStack.set($quoteStack.get().map(quote => (quote.id === id ? { ...quote, comment } : quote)))
}

/** Drop one quote from the stack, by id. */
export function removeQuote(id: string): void {
  $quoteStack.set($quoteStack.get().filter(quote => quote.id !== id))
}

/** Empty the stack (after a successful send, or an explicit "clear"). */
export function clearQuoteStack(): void {
  $quoteStack.set([])
}