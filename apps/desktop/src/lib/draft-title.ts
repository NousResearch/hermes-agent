import { SLASH_COMMAND_RE } from '@hermes/shared'

import { composerQuoteLabelsIn } from './composer-quote'

/** Matches `agent/title_generator.py`'s MAX_DERIVED_TITLE_CHARS, so a draft
 *  doesn't visibly reflow the moment the backend's derived title replaces it. */
const MAX_DRAFT_TITLE_CHARS = 48

/** A line that is only a code-fence delimiter or only images, as in the backend's `_MARKUP_LINE_RE`. */
const MARKUP_LINE_RE = /^(?:(?:`{3,}|~{3,})\s*[^\s`]*|!\[[^\]]*\]\(\S*\)(?:\s+!\[[^\]]*\]\(\S*\))*)$/

/**
 * Name a draft after what the user has typed into it.
 *
 * The client-side twin of the backend's `derive_title`: first line that is more
 * than markup (a fence delimiter, an image) or else the first line, whitespace collapsed, cut on a word boundary. It runs before any session
 * exists, so it can't reach the real titler — a draft has no persisted row and
 * no opening message yet, which is exactly what `apply_instant_title` needs.
 *
 * Empty when there's nothing worth naming, so the caller keeps "New session"
 * rather than showing a title that says less than the placeholder.
 */
export function deriveDraftTitle(text: string): string {
  // A quote chip is an encoded body; the title names the draft after its label.
  const lines = composerQuoteLabelsIn(text)
    .split('\n')
    .map(candidate => candidate.trim())
    .filter(Boolean)
  const line = lines.find(candidate => !MARKUP_LINE_RE.test(candidate)) ?? lines[0]

  if (!line) {
    return ''
  }

  // A bare `/skin` names the draft after the command rather than the work, the
  // failure the backend titler summarizes away. Title from the argument instead;
  // with no argument there is no intent yet, so the placeholder stands.
  const body = (SLASH_COMMAND_RE.test(line) ? line.replace(/^\/\S+\s*/, '') : line).split(/\s+/).join(' ')

  if (body.length <= MAX_DRAFT_TITLE_CHARS) {
    return body
  }

  // Cut on a word boundary, unless that would throw away more than half of it.
  const cut = body.slice(0, MAX_DRAFT_TITLE_CHARS)
  const space = cut.lastIndexOf(' ')
  const kept = space > MAX_DRAFT_TITLE_CHARS / 2 ? cut.slice(0, space) : cut

  return `${kept.replace(/[\s,.;:—-]+$/, '')}…`
}
