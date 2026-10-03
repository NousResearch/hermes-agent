/**
 * Large-paste-to-attachment policy.
 *
 * Pasting more than the configured threshold (10,000 characters by default)
 * converts the content into a text
 * attachment instead of inserting it inline, keeping the composer clean and
 * preventing a single paste from flooding the input. Short pastes stay inline;
 * the configurable threshold's default and bounds live here with the policy.
 */

import { SLASH_COMMAND_RE } from '@hermes/shared'
import { clipUnits } from '@hermes/shared/text-clip'

/** Characters beyond which a plain-text paste becomes a `.txt` attachment. */
export const LARGE_PASTE_ATTACHMENT_THRESHOLD = 10_000

/** The same for a paste that starts with a slash command: left as text, Enter would run it. */
export const COMMAND_PASTE_ATTACHMENT_THRESHOLD = 3_000

/** savePastedText's byte cap (`electron/hardening.ts` COMPOSER_PASTE_MAX_BYTES); a paste kept inline honours it too. */
export const LARGE_PASTE_MAX_BYTES = 64 * 1024 * 1024

export const LARGE_PASTE_ATTACHMENT_THRESHOLD_MIN = 0
export const LARGE_PASTE_ATTACHMENT_THRESHOLD_MAX = 100_000

/** Missing or invalid preferences retain the existing paste behavior. */
export function normalizeLargePasteAttachmentThreshold(value: unknown): number {
  if (typeof value !== 'number' && (typeof value !== 'string' || value.trim() === '')) {
    return LARGE_PASTE_ATTACHMENT_THRESHOLD
  }

  const threshold = Number(value)

  return Number.isInteger(threshold) &&
    threshold >= LARGE_PASTE_ATTACHMENT_THRESHOLD_MIN &&
    threshold <= LARGE_PASTE_ATTACHMENT_THRESHOLD_MAX
    ? threshold
    : LARGE_PASTE_ATTACHMENT_THRESHOLD
}

/** Maximum source text retained exclusively for automatic title generation. */
export const LARGE_PASTE_TITLE_PREVIEW_CHARS = 1_000

/**
 * The paste's title preview: the longest grapheme prefix that fits in `maxChars` UTF-16 units.
 *
 * `slice(0, maxChars)` counts code UNITS, so a cut inside an astral character kept half of the
 * surrogate pair (`…context_engine  <half of 🧩>`). That half survives `JSON.stringify`, rides the
 * `prompt.submit` params as `title_preview`, and then aborts the admission's sqlite bind with
 * `UnicodeEncodeError: surrogates not allowed` — reported to the user as a bare "internal error"
 * with the prompt lost (#150281).
 */
export function pasteTitlePreview(text: string, maxChars: number = LARGE_PASTE_TITLE_PREVIEW_CHARS): string {
  return clipUnits(text, maxChars)
}

/**
 * True when a plain-text paste should be converted into a text attachment
 * rather than inserted inline. Only sheer size qualifies — rich clipboard
 * data, images, and files never route through this path (they have their own
 * pipelines upstream of this check).
 */
export function shouldConvertPasteToAttachment(
  text: string,
  threshold: number = SLASH_COMMAND_RE.test(text.trimStart())
    ? COMMAND_PASTE_ATTACHMENT_THRESHOLD
    : LARGE_PASTE_ATTACHMENT_THRESHOLD
): boolean {
  return typeof text === 'string' && threshold > 0 && text.length > threshold
}

// `electron/composer-paste.ts` names every saved paste `pasted_content_<stamp>_<hex>.txt`;
// staging into the session may append `-N`. Anything else is a real file.
const PASTED_CONTENT_FILE_RE = /(?:^|[\\/])pasted_content_[\w-]+\.txt$/

/** True for a large-paste file, whose chip reads "Pasted content" instead of its path. */
export function isPastedContentPath(path: string): boolean {
  return PASTED_CONTENT_FILE_RE.test(path)
}

const utf8ByteLength = (text: string) => new TextEncoder().encode(text).length

/** The paste's UTF-8 byte count when it is over `LARGE_PASTE_MAX_BYTES`, else
 *  null. One UTF-16 unit is at most three UTF-8 bytes, so a paste under a third
 *  of the cap is settled by its length, without encoding a copy. */
export function oversizedPasteBytes(text: string): null | number {
  if (text.length * 3 <= LARGE_PASTE_MAX_BYTES) {
    return null
  }

  const bytes = utf8ByteLength(text)

  return bytes > LARGE_PASTE_MAX_BYTES ? bytes : null
}

/** Human-readable size of a paste's UTF-8 bytes, for the attachment chip. */
export function pasteSizeLabel(text: string, bytes: number = utf8ByteLength(text)): string {

  if (bytes < 1024) {
    return `${bytes} B`
  }

  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(1)} KB`
  }

  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}
