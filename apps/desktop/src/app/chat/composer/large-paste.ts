/**
 * Large-paste-to-attachment policy.
 *
 * Pasting more than ~3k characters converts the content into a text
 * attachment instead of inserting it inline, keeping the composer clean and
 * preventing a single paste from flooding the input. Short pastes stay inline;
 * the threshold lives here so every paste handler shares one policy.
 */

/** Characters beyond which a plain-text paste becomes a `.txt` attachment. */
export const LARGE_PASTE_ATTACHMENT_THRESHOLD = 3_000

/**
 * Characters up to which a paste stays inline text when a busy Enter would
 * steer the running turn. A steer carries text only — an attachment chip in
 * the composer turns that Enter into a next-turn queue — so a paste meant to
 * correct the live turn has to remain text. Past this a paste attaches as
 * usual: a steer skips the `@file:` context-size guard, so only bounded text
 * may take that route.
 */
export const BUSY_PASTE_INLINE_MAX_CHARS = 100_000

/** savePastedText's byte cap (`electron/hardening.ts` COMPOSER_PASTE_MAX_BYTES); a paste kept inline honours it too. */
export const LARGE_PASTE_MAX_BYTES = 64 * 1024 * 1024

/** Maximum source text retained exclusively for automatic title generation. */
export const LARGE_PASTE_TITLE_PREVIEW_CHARS = 1_000

/**
 * True when a plain-text paste should be converted into a text attachment
 * rather than inserted inline. Only sheer size qualifies — rich clipboard
 * data, images, and files never route through this path (they have their own
 * pipelines upstream of this check).
 */
export function shouldConvertPasteToAttachment(
  text: string,
  threshold: number = LARGE_PASTE_ATTACHMENT_THRESHOLD
): boolean {
  return typeof text === 'string' && threshold > 0 && text.length > threshold
}

/**
 * `shouldConvertPasteToAttachment` for the composer's paste handler: when a
 * busy Enter would steer the live turn, a paste stays inline so it can, as
 * long as the whole draft stays within `BUSY_PASTE_INLINE_MAX_CHARS`.
 */
export function shouldAttachPaste(text: string, canSteer: boolean, draftChars = 0): boolean {
  if (!shouldConvertPasteToAttachment(text)) {
    return false
  }

  return !canSteer || draftChars + text.length > BUSY_PASTE_INLINE_MAX_CHARS
}

// `electron/composer-paste.ts` names every saved paste `pasted_content_<stamp>_<hex>.txt`;
// staging into the session may append `-N`. Anything else is a real file.
const PASTED_CONTENT_FILE_RE = /(?:^|[\\/])pasted_content_[\w-]+\.txt$/

/** True for a large-paste file, whose chip reads "Pasted content" instead of its path. */
export function isPastedContentPath(path: string): boolean {
  return PASTED_CONTENT_FILE_RE.test(path)
}

/** Human-readable size of a paste's UTF-8 bytes, for the attachment chip. */
export function pasteSizeLabel(text: string): string {
  const bytes = new TextEncoder().encode(text).length

  if (bytes < 1024) {
    return `${bytes} B`
  }

  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(1)} KB`
  }

  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}
