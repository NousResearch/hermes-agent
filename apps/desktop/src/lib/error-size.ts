/** Error text above this many UTF-8 bytes is neither parsed nor shown: some of the patterns that read
 *  an error slow down sharply on megabytes of text, and nobody can read that much in a toast. */
export const MAX_ERROR_TEXT_BYTES = 100 * 1024

/** Whether *text* is over the limit. A string never has fewer UTF-8 bytes than its length, so only
 *  one that is short enough to be under the limit is ever encoded. */
export function isErrorTextTooLarge(text: string): boolean {
  return text.length > MAX_ERROR_TEXT_BYTES || new TextEncoder().encode(text).length > MAX_ERROR_TEXT_BYTES
}
