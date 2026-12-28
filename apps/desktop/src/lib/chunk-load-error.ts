// Chromium, Vite, Firefox and WebKit spellings of a code-split file that did not load: a replaced
// build, a broken bundle or a dropped connection, never a code bug.
const CHUNK_LOAD_ERROR =
  /Failed to fetch dynamically imported module|error loading (?:a )?dynamically imported module|Dynamically imported module .*couldn't be instantiated|Importing a module script failed|Unable to preload CSS for /u

/** A failed lazy-chunk fetch (missing/broken bundle piece), not a code bug. */
export function isChunkLoadError(error: unknown): boolean {
  return CHUNK_LOAD_ERROR.test(error instanceof Error ? error.message : String(error ?? ''))
}
