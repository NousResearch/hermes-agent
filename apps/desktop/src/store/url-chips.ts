/**
 * `display.url_chips` — whether a pasted or typed link is promoted to an
 * `@url:` chip or left as the plain text the user pasted (#155610).
 *
 * Chips exist for a reason: they keep a long URL from wrapping the composer and
 * they make the reference explicit rather than buried in prose. But the chip is
 * a lossy view of the reference (it shows host and path only), it cannot be
 * edited in place (#89079), and some payloads are meant to be taken literally
 * (a note-to-self, a prompt that quotes a URL). Opting out is a display choice,
 * so it never mutates model context: the same characters go out either way, and
 * the directive-vs-prose difference is the user's to make.
 *
 * On by default, matching every Hermes release so far.
 */

import { atom } from 'nanostores'

export const $urlChips = atom<boolean>(true)

export function setUrlChipsFromConfig(value: unknown): void {
  // config.yaml hands back whatever the user wrote: a bare `false`, the string
  // `"false"`, or a YAML `no`. Only an explicit off disables chipping.
  $urlChips.set(!(value === false || value === 'false' || value === 0 || value === 'off' || value === 'no'))
}

/** Test seam: force the setting without a config round-trip. */
export function setUrlChipsForTest(value: boolean): void {
  $urlChips.set(value)
}
