// Cutting text to a length budget without breaking a character.
//
// `text.slice(0, n)` counts UTF-16 code units, so a cut can keep half of an
// emoji's surrogate pair (drawn as `�`, and refused by the backend's UTF-8
// encoder when it is sent back) or the first half of a flag, a skin-toned
// emoji, a ZWJ family or an accented letter. These helpers keep the same
// UTF-16 budget but only ever cut between grapheme clusters.

const graphemes = new Intl.Segmenter(undefined, { granularity: 'grapheme' })

// Clusters longer than this are vanishingly rare; it bounds how far past the
// budget a cut looks, so a multi-megabyte string is never segmented in full.
const CLUSTER_LOOKAROUND = 64

/** The longest prefix of whole grapheme clusters that fits in `max` UTF-16 units. */
export function clipUnits(text: string, max: number): string {
  if (max <= 0) {
    return ''
  }

  if (text.length <= max) {
    return text
  }

  let end = 0

  // The window runs a cluster's length past the budget: a window cut inside a cluster
  // (a flag's second half) would otherwise make its first half look whole.
  for (const { segment } of graphemes.segment(text.slice(0, max + CLUSTER_LOOKAROUND))) {
    if (end + segment.length > max) {
      break
    }

    end += segment.length
  }

  return text.slice(0, end)
}

/** The longest suffix of whole grapheme clusters that fits in `max` UTF-16 units. */
export function clipEndUnits(text: string, max: number): string {
  if (max <= 0) {
    return ''
  }

  if (text.length <= max) {
    return text
  }

  const windowStart = Math.max(0, text.length - max - CLUSTER_LOOKAROUND)
  const segments = Array.from(graphemes.segment(text.slice(windowStart)), ({ segment }) => segment)
  let start = text.length

  // The window's first segment may be the tail of a cluster that began before it.
  for (let i = segments.length - 1; i > (windowStart > 0 ? 0 : -1); i -= 1) {
    if (text.length - (start - segments[i]!.length) > max) {
      break
    }

    start -= segments[i]!.length
  }

  return text.slice(start)
}
