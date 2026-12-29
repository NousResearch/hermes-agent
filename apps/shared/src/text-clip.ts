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
const CLUSTER_LOOKAHEAD = 64

/** The longest prefix of whole grapheme clusters that fits in `max` UTF-16 units. */
export function clipUnits(text: string, max: number): string {
  if (max <= 0) {
    return ''
  }

  if (text.length <= max) {
    return text
  }

  // Only the cluster at the cut is looked up, so a long prefix costs nothing per character. The
  // window runs a cluster's length past the budget: a window cut inside a cluster (a flag's second
  // half) would otherwise make its first half look whole.
  const atCut = graphemes.segment(text.slice(0, max + CLUSTER_LOOKAHEAD)).containing(max)

  return text.slice(0, atCut?.index ?? max)
}

/** The longest suffix of whole grapheme clusters that fits in `max` UTF-16 units. */
export function clipEndUnits(text: string, max: number): string {
  if (max <= 0) {
    return ''
  }

  if (text.length <= max) {
    return text
  }

  // The whole text, not a window: flags pair up from the start of their run.
  const cut = text.length - max
  const atCut = graphemes.segment(text).containing(cut)

  return text.slice(atCut && atCut.index < cut ? atCut.index + atCut.segment.length : cut)
}
