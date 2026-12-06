const profileGraphemes = new Intl.Segmenter(undefined, { granularity: 'grapheme' })

/** Keep combining marks and emoji sequences together without changing the rail's size. */
export function profileShortLabel(label: string): string {
  for (const { segment } of profileGraphemes.segment(label.trim())) {
    if (/[\p{L}\p{N}\p{Extended_Pictographic}\p{Regional_Indicator}]/u.test(segment)) {
      return segment
    }
  }

  return '?'
}

/** Tag-column label for the row identity mark: initials of up to {@link max}
 *  words when the name has several ('Build Bot' → 'BB'), else its first
 *  {@link max} graphemes ('fathom' → 'FAT'). The fixed-width column reads
 *  best in upper case; a name with no usable word-initial graphemes falls
 *  back to the single-glyph label. */
export function profileTagLabel(label: string, max = 3): string {
  const words = label.trim().split(/[\s_\-/.]+/).filter(Boolean)

  const source =
    words.length >= 2
      ? words
          .slice(0, max)
          .map(word => Array.from(profileGraphemes.segment(word))[0]?.segment ?? '')
          .join('')
      : Array.from(profileGraphemes.segment(label.trim()), part => part.segment)
          .slice(0, max)
          .join('')

  return source && /\p{L}|\p{N}/u.test(source)
    ? source.toUpperCase()
    : profileShortLabel(label).toUpperCase()
}
