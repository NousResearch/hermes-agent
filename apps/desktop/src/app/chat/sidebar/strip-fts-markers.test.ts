// Regression: the backend's session-search FTS layer wraps matched terms in
// literal '>>>' / '<<<' snippet() delimiters (persistence/sqlite/conversation/_store/search.py). The
// sidebar paints the snippet as plain text, so an unstripped marker renders
// rows titled ">>>foo<<<" (Aug 2026 desktop audit).
import { describe, expect, it } from 'vitest'

import { stripFtsMarkers } from './search-result-to-session'

describe('stripFtsMarkers', () => {
  it('strips multiple marked terms', () => {
    expect(stripFtsMarkers('>>>alpha<<< then >>>beta<<<')).toBe('alpha then beta')
  })
})
