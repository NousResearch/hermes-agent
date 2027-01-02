import { describe, expect, it } from 'vitest'

import { refAttrs } from '@/components/assistant-ui/directive-text'
import { referenceKind } from '@/components/assistant-ui/reference-kinds'

describe('the inline reference contract', () => {
  it('normalises an unknown kind instead of emitting it raw', () => {
    // A kind CSS has no rule for would silently render unstyled; coercing to
    // `other` keeps it inside the system.
    expect(refAttrs('wat')['data-ref']).toBe('other')
    expect(referenceKind('wat')).toBe('other')
  })
})
