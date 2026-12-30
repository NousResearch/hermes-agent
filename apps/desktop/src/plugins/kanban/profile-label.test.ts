import { describe, expect, it } from 'vitest'

import { profileLabel } from './ui'
import type { KanbanProfile } from './types'

const roster: KanbanProfile[] = [
  { name: 'default', is_default: true, description: '', description_auto: false, display_name: 'Hermes Principal' },
  { name: 'technical_support', is_default: false, description: '', description_auto: false },
  { name: 'costs', is_default: false, description: '', description_auto: false, display_name: '  ' }
]

describe('profileLabel', () => {
  it('shows the display name when the profile has one', () => {
    expect(profileLabel(roster, 'default')).toBe('Hermes Principal')
  })

  it('falls back to the canonical id when no display name is set', () => {
    expect(profileLabel(roster, 'technical_support')).toBe('technical_support')
  })

  it('falls back to the canonical id for a whitespace-only display name', () => {
    expect(profileLabel(roster, 'costs')).toBe('costs')
  })

  it('passes non-profile actors through unchanged', () => {
    expect(profileLabel(roster, 'dutta')).toBe('dutta')
  })

  it('returns empty for a missing id', () => {
    expect(profileLabel(roster, null)).toBe('')
    expect(profileLabel(roster, undefined)).toBe('')
  })
})
