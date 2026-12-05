import { describe, expect, it } from 'vitest'

import { profileTagLabel } from './profile-short-label'

describe('profileTagLabel', () => {
  it('uses word initials for multi-word names', () => {
    expect(profileTagLabel('Build Bot')).toBe('BB')
    expect(profileTagLabel('Hermes Agent')).toBe('HA')
  })

  it('splits hyphenated names into words', () => {
    expect(profileTagLabel('local-only')).toBe('LO')
  })

  it('takes the leading graphemes of a single-word name', () => {
    expect(profileTagLabel('fathom')).toBe('FAT')
    expect(profileTagLabel('Support')).toBe('SUP')
  })

  it('respects the max cap', () => {
    expect(profileTagLabel('Long Multi Word Name', 2)).toBe('LM')
    expect(profileTagLabel('extraordinary', 2)).toBe('EX')
  })

  it('falls back to the single-glyph label when no words survive', () => {
    expect(profileTagLabel('—')).toBe('?')
  })

  it('keeps emoji names whole', () => {
    expect(profileTagLabel('🤖')).toBe('🤖')
  })
})
