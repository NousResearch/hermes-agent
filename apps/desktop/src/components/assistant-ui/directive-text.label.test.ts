import { describe, expect, it } from 'vitest'

import { refChipLabel } from './directive-text'

const URL_ID = 'https://internal.example:8443/dashboard/report?id=42#top'

describe('refChipLabel', () => {
  it('keeps an explicit port so two endpoints do not read as one', () => {
    expect(refChipLabel('url', URL_ID)).toBe('internal.example:8443/dashboard/report?id=42#top')
  })

  it('keeps the hash, which is how deep links are addressed', () => {
    expect(refChipLabel('url', 'https://github.com/o/r/pull/1#issuecomment-2')).toBe(
      'github.com/o/r/pull/1#issuecomment-2'
    )
  })

  it('still drops the scheme and a leading www, and trims a trailing slash', () => {
    expect(refChipLabel('url', 'https://www.example.com/')).toBe('example.com')
    expect(refChipLabel('url', 'http://example.com/docs/')).toBe('example.com/docs')
  })

  it('falls back to the raw id when the URL does not parse', () => {
    expect(refChipLabel('url', 'not a url')).toBe('not a url')
  })
})
