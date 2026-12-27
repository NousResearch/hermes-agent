import { describe, expect, it } from 'vitest'

import { parseListFieldDraft } from './config-field'

describe('parseListFieldDraft', () => {
  it('trims entries and drops empty segments', () => {
    expect(parseListFieldDraft(' one, , two,   ')).toEqual(['one', 'two'])
  })
})
