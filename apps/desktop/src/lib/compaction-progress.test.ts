import { describe, expect, it } from 'vitest'

import { parseCompactionProgress } from './compaction-progress'

describe('parseCompactionProgress', () => {
  it('splits the narrated summary percent from its label', () => {
    expect(parseCompactionProgress('🗜️ Compression Context — summarizing… 38.42% (3,048/8,000 tok)')).toEqual({
      label: '🗜️ Compression Context — summarizing…',
      percent: 38.42
    })
  })

  it('reads a comma decimal separator', () => {
    expect(parseCompactionProgress('Compression Context — summarizing… 7,05%')?.percent).toBe(7.05)
  })

  it('takes a bare percent too, for a narrator that drops the token counts', () => {
    expect(parseCompactionProgress('Compression Context — summarizing… 7%')).toEqual({
      label: 'Compression Context — summarizing…',
      percent: 7
    })
  })

  it('stays unknown for the compaction lines that carry no fraction', () => {
    expect(parseCompactionProgress('🗜️ Compacting context — still summarizing earlier conversation…')).toBeNull()
    expect(parseCompactionProgress('✓ Context compaction complete — continuing turn...')).toBeNull()
    expect(parseCompactionProgress('')).toBeNull()
    expect(parseCompactionProgress(undefined)).toBeNull()
  })

  it('refuses a malformed percent instead of guessing one', () => {
    expect(parseCompactionProgress('38 % of the summary')).toBeNull()
    expect(parseCompactionProgress('compacting 138%')).toBeNull()
  })

  it('clamps to a real percentage', () => {
    expect(parseCompactionProgress('100% done')?.percent).toBe(100)
  })
})
