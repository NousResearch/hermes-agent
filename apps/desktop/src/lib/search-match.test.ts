import { describe, expect, it } from 'vitest'

import { normalizeSearchQuery, scoreSearchDocument, type SearchDocument } from './search-match'

const score = (doc: SearchDocument, query: string) => scoreSearchDocument(doc, normalizeSearchQuery(query))

const ranked = (docs: SearchDocument[], query: string) =>
  docs
    .map(doc => ({ doc, score: score(doc, query) }))
    .filter(entry => entry.score > 0)
    .sort((a, b) => b.score - a.score)
    .map(entry => entry.doc)

describe('search relevance', () => {
  it('grades an exact label above every partial label match', () => {
    expect(score({ label: 'Model' }, 'model')).toBe(1)
    expect(score({ label: 'Model settings' }, 'model')).toBe(0.9)
    expect(score({ label: 'Default model' }, 'model')).toBe(0.85)
    expect(score({ label: 'Subagent model' }, 'model')).toBe(0.85)
    expect(score({ label: 'Submodeling' }, 'model')).toBe(0.7)
    expect(score({ label: 'Providers', keywords: ['model'] }, 'model')).toBe(0.5)
  })

  it('orders rows by that grade instead of source order', () => {
    const docs: SearchDocument[] = [
      { label: 'Providers', keywords: ['model'] },
      { label: 'Submodeling' },
      { label: 'Default model' },
      { label: 'Model settings' },
      { label: 'Model' }
    ]

    expect(ranked(docs, 'model').map(doc => doc.label)).toEqual([
      'Model',
      'Model settings',
      'Default model',
      'Submodeling',
      'Providers'
    ])
  })

  it('lets a curated natural-language alias name the destination it means', () => {
    const auxiliary: SearchDocument = {
      aliases: ['vision model', 'compression model'],
      label: 'Auxiliary models'
    }
    const compressionTimeout: SearchDocument = { label: 'Compression model timeout (s)' }

    expect(score(auxiliary, 'vision model')).toBe(0.96)
    expect(ranked([compressionTimeout, auxiliary], 'compression model')[0]).toBe(auxiliary)
  })

  it('matches multi-word partials across the label', () => {
    expect(score({ label: 'Subagent model' }, 'subag mod')).toBeGreaterThan(0)
    expect(score({ label: 'Auxiliary models' }, 'aux mod')).toBeGreaterThan(0)
    expect(score({ label: 'Subagent model' }, 'subag mod')).toBeGreaterThan(
      score({ label: 'Subagent provider', context: 'Model' }, 'subag mod')
    )
  })

  it('tolerates a typo or abbreviation in a word of six or more characters', () => {
    expect(score({ label: 'Fallback models' }, 'fallbak')).toBe(0.35)
    expect(score({ label: 'Fallback models' }, 'fallbk')).toBe(0.35)
    expect(score({ label: 'Fallback models' }, 'zebra')).toBe(0)
  })

  it('grades fuzzy matches below exact keyword and context matches', () => {
    expect(score({ label: 'Fallback models', keywords: ['fallbk'] }, 'fallbk')).toBe(0.5)
    expect(score({ label: 'Fallback models', description: 'fallbk' }, 'fallbk')).toBe(0.4)
    expect(score({ label: 'Fallback models', context: 'fallbk' }, 'fallbk')).toBe(0.5)
  })

  it('does not fuzz short words into unrelated rows', () => {
    expect(score({ label: 'Model' }, 'modl')).toBe(0)
    expect(score({ label: 'Model' }, 'mode')).toBe(0.9)
    expect(score({ label: 'Theme' }, 'there')).toBe(0)
    expect(score({ label: 'Light' }, 'right')).toBe(0)
    expect(score({ label: 'Sound' }, 'bound')).toBe(0)
    expect(score({ label: 'Reset' }, 'present')).toBe(0)
    expect(score({ label: 'Agent' }, 'argument')).toBe(0)
  })

  it('lets a label plus its breadcrumb outrank keyword-only prose', () => {
    expect(score({ label: 'Subagents', context: 'Model' }, 'subagent model')).toBe(0.58)
    expect(score({ label: 'Subagents', keywords: ['subagent model'] }, 'subagent model')).toBe(0.5)
  })

  it('treats CJK, Cyrillic, and Arabic diacritics as whole words', () => {
    expect(score({ label: '设置与搜索' }, '设置')).toBe(0.9)
    expect(score({ label: 'Настройки моделей' }, 'настройки')).toBe(0.9)
    expect(score({ label: 'مرحبا مَرْحَبًا' }, 'مَرْحَبًا')).toBe(0.85)
    expect(normalizeSearchQuery('  مرحبا   بك ').terms).toEqual(['مرحبا', 'بك'])
  })
})
