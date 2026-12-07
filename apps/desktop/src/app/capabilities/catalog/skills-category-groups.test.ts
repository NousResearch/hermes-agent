import { describe, expect, it } from 'vitest'

import {
  categoryCheckState,
  categoryKey,
  categoryValues,
  distinctCategoryCount,
  OTHER_CATEGORY_PARENT,
  skillCategoryGrouping,
  SKILLS_CATEGORY_PARENTS
} from './skills-category-groups'

const row = (value: string, label: string, count: number) => [value, { label, count }] as const

const tableRows = () =>
  SKILLS_CATEGORY_PARENTS.flatMap(([, names]) => names.map((name, index) => row(name, name, index + 1)))

describe('categoryKey', () => {
  it('folds case, separators and known near-slugs', () => {
    expect(categoryKey('AI Agents')).toBe('ai agents')
    expect(categoryKey('Ai Agents')).toBe('ai agents')
    expect(categoryKey('ai-agents')).toBe('ai agents')
    expect(categoryKey('ecommerce')).toBe('e commerce')
    expect(categoryKey('e-commerce')).toBe('e commerce')
    expect(categoryKey('educación')).toBe('education')
    expect(categoryKey('educacion')).toBe('education')
  })
})

describe('skillCategoryGrouping', () => {
  it('places every raw table category under its parent, with all eleven parents', () => {
    const grouping = skillCategoryGrouping(tableRows())

    expect(grouping.groups).toHaveLength(11)
    expect(grouping.groups.map(group => group.label).sort()).toEqual(
      SKILLS_CATEGORY_PARENTS.map(([parent]) => parent).sort()
    )
    expect(grouping.groups.some(group => group.label === OTHER_CATEGORY_PARENT)).toBe(false)
  })

  it('maps every raw category in the table to its declared parent', () => {
    const grouping = skillCategoryGrouping(tableRows())
    const byKey = new Map(grouping.categories.map(category => [category.key, category]))

    for (const [parent, names] of SKILLS_CATEGORY_PARENTS) {
      for (const name of names) {
        expect(byKey.get(categoryKey(name))?.parent, name).toBe(parent)
      }
    }
  })

  it('sorts parents by total skill count, largest first', () => {
    const grouping = skillCategoryGrouping([
      row('health', 'Health', 2),
      row('science', 'Science', 10),
      row('government', 'Government', 5)
    ])

    expect(grouping.groups.map(group => group.label)).toEqual(['Science & research', 'Government', 'Health & fitness'])
  })

  it('keeps unmapped categories in Other, last even when Other has the most skills', () => {
    const grouping = skillCategoryGrouping([
      row('science', 'Science', 1),
      row('mystery', 'Mystery', 1_000),
      row('another-odd-one', 'Another Odd One', 40)
    ])

    expect(grouping.groups.map(group => group.label)).toEqual(['Science & research', OTHER_CATEGORY_PARENT])
    expect(grouping.groups.at(-1)!.categories.map(category => category.label)).toEqual(
      expect.arrayContaining(['Mystery', 'Another Odd One'])
    )
  })

  it('merges case and slug duplicates into one entry while keeping every raw key', () => {
    const grouping = skillCategoryGrouping([
      row('ai-agents', 'AI Agents', 2),
      row('ai agents', 'Ai Agents', 3),
      row('ai_agents', 'ai-agents', 4)
    ])
    const [category] = grouping.categories

    expect(grouping.categories).toHaveLength(1)
    expect(category.label).toBe('AI Agents')
    expect(category.parent).toBe('AI')
    expect(category.count).toBe(9)
    expect(category.values).toEqual(['ai-agents', 'ai agents', 'ai_agents'])
  })

  it('merges ecommerce and e-commerce and fixes the other known casings', () => {
    const grouping = skillCategoryGrouping([
      row('ecommerce', 'ecommerce', 23),
      row('e-commerce', 'e-commerce', 2),
      row('ats', 'Ats', 7),
      row('b2b-marketplace', 'B2b Marketplace', 4),
      row('seo-aeo', 'seo-aeo', 1),
      row('ev-charging', 'ev-charging', 3),
      row('gpu-development', 'gpu-development', 53),
      row('ml-platforms', 'ml-platforms', 1),
      row('smb-finance', 'smb-finance', 2),
      row('educacion', 'educacion', 1)
    ])
    const labels = Object.fromEntries(grouping.categories.map(category => [category.key, category.label]))

    expect(labels['e commerce']).toBe('E-commerce')
    expect(grouping.categories.filter(category => category.key === 'e commerce')).toHaveLength(1)
    expect(labels.ats).toBe('ATS')
    expect(labels['b2b marketplace']).toBe('B2B Marketplace')
    expect(labels['seo aeo']).toBe('SEO & AEO')
    expect(labels['ev charging']).toBe('EV Charging')
    expect(labels['gpu development']).toBe('GPU Development')
    expect(labels['ml platforms']).toBe('ML Platforms')
    expect(labels['smb finance']).toBe('SMB Finance')
    expect(labels.education).toBe('Education')
  })

  it('orders subcategories by count and keeps a parent’s raw values for toggling', () => {
    const grouping = skillCategoryGrouping([
      row('research', 'research', 11),
      row('science', 'science', 526),
      row('Robotics Simulation', 'Robotics Simulation', 9),
      row('Robotics', 'Robotics', 14)
    ])
    const science = grouping.groups.find(group => group.label === 'Science & research')!

    expect(science.categories.map(category => category.label)).toEqual([
      'Science',
      'Robotics',
      'Research',
      'Robotics Simulation'
    ])
    expect(science.count).toBe(560)
    expect([...science.values].sort()).toEqual(['Robotics', 'Robotics Simulation', 'research', 'science'])
  })
})

describe('categoryCheckState', () => {
  it('reports checked, mixed and unchecked from the raw keys', () => {
    expect(categoryCheckState(['a', 'b'], [])).toBe('unchecked')
    expect(categoryCheckState(['a', 'b'], ['a'])).toBe('mixed')
    expect(categoryCheckState(['a', 'b'], ['a', 'b', 'c'])).toBe('checked')
  })
})

describe('canonical selection', () => {
  const grouping = skillCategoryGrouping([
    row('ecommerce', 'ecommerce', 23),
    row('e-commerce', 'e-commerce', 2),
    row('ai-agents', 'AI Agents', 3),
    row('ai agents', 'Ai Agents', 2)
  ])

  it('counts one merged category once', () => {
    expect(distinctCategoryCount(['ecommerce', 'e-commerce'])).toBe(1)
    expect(distinctCategoryCount(['ecommerce', 'e-commerce', 'ai-agents', 'ai agents'])).toBe(2)
  })

  it('matches a raw key whose label carries the canonical name', () => {
    const aliased = skillCategoryGrouping([
      row('autonomous-ai-agents', 'AI Agents', 5),
      row('ai-agents', 'ai-agents', 3)
    ])

    expect(aliased.categories).toHaveLength(1)
    expect(aliased.categories[0].label).toBe('AI Agents')
    expect(distinctCategoryCount(['autonomous-ai-agents', 'ai-agents'], aliased)).toBe(1)
    expect(distinctCategoryCount(['autonomous-ai-agents', 'ai-agents'])).toBe(2)
    expect(categoryValues('autonomous-ai-agents', aliased)).toEqual(['autonomous-ai-agents', 'ai-agents'])
  })

  it('expands a raw key to every folded key behind its category', () => {
    expect(categoryValues('ecommerce', grouping)).toEqual(['ecommerce', 'e-commerce'])
    expect(categoryValues('e-commerce', grouping)).toEqual(['ecommerce', 'e-commerce'])
    expect(categoryValues('ai agents', grouping)).toEqual(['ai-agents', 'ai agents'])
    expect(categoryValues('unknown', grouping)).toEqual(['unknown'])
  })
})
