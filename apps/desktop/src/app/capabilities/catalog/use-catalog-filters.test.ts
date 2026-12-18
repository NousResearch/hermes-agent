// @vitest-environment jsdom
import { act, renderHook } from '@testing-library/react'
import { describe, expect, it } from 'vitest'

import { categoryValues, skillCategoryGrouping } from './skills-category-groups'
import { useCatalogFilters } from './use-catalog-filters'

const grouping = skillCategoryGrouping([
  ['ecommerce', { label: 'ecommerce', count: 23 }],
  ['e-commerce', { label: 'e-commerce', count: 2 }]
])

describe('chooseCategory', () => {
  it('drills a merged category on all of its folded raw keys and clears them in one toggle', () => {
    const { result } = renderHook(() => useCatalogFilters('skills', () => {}))

    act(() => result.current.chooseCategory(categoryValues('ecommerce', grouping)))

    expect(result.current.facets.categories).toEqual(['ecommerce', 'e-commerce'])

    act(() => result.current.toggleCategory(result.current.facets.categories))

    expect(result.current.facets.categories).toEqual([])
  })

  it('keeps a plain raw category selection for classic callers', () => {
    const { result } = renderHook(() => useCatalogFilters('skills', () => {}))

    act(() => result.current.chooseCategory('science'))

    expect(result.current.facets.categories).toEqual(['science'])
  })
})
