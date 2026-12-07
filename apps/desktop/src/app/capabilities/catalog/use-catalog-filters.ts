import { useCallback, useRef, useState } from 'react'

import { type CatalogFacets, type CatalogSortChoice, EMPTY_FACETS } from './catalog-query'

type ListFacet = 'sources' | 'categories' | 'tags'

const toggled = (list: string[], value: string) =>
  list.includes(value) ? list.filter(item => item !== value) : [...list, value]

/** Rail state for one catalog. `onChange` runs after every change so the
 *  browser can drop paging and selection that no longer apply. */
export function useCatalogFilters(onChange: () => void) {
  const [facets, setFacets] = useState(EMPTY_FACETS)
  const [sort, setSortState] = useState<CatalogSortChoice>('auto')
  const onChangeRef = useRef(onChange)
  onChangeRef.current = onChange

  const update = useCallback((next: (current: CatalogFacets) => CatalogFacets) => {
    setFacets(next)
    onChangeRef.current()
  }, [])

  const toggleFacet = useCallback(
    (facet: ListFacet, value: string | null) =>
      update(current => ({ ...current, [facet]: value === null ? [] : toggled(current[facet], value) })),
    [update]
  )

  const setSort = useCallback((value: CatalogSortChoice) => {
    setSortState(value)
    onChangeRef.current()
  }, [])

  // Quiet: same state change without the caller's onChange. Clearing a search returns to the
  // browse default without dropping the Classic selection or its open detail pane.
  const setSortQuiet = useCallback((value: CatalogSortChoice) => setSortState(value), [])

  const toggleSource = useCallback((value: string | null) => toggleFacet('sources', value), [toggleFacet])
  const toggleCategory = useCallback((value: string | null) => toggleFacet('categories', value), [toggleFacet])
  const toggleTag = useCallback((value: string | null) => toggleFacet('tags', value), [toggleFacet])
  const toggleInstalled = useCallback(
    () => update(current => ({ ...current, installedOnly: !current.installedOnly })),
    [update]
  )
  const toggleUpdates = useCallback(
    () => update(current => ({ ...current, updatesOnly: !current.updatesOnly })),
    [update]
  )
  // Cards and "See all" drill into one category rather than toggling it.
  const chooseCategory = useCallback(
    (value: string) => update(current => ({ ...current, categories: [value], tags: [] })),
    [update]
  )
  const clear = useCallback(() => update(() => EMPTY_FACETS), [update])
  // Putting a drill-down's facets back exactly as they were is what makes its Back control a
  // real Back: the same query, rank and chips, not a cleared approximation.
  const restore = useCallback((next: CatalogFacets) => update(() => next), [update])

  return {
    facets,
    sort,
    setSort,
    setSortQuiet,
    toggleSource,
    toggleCategory,
    toggleTag,
    toggleInstalled,
    toggleUpdates,
    chooseCategory,
    clear,
    restore
  }
}
