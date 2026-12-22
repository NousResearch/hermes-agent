import { useCallback, useRef, useState } from 'react'

import type { CatalogKind } from './catalog-data'
import { type CatalogFacets, type CatalogSortChoice, EMPTY_FACETS } from './catalog-query'

type ListFacet = 'sources' | 'categories' | 'tags'

const toggled = (list: string[], value: string) =>
  list.includes(value) ? list.filter(item => item !== value) : [...list, value]

/** Rail state for one catalog. `onChange` runs after every change so the
 *  browser can drop paging and selection that no longer apply. */
export function useCatalogFilters(_kind: CatalogKind, onChange: () => void) {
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
  // A source whose descriptor was retired leaves the rail with its selection.
  const dropSources = useCallback(
    (ids: string[]) => update(current => ({ ...current, sources: current.sources.filter(id => !ids.includes(id)) })),
    [update]
  )
  // A category row may fold several raw feed keys (case/slug duplicates); it
  // toggles them as one unit. `null` clears the whole facet.
  const toggleCategory = useCallback(
    (value: string | readonly string[] | null) =>
      update(current => {
        if (value === null) {
          return { ...current, categories: [] }
        }

        const values = typeof value === 'string' ? [value] : value
        const selected = new Set(current.categories)
        const allSelected = values.every(item => selected.has(item))
        const categories = allSelected
          ? current.categories.filter(item => !values.includes(item))
          : [...current.categories, ...values.filter(item => !selected.has(item))]

        return { ...current, categories }
      }),
    [update]
  )
  const toggleTag = useCallback((value: string | null) => toggleFacet('tags', value), [toggleFacet])
  const toggleInstalled = useCallback(
    () => update(current => ({ ...current, installedOnly: !current.installedOnly })),
    [update]
  )
  const toggleUpdates = useCallback(
    () => update(current => ({ ...current, updatesOnly: !current.updatesOnly })),
    [update]
  )
  const toggleLocked = useCallback(
    () => update(current => ({ ...current, lockedOnly: !current.lockedOnly })),
    [update]
  )
  // Cards and "See all" drill into one category rather than toggling it. A merged skills
  // category arrives as every raw key it folds, so the drill's chip reads checked.
  const chooseCategory = useCallback(
    (value: string | readonly string[]) =>
      update(current => ({ ...current, categories: typeof value === 'string' ? [value] : [...value], tags: [] })),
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
    dropSources,
    toggleCategory,
    toggleTag,
    toggleInstalled,
    toggleUpdates,
    toggleLocked,
    chooseCategory,
    clear,
    restore
  }
}

/** Descriptor-driven sources come and go with their provider. A retired source
 *  leaves the rail together with its selection, so the list does not stay
 *  narrowed to a source that no longer exists. Derived during render from the
 *  previously offered set, so there is no effect and no extra frame. */
export function useSourceRetirement(sources: Record<string, string> | undefined, selected: string[], drop: (ids: string[]) => void) {
  const offered = Object.keys(sources ?? {})
  const offeredKey = offered.join('\n')
  const [knownKey, setKnownKey] = useState(offeredKey)

  if (knownKey === offeredKey) {
    return
  }

  setKnownKey(offeredKey)
  const retired = knownKey.split('\n').filter(id => id && !offered.includes(id) && selected.includes(id))

  if (retired.length) {
    drop(retired)
  }
}
