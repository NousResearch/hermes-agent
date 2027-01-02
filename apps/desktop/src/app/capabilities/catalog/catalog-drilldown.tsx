import { PLUGIN_CATEGORIES } from '@hermes/shared'
import { useCallback, useLayoutEffect, useState } from 'react'

import { PageBreadcrumb } from '@/app/redesign/page-breadcrumb'
import { useI18n } from '@/i18n'

import { type CatalogEntry, type CatalogKind, catalogLabel } from './catalog-data'
import type { CatalogFacets, CatalogSortChoice } from './catalog-query'
import { categoryKey, categoryLabel, type SkillCategoryGrouping } from './skills-category-groups'

const MARKET_TITLE = 'Hermes Market'

export interface CatalogDrilldown {
  category: string
  /** Every raw feed key behind the canonical category; the drill stays active while all are picked. */
  values: readonly string[]

  /** The shelves' own feed: frozen while drilled so the discovery's memoized grouping is never
   *  rebuilt against the narrowed category rows (and its paging survives Back). */
  previousEntries: CatalogEntry[]
  /** The facets Back puts back: the same chips and rank the shelf was reached under. */
  previousFacets: CatalogFacets
  previousQuery: string
  previousSort: CatalogSortChoice
  /** The content key the shelves were on; Back settles on it before restoring the offset. */
  returnKey: string
  /** The page's scroll offset at the click; restored once the shelves are mounted again. */
  scrollTop: number
}

interface UseCatalogDrilldownOptions {
  facets: CatalogFacets
  entries: CatalogEntry[]
  query: string
  sort: CatalogSortChoice
  /** The applied content key (facets + query + sort), used to know when Back has settled. */
  currentKey: string
  /** The redesigned catalog only: Classic keeps its plain category filter. */
  enabled: boolean
  /** The page's scroller (the redesign scrolls the page; Classic scrolls the tab). */
  scroller: () => HTMLElement | null
  /** Expanded raw keys for a category; merged skills categories check every folded key at once. */
  resolveValues?: (category: string) => readonly string[]
  onChoose: (values: readonly string[]) => void
  onRestoreFacets: (facets: CatalogFacets) => void
  onRestoreQuery: (query: string) => void
  onRestoreSort: (sort: CatalogSortChoice) => void
  /** The page header hides while a category page is open; the shell owns that frame. */
  onActiveChange?: (active: boolean) => void
}

/** A shelf's "See all" opens one category as its own page. Back returns the exact facets, query,
 *  rank and scroll offset the caller had instead of dropping them at a filtered top. */
export function useCatalogDrilldown({
  facets,
  entries,
  query,
  sort,
  currentKey,
  enabled,
  scroller,
  onChoose,
  onRestoreFacets,
  onRestoreQuery,
  onRestoreSort,
  onActiveChange,
  resolveValues
}: UseCatalogDrilldownOptions) {
  const [open, setOpen] = useState<CatalogDrilldown | null>(null)
  // Back keeps the closed record until the restored content key is rendered, so the shelves stay
  // mounted (same key, same entries) through the deferred query/sort settling.
  const [closed, setClosed] = useState<CatalogDrilldown | null>(null)
  // A chip change that leaves the drilled category no longer describes this page, so the trail is
  // derived from the facets rather than cleared in an effect (no one-frame stale Back).
  const active =
    enabled &&
    open &&
    open.values.length === facets.categories.length &&
    open.values.every(value => facets.categories.includes(value))
      ? open
      : null

  const drill = useCallback(
    (category: string) => {
      const values = resolveValues?.(category) ?? [category]

      if (!enabled) {
        onChoose(values)

        return
      }

      setClosed(null)
      // Chaining from the open category keeps the caller's original shelf and offset; entering
      // from the shelves again starts a fresh Back target.
      setOpen(
        active
          ? { ...active, category, values }
          : {
              category,
              values,
              previousEntries: entries,
              previousFacets: facets,
              previousQuery: query,
              previousSort: sort,
              returnKey: currentKey,
              scrollTop: scroller()?.scrollTop ?? 0
            }
      )
      onChoose(values)
      onActiveChange?.(true)
      // The new page opens at its head, so its breadcrumb is on screen; Back restores the offset.
      const node = scroller()

      if (node) {
        node.scrollTop = 0
      }
    },
    [currentKey, enabled, entries, facets, onActiveChange, onChoose, query, resolveValues, scroller, sort, active]
  )

  const back = useCallback(() => {
    if (!active) {
      return
    }

    setOpen(null)
    setClosed(active)
    onRestoreFacets(active.previousFacets)
    onRestoreQuery(active.previousQuery)
    onRestoreSort(active.previousSort)
    onActiveChange?.(false)
  }, [active, onActiveChange, onRestoreFacets, onRestoreQuery, onRestoreSort])

  /** Leaving the category page through Filters is not a Back: drop the record entirely so a
   *  later chip that happens to select the same category never resurrects a ghost trail. */
  const reset = useCallback(() => {
    setOpen(null)
    setClosed(null)
    onActiveChange?.(false)
  }, [onActiveChange])

  // Back restores the offset only after the restored facets/query/sort are the rendered ones.
  useLayoutEffect(() => {
    const record = closed

    if (!record || record.returnKey !== currentKey) {
      return
    }

    const node = scroller()

    if (node) {
      node.scrollTop = record.scrollTop

      if (typeof requestAnimationFrame === 'function') {
        requestAnimationFrame(() => {
          node.scrollTop = record.scrollTop
        })
      }
    }

    setClosed(null)
  }, [closed, currentKey, scroller])

  return { active, back, closed, drill, reset }
}

/** The drilled category's own page head (HADESK-387): Hermes Market › <Category>, H1 at 48, and
 *  the category's description over the row count. */
export function CatalogDrilldownHead({
  active,
  count,
  grouping,
  kind,
  onBack
}: {
  active: CatalogDrilldown | null
  count: number
  grouping?: SkillCategoryGrouping | null
  kind: CatalogKind
  onBack: () => void
}) {
  const { t } = useI18n()

  if (!active) {
    return null
  }

  const grouped =
    kind === 'skills'
      ? grouping?.categories.find(
          category => category.values.includes(active.category) || category.key === categoryKey(active.category)
        )
      : undefined
  const label =
    (kind === 'plugins' ? PLUGIN_CATEGORIES[active.category]?.label : undefined) ??
    grouped?.label ??
    (kind === 'skills' ? categoryLabel(active.category) : catalogLabel(active.category))
  const blurb = kind === 'plugins' ? PLUGIN_CATEGORIES[active.category]?.blurb : t.catalog.skillsFor(label)

  return (
    <header className="catalog-drilldown-head">
      <PageBreadcrumb items={[{ label: MARKET_TITLE, onClick: onBack }, { label }]} label={MARKET_TITLE} />
      <h1 className="catalog-drilldown-title">{label}</h1>
      <p className="catalog-drilldown-subtitle">
        {blurb ? (
          <>
            {blurb}
            <span aria-hidden className="catalog-drilldown-subtitle-divider">
              {' · '}
            </span>
          </>
        ) : null}
        {t.catalog.results(count)}
      </p>
    </header>
  )
}
