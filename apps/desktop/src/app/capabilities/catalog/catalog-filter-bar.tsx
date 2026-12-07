import { type ReactNode, useId, useMemo, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover'
import { SegmentedControl } from '@/components/ui/segmented-control'
import { useI18n } from '@/i18n'
import {
  Category as IconCategory,
  Database as IconDatabase,
  Filter2 as IconFilter2,
  RosetteDiscountCheck as IconRosetteDiscountCheck
} from '@/lib/icons'
import { usePortalShell } from '@/store/shell-variant'

import { type CatalogKind, catalogLabel } from './catalog-data'
import type { FacetRow } from './catalog-filters'
import type { CatalogFacets } from './catalog-query'
import { categoryCheckState, skillCategoryGrouping } from './skills-category-groups'
import { CatalogCategoryFacet } from './skills-category-menu'

interface CatalogFilterBarProps {
  kind: CatalogKind
  sources: string[]
  sourceLabels?: Record<string, string>
  categories: ReadonlyArray<readonly [string, { label: string; count: number }]>
  tags: FacetRow[]
  facets: CatalogFacets
  onSource: (value: string | null) => void
  onCategory: (value: string | readonly string[] | null) => void
  onTag: (value: string | null) => void
  onInstalled: () => void
  onUpdates: () => void
  /** Installed entries with an upstream update; the chip shows only when > 0. */
  updateCount: number
  onClear: () => void
  sortControl: ReactNode
  actions: ReactNode
  resultCount: number
  /** Render Sort beside Filters (row 2) instead of inside the popover (classic/HADESK-336). */
  sortInline?: boolean
}

/** Chips shown before the rest collapse behind "+N"; a selected chip always shows. */
const VISIBLE_CHIPS = 3

const sourceFacetLabel = (value: string, tierLabel: string | undefined, sourceLabels?: Record<string, string>) =>
  tierLabel ?? sourceLabels?.[value] ?? catalogLabel(value)

/** The popover's "Sort by" field; row 2 hides it because Sort stands beside Filters (HADESK-336). */
function FilterSortField({ control, inline, label }: { control: ReactNode; inline: boolean; label: string }) {
  if (inline) {
    return null
  }

  return (
    <div className="flex flex-col gap-2">
      <span className="text-xs text-(--ui-text-tertiary)">{label}</span>
      {control}
    </div>
  )
}

/** The standalone Sort control, right after Filters on row 2 (HADESK-336). */
function FilterRowSort({ inline, control }: { inline: boolean; control: ReactNode }) {
  return inline && control ? <div className="catalog-filter-sort">{control}</div> : null
}

export function CatalogFilterBar(props: CatalogFilterBarProps) {
  const { t } = useI18n()
  const c = t.catalog
  const panelId = useId()
  const redesign = usePortalShell()
  const [mode, setMode] = useState<'categories' | 'sources'>('categories')
  // Plugins file the source facet by trust tier; skills by registry.
  const tiers = props.kind === 'plugins'
  const tierLabel = (value: string) => (tiers ? c.tierLabels[value as keyof typeof c.tierLabels] : undefined)
  const [expanded, setExpanded] = useState(false)
  const [more, setMore] = useState(false)

  // The grouped skills taxonomy is a redesign surface; classic keeps its chips.
  // Skills folds raw case/slug variants into one chip; Plugins keeps its exact
  // nine-category list and single-value chips untouched.
  const grouping = useMemo(
    () => (redesign && props.kind === 'skills' ? skillCategoryGrouping(props.categories) : null),
    [props.kind, props.categories, redesign]
  )
  const categoryRows = useMemo(() => {
    if (!grouping) {
      return props.categories.map(([value, meta]) => ({
        value,
        label: catalogLabel(meta.label),
        values: [value] as readonly string[]
      }))
    }

    return grouping.categories
      .map(category => ({ value: category.key, label: category.label, values: category.values }))
      .sort((a, b) => a.label.localeCompare(b.label))
  }, [grouping, props.categories])
  const sourceRows = props.sources.map(value => ({
    value,
    label: sourceFacetLabel(value, tierLabel(value), props.sourceLabels),
    values: [value] as readonly string[]
  }))
  const rows = mode === 'categories' ? categoryRows : sourceRows
  const selected = props.facets[mode]
  const isSelected = (row: (typeof rows)[number]) => row.values.every(value => selected.includes(value))
  const selectValues = (values: readonly string[] | null) =>
    mode === 'categories' ? props.onCategory(values) : props.onSource(values?.[0] ?? null)

  // Picking the last unselected chip means every value is on: that is "All".
  const onSelect = (row: (typeof rows)[number] | null) =>
    selectValues(
      row === null || (!isSelected(row) && rows.every(candidate => candidate === row || isSelected(candidate)))
        ? null
        : row.values
    )

  const visible = rows.filter((row, index) => index < VISIBLE_CHIPS || isSelected(row))
  const overflow = rows.filter(row => !visible.includes(row))

  const categoryCount = grouping
    ? grouping.categories.filter(
        category => categoryCheckState(category.values, props.facets.categories) !== 'unchecked'
      ).length
    : props.facets.categories.length
  const activeCount =
    categoryCount +
    props.facets.sources.length +
    props.facets.tags.length +
    Number(props.facets.updatesOnly)

  return (
    <div className="catalog-filter-bar" data-catalog-filters>
      <div className="catalog-filter-row">
        <div className="catalog-filter-mode">
          <SegmentedControl
            onChange={setMode}
            options={[
              { id: 'categories', label: c.category, icon: IconCategory },
              { id: 'sources', label: tiers ? c.tier : c.source, icon: tiers ? IconRosetteDiscountCheck : IconDatabase }
            ]}
            sizing="content"
            value={mode}
          />
        </div>
        <div className="catalog-filter-chips">
          <Button
            aria-pressed={!selected.length}
            onClick={() => onSelect(null)}
            size="xs"
            variant={!selected.length ? 'default' : 'outline'}
          >
            {t.skills.all}
          </Button>
          <span aria-hidden className="px-1 text-(--ui-text-quaternary)">
            /
          </span>
          {visible.map(row => (
            <Button
              aria-pressed={isSelected(row)}
              key={row.value}
              onClick={() => onSelect(row)}
              size="xs"
              variant={isSelected(row) ? 'default' : 'outline'}
            >
              {row.label}
            </Button>
          ))}
          {overflow.length > 0 && (
            <Popover onOpenChange={setMore} open={more}>
              <PopoverTrigger asChild>
                <Button aria-label={c.more} size="xs" variant="secondary">{`+${overflow.length}`}</Button>
              </PopoverTrigger>
              <PopoverContent align="start" className="w-72 max-h-80 overflow-y-auto p-2" variant="menu">
                <div className="flex flex-wrap gap-1.5">
                  {overflow.map(row => (
                    <Button
                      aria-pressed={isSelected(row)}
                      key={row.value}
                      onClick={() => onSelect(row)}
                      size="xs"
                      variant={isSelected(row) ? 'default' : 'outline'}
                    >
                      {row.label}
                    </Button>
                  ))}
                </div>
              </PopoverContent>
            </Popover>
          )}
        </div>
        {(props.updateCount > 0 || props.facets.updatesOnly) && (
          <Button
            aria-pressed={props.facets.updatesOnly}
            onClick={props.onUpdates}
            size="xs"
            variant={props.facets.updatesOnly ? 'default' : 'outline'}
          >
            {c.updatesAvailable(props.updateCount)}
          </Button>
        )}
        <div className="catalog-filter-trigger">
          <Popover onOpenChange={setExpanded} open={expanded}>
            <PopoverTrigger asChild>
              <Button
                aria-expanded={expanded}
                aria-label={activeCount > 0 ? `${c.filters} · ${activeCount}` : c.filters}
                className={activeCount > 0 ? 'catalog-filter-btn is-filtered' : 'catalog-filter-btn'}
                data-active={activeCount > 0 || undefined}
                size="sm"
                type="button"
                variant="ghost"
              >
                <IconFilter2 />
                <span className="catalog-filter-btn-label" id={`${panelId}-label`}>
                  {c.filters}
                  {activeCount > 0 && ` · ${activeCount}`}
                </span>
              </Button>
            </PopoverTrigger>
            <PopoverContent
              align="end"
              aria-label={c.filters}
              className="w-80 max-w-[calc(100vw-2rem)] p-4"
              side="bottom"
              variant="menu"
            >
              <div
                className="flex max-h-[min(60vh,28rem)] flex-col gap-4 overflow-y-auto"
                data-catalog-expanded-filters
              >
                <div className="flex items-center justify-between gap-3">
                  <span className="text-sm font-medium">{c.filters}</span>
                  <Button onClick={props.onClear} size="inline" variant="text">
                    {c.clearFilters}
                  </Button>
                </div>
                <FilterSortField control={props.sortControl} inline={Boolean(props.sortInline)} label={c.sortBy} />
                <div className="flex items-center justify-between gap-3">
                  <Button
                    aria-pressed={props.facets.installedOnly}
                    onClick={props.onInstalled}
                    size="xs"
                    variant={props.facets.installedOnly ? 'default' : 'outline'}
                  >
                    {c.installed}
                  </Button>
                  <span className="text-xs text-(--ui-text-tertiary)">{c.results(props.resultCount)}</span>
                </div>
                <CatalogCategoryFacet
                  grouping={grouping}
                  onCategory={props.onCategory}
                  rows={categoryRows}
                  selected={props.facets.categories}
                />
                {sourceRows.length > 0 && (
                  <div className="flex flex-col gap-2">
                    <span className="text-xs text-(--ui-text-tertiary)">{tiers ? c.tier : c.source}</span>
                    <div className="flex flex-wrap gap-1.5">
                      {sourceRows.map(row => (
                        <Button
                          aria-pressed={props.facets.sources.includes(row.value)}
                          key={row.value}
                          onClick={() => props.onSource(row.value)}
                          size="xs"
                          variant={props.facets.sources.includes(row.value) ? 'default' : 'outline'}
                        >
                          {row.label}
                        </Button>
                      ))}
                    </div>
                  </div>
                )}
                {props.tags.length > 0 && (
                  <div className="flex flex-col gap-2">
                    <span className="text-xs text-(--ui-text-tertiary)">{c.tags}</span>
                    <div className="flex flex-wrap gap-1.5">
                      {props.tags.map(row => (
                        <Button
                          aria-pressed={props.facets.tags.includes(row.value)}
                          key={row.value}
                          onClick={() => props.onTag(row.value)}
                          size="xs"
                          variant={props.facets.tags.includes(row.value) ? 'default' : 'outline'}
                        >
                          {row.label}
                        </Button>
                      ))}
                    </div>
                  </div>
                )}
                {props.actions && <div className="flex flex-wrap items-center gap-2">{props.actions}</div>}
              </div>
            </PopoverContent>
          </Popover>
        </div>
        <FilterRowSort control={props.sortControl} inline={Boolean(props.sortInline)} />
      </div>
    </div>
  )
}
