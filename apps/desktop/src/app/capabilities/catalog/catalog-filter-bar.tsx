import { type ReactNode, useId, useMemo, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover'
import { SearchField } from '@/components/ui/search-field'
import { SegmentedControl } from '@/components/ui/segmented-control'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import {
  Category as IconCategory,
  Database as IconDatabase,
  Filter2 as IconFilter2,
  RosetteDiscountCheck as IconRosetteDiscountCheck,
  X as IconX
} from '@/lib/icons'
import { usePortalShell } from '@/store/shell-variant'

import { type CatalogKind, catalogLabel } from './catalog-data'
import type { FacetRow } from './catalog-filters'
import type { CatalogFacets } from './catalog-query'
import {
  categoryCheckState,
  type SkillCategoryGrouping,
  skillCategoryGrouping
} from './skills-category-groups'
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
  onLocked: () => void
  onUpdates: () => void
  /** Installed entries with an upstream update; the chip shows only when > 0. */
  updateCount: number
  onClear: () => void
  sortControl: ReactNode
  actions: ReactNode
  resultCount: number
}

/** Chips shown before the rest collapse behind "+N"; a selected chip always shows. */
const VISIBLE_CHIPS = 3

const sourceFacetLabel = (value: string, tierLabel: string | undefined, sourceLabels?: Record<string, string>) =>
  tierLabel ?? sourceLabels?.[value] ?? catalogLabel(value)

/** The popover's "Sort by" field. The redesigned toolbar hides it because Sort owns its own icon
 *  control (HADESK-624). */
function FilterSortField({ control, label }: { control: ReactNode; label: string }) {
  return (
    <div className="flex flex-col gap-2">
      <span className="text-xs text-(--ui-text-tertiary)">{label}</span>
      {control}
    </div>
  )
}

interface CatalogFacetFieldsProps {
  categories: CatalogFilterBarProps['categories']
  facets: CatalogFacets
  grouping: SkillCategoryGrouping | null
  kind: CatalogKind
  onCategory: CatalogFilterBarProps['onCategory']
  onInstalled: () => void
  onLocked: () => void
  onSource: CatalogFilterBarProps['onSource']
  onTag: CatalogFilterBarProps['onTag']
  resultCount: number
  showInstalledToggle?: boolean
  sourceLabels?: Record<string, string>
  sources: string[]
  tags: FacetRow[]
}

/** The facet pickers shared by the classic bar's popover and the redesigned toolbar's: the installed
 *  toggle with the live result count, categories, tiers/registries and tags. */
function CatalogFacetFields({
  categories,
  facets,
  grouping,
  kind,
  onCategory,
  onInstalled,
  onLocked,
  onSource,
  onTag,
  resultCount,
  showInstalledToggle = true,
  sourceLabels,
  sources,
  tags
}: CatalogFacetFieldsProps) {
  const { t } = useI18n()
  const c = t.catalog
  // Plugins file the source facet by trust tier; skills by registry.
  const tiers = kind === 'plugins'
  const tierLabel = (value: string) => (tiers ? c.tierLabels[value as keyof typeof c.tierLabels] : undefined)

  // The grouped skills taxonomy is a redesign surface; classic keeps its chips.
  // Skills folds raw case/slug variants into one chip; Plugins keeps its exact
  // nine-category list and single-value chips untouched.
  const categoryRows = useMemo(() => {
    if (!grouping) {
      return categories.map(([value, meta]) => ({
        value,
        label: catalogLabel(meta.label),
        values: [value] as readonly string[]
      }))
    }

    return grouping.categories
      .map(category => ({ value: category.key, label: category.label, values: category.values }))
      .sort((a, b) => a.label.localeCompare(b.label))
  }, [grouping, categories])
  const sourceRows = sources.map(value => ({
    value,
    label: sourceFacetLabel(value, tierLabel(value), sourceLabels),
    values: [value] as readonly string[]
  }))

  return (
    <>
      <div className="flex items-center justify-between gap-3">
        <div className="flex flex-wrap gap-1.5">
          {showInstalledToggle && (
            <Button
              aria-pressed={facets.installedOnly}
              onClick={onInstalled}
              size="xs"
              variant={facets.installedOnly ? 'default' : 'outline'}
            >
              {c.installed}
            </Button>
          )}
          {kind === 'skills' && (
            <Button
              aria-pressed={facets.lockedOnly}
              onClick={onLocked}
              size="xs"
              variant={facets.lockedOnly ? 'default' : 'outline'}
            >
              {t.skills.locked}
            </Button>
          )}
        </div>
        <span className="text-xs text-(--ui-text-tertiary)">{c.results(resultCount)}</span>
      </div>
      <CatalogCategoryFacet
        grouping={grouping}
        onCategory={onCategory}
        rows={categoryRows}
        selected={facets.categories}
      />
      {sourceRows.length > 0 && (
        <div className="flex flex-col gap-2">
          <span className="text-xs text-(--ui-text-tertiary)">{tiers ? c.tier : c.source}</span>
          <div className="flex flex-wrap gap-1.5">
            {sourceRows.map(row => (
              <Button
                aria-pressed={facets.sources.includes(row.value)}
                key={row.value}
                onClick={() => onSource(row.value)}
                size="xs"
                variant={facets.sources.includes(row.value) ? 'default' : 'outline'}
              >
                {row.label}
              </Button>
            ))}
          </div>
        </div>
      )}
      {tags.length > 0 && (
        <div className="flex flex-col gap-2">
          <span className="text-xs text-(--ui-text-tertiary)">{c.tags}</span>
          <div className="flex flex-wrap gap-1.5">
            {tags.map(row => (
              <Button
                aria-pressed={facets.tags.includes(row.value)}
                key={row.value}
                onClick={() => onTag(row.value)}
                size="xs"
                variant={facets.tags.includes(row.value) ? 'default' : 'outline'}
              >
                {row.label}
              </Button>
            ))}
          </div>
        </div>
      )}
    </>
  )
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
    Number(props.facets.updatesOnly) +
    Number(props.facets.lockedOnly)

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
                <FilterSortField control={props.sortControl} label={c.sortBy} />
                <CatalogFacetFields
                  categories={props.categories}
                  facets={props.facets}
                  grouping={grouping}
                  kind={props.kind}
                  onCategory={props.onCategory}
                  onInstalled={props.onInstalled}
                  onLocked={props.onLocked}
                  onSource={props.onSource}
                  onTag={props.onTag}
                  resultCount={props.resultCount}
                  sourceLabels={props.sourceLabels}
                  sources={props.sources}
                  tags={props.tags}
                />
                {props.actions && <div className="flex flex-wrap items-center gap-2">{props.actions}</div>}
              </div>
            </PopoverContent>
          </Popover>
        </div>
      </div>
    </div>
  )
}

interface CatalogConstraint {
  key: string
  label: string
  remove: () => void
}

/** The active constraints as removable chips: every selected facet (merged skills categories folded
 *  into the one the user picked) plus a non-default sort (HADESK-624). */
function catalogConstraintChips({
  facets,
  facetLabel,
  grouping,
  onCategory,
  onClearSort,
  onSource,
  onTag,
  sortActive,
  sortChip
}: {
  facets: CatalogFacets
  facetLabel: (value: string) => string
  grouping: SkillCategoryGrouping | null
  onCategory: (value: string | readonly string[] | null) => void
  onClearSort: () => void
  onSource: (value: string | null) => void
  onTag: (value: string | null) => void
  sortActive: boolean
  sortChip: string
}): CatalogConstraint[] {
  const categories: CatalogConstraint[] = grouping
    ? grouping.categories
        .filter(category => categoryCheckState(category.values, facets.categories) !== 'unchecked')
        .map(category => ({
          // Drop only the raw keys this chip stands for; a half-selected merged parent keeps the
          // rest (toggling the whole set would add its unselected keys back).
          key: `category:${category.key}`,
          label: category.label,
          remove: () => onCategory(category.values.filter(value => facets.categories.includes(value)))
        }))
    : facets.categories.map(value => ({
        key: `category:${value}`,
        label: catalogLabel(value),
        remove: () => onCategory(value)
      }))
  const sort: CatalogConstraint[] = sortActive ? [{ key: 'sort', label: sortChip, remove: onClearSort }] : []

  return [
    ...facets.sources.map(value => ({ key: `source:${value}`, label: facetLabel(value), remove: () => onSource(value) })),
    ...categories,
    ...facets.tags.map(value => ({ key: `tag:${value}`, label: value, remove: () => onTag(value) })),
    ...sort
  ]
}

type QuickFilter = 'all' | 'installed' | 'updates'

interface CatalogToolbarProps {
  /** The active tab's own nodes (skills' bulk menu); the tab row takes its actions above. */
  actions?: ReactNode
  categories: CatalogFilterBarProps['categories']
  facets: CatalogFacets
  /** The tab's management actions while a category drill-down owns the header (HADESK-624). */
  headerActions?: ReactNode
  installedCount: number
  kind: CatalogKind
  onCategory: CatalogFilterBarProps['onCategory']
  onClear: () => void
  /** Drops an explicit sort back to the kind's browse default (the sort chip's `×`). */
  onClearSort: () => void
  onInstalled: () => void
  onLocked: () => void
  onQueryChange?: (value: string) => void
  onSource: CatalogFilterBarProps['onSource']
  onTag: CatalogFilterBarProps['onTag']
  onUpdateAll?: () => void
  onUpdates: () => void
  query?: string
  resultCount: number
  searchHints?: string[]
  /** True when the user picked a sort of their own (the icon shows an active dot, and the chip
   *  carries the choice). */
  sortActive: boolean
  sortLabel: string
  sortMenu: ReactNode
  sourceLabels?: Record<string, string>
  sources: string[]
  tags: FacetRow[]
  updateAllRunning?: boolean
  updateCount: number
}

/** The redesigned catalog's toolbar (HADESK-624): search and the quick filters on the left, the
 *  Filters/Sort icon controls on the right, the active constraints (and a contextual Updates bar)
 *  on their own line under them. Everything here reads the query and writes facets — never state of
 *  its own. */
export function CatalogToolbar({
  actions,
  categories,
  facets,
  headerActions,
  installedCount,
  kind,
  onCategory,
  onClear,
  onClearSort,
  onInstalled,
  onLocked,
  onQueryChange,
  onSource,
  onTag,
  onUpdateAll,
  onUpdates,
  query,
  resultCount,
  searchHints,
  sortActive,
  sortLabel,
  sortMenu,
  sourceLabels,
  sources,
  tags,
  updateAllRunning,
  updateCount
}: CatalogToolbarProps) {
  const { t } = useI18n()
  const c = t.catalog
  const [filtersOpen, setFiltersOpen] = useState(false)
  const tiers = kind === 'plugins'
  const facetLabel = (value: string) =>
    sourceFacetLabel(value, tiers ? c.tierLabels[value as keyof typeof c.tierLabels] : undefined, sourceLabels)

  // A merged skills category folds several raw keys; the badge counts the points the user picked,
  // not the keys behind them (the same rule as the classic bar's).
  const grouping = useMemo(() => (kind === 'skills' ? skillCategoryGrouping(categories) : null), [kind, categories])
  const categoryCount = grouping
    ? grouping.categories.filter(category => categoryCheckState(category.values, facets.categories) !== 'unchecked')
        .length
    : facets.categories.length
  const activeCount = categoryCount + facets.sources.length + facets.tags.length + Number(facets.lockedOnly)

  const chips = catalogConstraintChips({
    facets,
    facetLabel,
    grouping,
    onCategory,
    onClearSort,
    onSource,
    onTag,
    sortActive,
    sortChip: c.sortedBy(sortLabel)
  })

  if (facets.lockedOnly) {
    chips.push({ key: 'locked', label: t.skills.locked, remove: onLocked })
  }

  const hasQuickFilter = facets.installedOnly || facets.updatesOnly
  const showUpdates = updateCount > 0 || facets.updatesOnly
  const quick: QuickFilter = facets.updatesOnly ? 'updates' : facets.installedOnly ? 'installed' : 'all'
  const setQuick = (next: QuickFilter) => {
    if (facets.installedOnly !== (next === 'installed')) {
      onInstalled()
    }

    if (facets.updatesOnly !== (next === 'updates')) {
      onUpdates()
    }
  }

  return (
    <div className="catalog-toolbar" data-catalog-toolbar>
      <div className="catalog-toolbar-main">
        <SearchField
          aria-label={kind === 'plugins' ? c.searchPlugins : c.searchSkills}
          containerClassName="catalog-toolbar-search"
          escapeClears
          hints={searchHints}
          onChange={value => onQueryChange?.(value)}
          placeholder={kind === 'plugins' ? c.searchPlugins : c.searchSkills}
          value={query ?? ''}
          variant="box"
        />
        <div className="catalog-quick-filters">
          <SegmentedControl
            onChange={setQuick}
            options={[
              { id: 'all', label: t.skills.all },
              {
                id: 'installed',
                label: (
                  <>
                    {c.installed}{' '}
                    <span className="catalog-count">{installedCount}</span>
                  </>
                )
              },
              ...(showUpdates
                ? [
                    {
                      id: 'updates' as const,
                      label: (
                        <>
                          <span aria-hidden className="catalog-dot" />
                          {c.updatesFilter(updateCount)}
                        </>
                      )
                    }
                  ]
                : [])
            ]}
            sizing="content"
            value={quick}
          />
        </div>
        <div className="catalog-toolbar-actions">
          <Popover onOpenChange={setFiltersOpen} open={filtersOpen}>
            <Tip label={c.filters}>
              <PopoverTrigger asChild>
                <Button
                  aria-expanded={filtersOpen}
                  aria-label={activeCount > 0 ? c.filtersActive(activeCount) : c.filters}
                  className="catalog-toolbar-icon"
                  data-active={activeCount > 0 || undefined}
                  size="icon-sm"
                  type="button"
                  variant="ghost"
                >
                  <IconFilter2 />
                  {activeCount > 0 && (
                    <span aria-hidden className="catalog-toolbar-badge">
                      {activeCount}
                    </span>
                  )}
                </Button>
              </PopoverTrigger>
            </Tip>
            <PopoverContent
              align="end"
              aria-label={c.filters}
              className="w-80 max-w-[calc(100vw-2rem)] p-4"
              side="bottom"
              variant="menu"
            >
              <div className="flex max-h-[min(60vh,28rem)] flex-col gap-4 overflow-y-auto" data-catalog-expanded-filters>
                <div className="flex items-center justify-between gap-3">
                  <span className="text-sm font-medium">{c.filters}</span>
                  <Button onClick={onClear} size="inline" variant="text">
                    {c.clearFilters}
                  </Button>
                </div>
                <CatalogFacetFields
                  categories={categories}
                  facets={facets}
                  grouping={grouping}
                  kind={kind}
                  onCategory={onCategory}
                  onInstalled={onInstalled}
                  onLocked={onLocked}
                  onSource={onSource}
                  onTag={onTag}
                  resultCount={resultCount}
                  showInstalledToggle={false}
                  sourceLabels={sourceLabels}
                  sources={sources}
                  tags={tags}
                />
              </div>
            </PopoverContent>
          </Popover>
          {sortMenu}
        </div>
        {headerActions ? <div className="catalog-row-actions">{headerActions}</div> : null}
        {actions ? <div className="catalog-row-actions">{actions}</div> : null}
      </div>
      {(chips.length > 0 || hasQuickFilter) && (
        <div className="catalog-constraints" data-catalog-constraints>
          {chips.map(chip => (
            <span className="catalog-chip" key={chip.key}>
              <span className="catalog-chip-label">{chip.label}</span>
              <button
                aria-label={`${t.common.remove}: ${chip.label}`}
                className="catalog-chip-remove"
                onClick={chip.remove}
                type="button"
              >
                <IconX className="size-3" />
              </button>
            </span>
          ))}
          <Button onClick={onClear} size="inline" variant="text">
            {c.clearFilters}
          </Button>
        </div>
      )}
      {/* The one live region for the filtered count: it announces on a query change whether or not
          the constraints row is showing. */}
      <span aria-live="polite" className="sr-only">
        {c.results(resultCount)}
      </span>
      {facets.updatesOnly && updateCount > 0 && (
        <div className="catalog-updates-bar" data-catalog-updates-bar>
          <span aria-hidden className="catalog-dot" />
          <span className="catalog-updates-bar-label">{c.updatesFilter(updateCount)}</span>
          {onUpdateAll && (
            <Button disabled={Boolean(updateAllRunning)} onClick={onUpdateAll} size="sm" variant="secondary">
              {c.updateAllCount(updateCount)}
            </Button>
          )}
        </div>
      )}
    </div>
  )
}
