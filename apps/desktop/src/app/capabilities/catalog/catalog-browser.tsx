import { useStore } from '@nanostores/react'
import {
  type Dispatch,
  memo,
  type ReactNode,
  type SetStateAction,
  useCallback,
  useDeferredValue,
  useEffect,
  useMemo,
  useRef,
  useState
} from 'react'
import { Link } from 'react-router'

import { agentCapabilityHref } from '@/app/agent-settings/settings-routes'
import { settingsOwnerElsewhere, useSettingsOwner } from '@/app/settings/profile-scope'
import { PageLoader } from '@/components/page-loader'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuTrigger
} from '@/components/ui/dropdown-menu'
import { ErrorState } from '@/components/ui/error-state'
import { Masonry } from '@/components/ui/masonry'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Skeleton } from '@/components/ui/skeleton'
import { Tip } from '@/components/ui/tooltip'
import { type Translations, useI18n } from '@/i18n'
import { memoArgs } from '@/lib/memo-args'
import { cn } from '@/lib/utils'
import { usePortalShell } from '@/store/shell-variant'

import { DetailColumn, ListColumn, MasterDetail } from '../../master-detail'
import { PanelEmpty } from '../../overlays/panel'
import {
  PageStickyControls,
  PageStickySecondaryControls,
  PageStickyTabTrailing,
  usePageStickySecondary
} from '../../page-search-shell'
import {
  AgentCapabilityBanner,
  AgentCapabilityMore,
  AgentCapabilityRow,
  AgentCapabilitySection,
  AgentCapabilitySkeleton
} from '../ui/agent-capability'
import { useAgentCapabilityCopy } from '../ui/agent-capability-copy'
import { CapabilitySearch } from '../ui/capability-search'

import { agentCatalogSections, agentCatalogTags, AVAILABLE_PREVIEW } from './agent-catalog-sections'
import { CatalogAddButton } from './catalog-add-button'
import { CatalogAlert } from './catalog-alert'
import { CatalogCard, type CatalogCardVariant } from './catalog-card'
import { type CatalogEntry, type CatalogKind, useCatalog } from './catalog-data'
import { CatalogDetail } from './catalog-detail'
import { CatalogDetailDialog } from './catalog-detail-dialog'
import { CatalogDiscovery, ProviderMoreButton, type SourceMore } from './catalog-discovery'
import { type CatalogDrilldown, CatalogDrilldownHead, useCatalogDrilldown } from './catalog-drilldown'
import { CatalogFilterBar, CatalogToolbar } from './catalog-filter-bar'
import { CatalogListRow } from './catalog-list-row'
import { CatalogMoreButton } from './catalog-more-button'
import { CATALOG_POINTER_ENABLED, trackCatalogPointer } from './catalog-pointer'
import {
  catalogCategories,
  catalogDefaultSort,
  type CatalogFacets,
  type CatalogSort,
  type CatalogSortChoice,
  catalogSortOptions,
  catalogSortValues,
  catalogTags,
  checkedCatalogSort,
  filterCatalog,
  rankCatalogMatches,
  relatedEntries,
  resolveCatalogSort,
  sortCatalog,
  sourceFacetValues
} from './catalog-query'
import { CatalogSkeleton } from './catalog-skeleton'
import {
  categoryValues,
  distinctCategoryCount,
  type SkillCategoryGrouping,
  skillCategoryGrouping
} from './skills-category-groups'
import { $catalogCardView } from './store'
import { useCatalogFilters, useSourceRetirement } from './use-catalog-filters'

interface CatalogBrowserProps {
  kind: CatalogKind
  agentLayout?: boolean
  query?: string
  onQueryChange?: (value: string) => void
  /** Data-derived "Try …" placeholder nudges for the search field. */
  searchHints?: string[]
  isInstalled: (entry: CatalogEntry) => boolean
  onInstall: (entry: CatalogEntry) => void
  isInstalling?: (entry: CatalogEntry) => boolean
  /** Feed rows the caller drops from the list entirely (e.g. a community
   *  lookalike whose name is taken by an installed skill). */
  isSuperseded?: (entry: CatalogEntry) => boolean
  installedEntries?: CatalogEntry[]
  matchInstalled?: (entry: CatalogEntry) => CatalogEntry | undefined
  actions?: ReactNode
  headerActions?: ReactNode
  /** The plugins tab's Update all, surfaced in the toolbar's contextual Updates bar (HADESK-624);
   *  the menu owns its own copy. */
  onUpdateAll?: () => void
  updateAllRunning?: boolean
  installedPending?: boolean
  /** True when the installed list itself failed to load (distinct from an informational `notice`). */
  installedFailed?: boolean
  notice?: ReactNode
  /** Classic two-pane list layout bottom pane for the currently selected entry (docked outside DetailColumn scroll). */
  renderDetailPane?: (entry: CatalogEntry) => ReactNode
  /** Return true when an inline detail sub-mode (e.g. SKILL.md editor) consumes Escape so the dialog stays open. */
  onDetailEscape?: () => boolean
  /** Called when the detail dialog closes or the selected catalog entry changes. */
  onDetailExit?: () => void
  renderInstalledDetail?: (entry: CatalogEntry, inDialog?: boolean) => ReactNode
  /** Returning `false` suppresses both the action slot and the uninstalled Install fallback. */
  renderInstalledAction?: (entry: CatalogEntry, surface?: 'detail' | 'item') => ReactNode | false
  /** List and card views: entries with a non-null key render as a section
   *  under its renderGroupHeader header; null-key rows (e.g. the public feed)
   *  stay flat, after the sections. Absent → the flat layout, unchanged. */
  groupInstalledBy?: (entry: CatalogEntry) => string | null
  renderGroupHeader?: (group: string) => ReactNode
  selectedEntryId?: string | null
  detailSuppressed?: boolean
  sources?: Record<string, string>
  /** Provider sources with a further page and the fetch that loads it; rendered under their rows. */
  sourceMore?: SourceMore
  /** List what is installed and nothing else: no library section, and no library fetch. Installing
   *  happens on the page the banner links to. */
  installedOnly?: boolean
  /** The page shell's frame for this browser: true while a category drill-down owns the header. */
  drilldownActive?: boolean
  /** Tells the page shell to hide its own header while the category page is open. */
  onDrilldownChange?: (active: boolean) => void
}

const showCatalogDetail = (open: boolean, suppressed?: boolean) => open && !suppressed

const PAGE_SIZE = 24

/** The deferred feed's first value: a distinct empty list, so the frame renders as loading. */
const NO_ROWS: CatalogEntry[] = []

/** Deriving the page from the ~100k-row feed is the costly render. Deferred, the page frame
 *  commits in the click's own frame and the shelves follow in an interruptible render; until
 *  then the page reads as loading (or keeps its previous rows on a refetch). */
function useDeferredCatalog(kind: CatalogKind, installedEntries: CatalogEntry[] | undefined, installedOnly: boolean) {
  const feed = useCatalog(kind, !installedOnly)
  // Installed only: the library is neither fetched nor read, even where another page has cached it.
  const fetched = installedOnly ? undefined : feed.data
  const isPending = !installedOnly && feed.isPending
  // Nor is its failure this page's: a library that failed to load elsewhere is not an error here.
  const error = installedOnly ? null : feed.error
  const { refetch } = feed
  const data = useDeferredValue(fetched, NO_ROWS)
  // Until the deferred feed lands, the installed rows alone would render a throwaway page of cards
  // (about a thousand nodes in the click's frame) that the feed replaces a moment later: the page
  // holds its skeleton instead.
  const feedPending = data === NO_ROWS && fetched !== undefined

  return {
    data,
    fetched,
    installed: feedPending ? NO_ROWS : (installedEntries ?? NO_ROWS),
    isPending: isPending || data !== fetched,
    error,
    refetch
  }
}

/** Related entries listed under a detail. */
const RELATED_COUNT = 3
// The skills hub carries ~10k distinct tags; the rail is for browsing, search covers the tail.
const TAG_LIMIT = 16
/** On: masonry lanes. Off: fallback grid whose rows share one height (`.catalog-grid`). */
const CATALOG_MASONRY = true

/** Merge the public feed with installed rows: a catalog entry that matches an
 *  installed one takes the installed id (so selection and install state line
 *  up); installed rows with no catalog match are appended. */
function mergeInstalled(
  data: CatalogEntry[],
  installedEntries: CatalogEntry[],
  matchInstalled?: (entry: CatalogEntry) => CatalogEntry | undefined
) {
  const remaining = new Map(installedEntries.map(entry => [entry.id, entry]))
  const seen = new Set<string>()

  const catalog = data.flatMap(entry => {
    const installed = matchInstalled?.(entry)

    if (!installed) {
      return [entry]
    }

    remaining.delete(installed.id)

    if (seen.has(installed.id)) {
      return []
    }

    seen.add(installed.id)

    return [
      {
        ...entry,
        ...(installed.provider ? { provider: installed.provider, management: installed.management } : {}),
        id: installed.id,
        version: installed.version || entry.version,
        locked: installed.locked,
        usage: installed.usage,
        updateAvailable: installed.updateAvailable,
        search: `${entry.search} ${installed.search}`
      }
    ]
  })

  return [...catalog, ...remaining.values()]
}

/** The feed as the browser lists it. Every visit used to redo this over ~100k rows (the merge alone
 *  ran `matchInstalled` per row): memoized on the inputs' identities, a revisit with the same cached
 *  feed and installed set is free. */
const catalogRows = memoArgs(
  (
    data: CatalogEntry[],
    installedEntries: CatalogEntry[],
    matchInstalled: ((entry: CatalogEntry) => CatalogEntry | undefined) | undefined,
    isSuperseded: ((entry: CatalogEntry) => boolean) | undefined,
    sources: Record<string, string> | undefined
  ) => {
    const entries = leadWithProviders(mergeInstalled(data, installedEntries, matchInstalled), sources)
    const visible = isSuperseded ? entries.filter(entry => !isSuperseded(entry)) : entries

    return { entries, visible, updateCount: visible.filter(entry => entry.updateAvailable).length }
  }
)

const catalogResults = memoArgs(
  (
    visible: CatalogEntry[],
    facets: CatalogFacets,
    query: string,
    isInstalled: (entry: CatalogEntry) => boolean,
    kind: CatalogKind,
    sort: CatalogSort,
    sources: Record<string, string> | undefined
  ) => {
    // Searching always ranks by name first (exact, prefix, contains, then metadata and prose); the
    // chosen order (Relevance = most starred) only orders rows inside each tier. A registered
    // source's rows still lead a Relevance search, as they lead the unsearched feed, so a team skill
    // is never paged behind the public feed. An explicit sort keeps its own order.
    const ordered = sortCatalog(filterCatalog(visible, facets, query, isInstalled, kind), sort, kind)

    if (!query) { return ordered }

    const ranked = rankCatalogMatches(ordered, query, isInstalled)

    return sort === 'relevance' ? leadWithProviders(ranked, sources) : ranked
  }
)

const memoCatalogById = memoArgs((visible: CatalogEntry[]) => new Map(visible.map(entry => [entry.id, entry])))
const memoCatalogCategories = memoArgs((visible: CatalogEntry[]) => catalogCategories(visible))
const memoCatalogSources = memoArgs(
  (visible: CatalogEntry[], kind: CatalogKind, sources: Record<string, string> | undefined) =>
    sourceFacetValues(visible, kind, sources)
)
const memoCatalogTags = memoArgs((visible: CatalogEntry[], selected: string[], limit: number) =>
  catalogTags(visible, selected, limit)
)
function CatalogEntryInstall({
  entry,
  installed,
  installedPending,
  installing,
  kind,
  labeled,
  onInstall
}: {
  entry: CatalogEntry
  installed: boolean
  installedPending: boolean
  installing: boolean
  kind: CatalogKind
  labeled?: boolean
  onInstall: () => void
}) {
  return (
    <CatalogAddButton
      disabled={installedPending || installed || (kind === 'skills' && !entry.installIdentifier)}
      installed={installed}
      installing={installing}
      labeled={labeled}
      name={entry.name}
      onInstall={onInstall}
    />
  )
}

/** The one sort vocabulary, shared by the Filters-popover select and row 2's standalone menu. */
function catalogSortLabels(c: Translations['catalog']): Record<CatalogSort, string> {
  return {
    relevance: c.relevance,
    discover: c.featured,
    usage: c.mostUsed,
    stars: c.mostStarred,
    newest: c.newest,
    updated: c.recentlyUpdated,
    name: c.alphabetical
  }
}

function CatalogSortSelect({
  entries,
  kind,
  value,
  onChange,
  query
}: {
  entries: CatalogEntry[]
  kind: CatalogKind
  value: CatalogSort
  onChange: (value: CatalogSort) => void
  query: string
}) {
  const { t } = useI18n()
  const c = t.catalog

  return (
    <Select onValueChange={next => onChange(next as CatalogSort)} value={value}>
      <SelectTrigger aria-label={c.sortBy} className="w-full" size="sm">
        <SelectValue placeholder={c.sortBy} />
      </SelectTrigger>
      <SelectContent>
        {catalogSortOptions(entries, kind, catalogSortLabels(c), query).map(({ value: option, label }) => (
          <SelectItem key={option} value={option}>
            {label}
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  )
}

/** The toolbar's Sort (HADESK-624): a 32px icon button whose menu lists the orders this feed can
 *  offer, with a dot marking a sort the user picked over the kind's default. */
function CatalogSortMenu({
  active,
  checked,
  entries,
  kind,
  onChange,
  query
}: {
  /** The user picked this sort (the control's non-colour cue is the dot). */
  active: boolean
  checked: CatalogSort
  entries: CatalogEntry[]
  kind: CatalogKind
  onChange: (value: CatalogSortChoice) => void
  query: string
}) {
  const { t } = useI18n()
  const c = t.catalog
  const options = catalogSortOptions(entries, kind, catalogSortLabels(c), query)

  if (options.length === 0) {
    return null
  }

  return (
    <DropdownMenu>
      <Tip label={c.sortBy}>
        <DropdownMenuTrigger asChild>
          <Button
            aria-label={active ? c.sortedBy(catalogSortLabels(c)[checked]) : c.sortBy}
            className="catalog-toolbar-icon"
            data-active={active || undefined}
            size="icon-sm"
            type="button"
            variant="ghost"
          >
            <Codicon name="sort-precedence" />
            {active && <span aria-hidden className="catalog-dot" />}
          </Button>
        </DropdownMenuTrigger>
      </Tip>
      <DropdownMenuContent align="end">
        <DropdownMenuRadioGroup onValueChange={next => onChange(next as CatalogSortChoice)} value={checked}>
          {options.map(({ value: option, label }) => (
            <DropdownMenuRadioItem key={option} value={option}>
              {label}
            </DropdownMenuRadioItem>
          ))}
        </DropdownMenuRadioGroup>
      </DropdownMenuContent>
    </DropdownMenu>
  )
}

/** Classic's card/list switch. The redesigned catalog is cards-only, so it never renders there. */
function CatalogViewToggle({ cardView, onToggleView }: { cardView: boolean; onToggleView: () => void }) {
  const { t } = useI18n()
  const label = cardView ? t.catalog.listView : t.catalog.cardView

  return (
    <Tip label={label}>
      <Button aria-label={label} onClick={onToggleView} size="icon-xs" variant="ghost">
        <Codicon name={cardView ? 'list-unordered' : 'extensions'} />
      </Button>
    </Tip>
  )
}

/** Search owns the tab's tools row; the caller supplies the actions and view toggle it carries. */
function CatalogSearchHeader({
  actions,
  hints,
  kind,
  query,
  onQueryChange,
  viewToggle
}: {
  actions?: ReactNode
  hints: CatalogBrowserProps['searchHints']
  kind: CatalogKind
  query: CatalogBrowserProps['query']
  onQueryChange: CatalogBrowserProps['onQueryChange']
  viewToggle?: ReactNode
}) {
  const { t } = useI18n()
  const c = t.catalog
  const trailing = actions || viewToggle ? (
    <>
      {actions}
      {viewToggle}
    </>
  ) : undefined

  return (
    <header className="catalog-search-header shrink-0" data-catalog-header>
      <CapabilitySearch
        actions={trailing}
        hints={hints}
        onChange={value => onQueryChange?.(value)}
        placeholder={kind === 'plugins' ? c.searchPlugins : c.searchSkills}
        scope={kind === 'plugins' ? t.skills.tabPlugins : t.skills.tabSkills}
        value={query ?? ''}
      />
    </header>
  )
}

/** Classic's Sort control, inside the Filters popover: a sparse local feed can lack `stars`, so the
 *  checked value falls back to the first order the control can actually offer. */
function catalogSortControlFor(
  kind: CatalogKind,
  entries: CatalogEntry[],
  sort: CatalogSort,
  onChange: (value: CatalogSortChoice) => void,
  query: string
) {
  const checked = checkedCatalogSort(catalogSortValues(entries, kind, query), sort)

  return <CatalogSortSelect entries={entries} kind={kind} onChange={onChange} query={query} value={checked} />
}

/** True when typing `next` clears a non-empty search that carried an explicit sort choice. */
const clearsSortOnQuery = (next: string, previous: string, choice: CatalogSortChoice) =>
  !next.trim() && previous.trim() !== '' && choice !== 'auto'

/** Search-box changes: clearing a search drops an explicit sort picked under it, quietly (no
 *  paging/selection reset). Whitespace typed into an empty box is not a clear. */
function useCatalogQueryHandler(
  onQueryChange: ((value: string) => void) | undefined,
  query: string | undefined,
  sortChoice: CatalogSortChoice,
  setSortQuiet: (value: CatalogSortChoice) => void
) {
  return useCallback(
    (value: string) => {
      if (clearsSortOnQuery(value, query ?? '', sortChoice)) {
        setSortQuiet('auto')
      }

      onQueryChange?.(value)
    },
    [onQueryChange, query, setSortQuiet, sortChoice]
  )
}

/** The catalog's controls in the page header: one inline row in classic, and on the redesigned page
 *  the view/filter toolbar under the tab row (HADESK-336/624). */
interface CatalogControlRowsProps {
  actions: ReactNode
  categories: React.ComponentProps<typeof CatalogFilterBar>['categories']
  facets: CatalogFacets
  filters: ReturnType<typeof useCatalogFilters>
  headerActions?: ReactNode
  installedCount: number
  kind: CatalogKind
  onCategory: (value: string | readonly string[] | null) => void
  onClear: () => void
  onQueryChange?: (value: string) => void
  onUpdateAll?: () => void
  query?: string
  resultCount: number
  searchHints?: string[]
  sourceLabels?: Record<string, string>
  sortState: {
    choice: CatalogSortChoice
    entries: CatalogEntry[]
    onChange: (value: CatalogSortChoice) => void
    query: string
    value: CatalogSort
  }
  sources: string[]
  tags: React.ComponentProps<typeof CatalogFilterBar>['tags']
  twoRow: boolean
  updateAllRunning: boolean
  updateCount: number
  cardView: boolean
  drilldownActive: boolean
  onToggleView: () => void
}

/** The catalog's controls in the page header: one inline row in classic, and on the redesigned page
 *  this tab's view/filter toolbar under the tab row (HADESK-336/624). */
function CatalogControlRows({
  actions,
  categories,
  facets,
  filters,
  headerActions,
  installedCount,
  kind,
  onCategory,
  onClear,
  onQueryChange,
  onUpdateAll,
  query,
  resultCount,
  searchHints,
  sortState,
  sourceLabels,
  sources,
  tags,
  twoRow,
  updateAllRunning,
  updateCount,
  cardView,
  drilldownActive,
  onToggleView
}: CatalogControlRowsProps) {
  const { t } = useI18n()
  const { choice, entries: sortEntries, onChange: onSortChange, query: sortQuery, value: sort } = sortState
  const sortControl = catalogSortControlFor(kind, sortEntries, sort, onSortChange, sortQuery)
  const sortActive = choice !== 'auto'
  const sortLabel = catalogSortLabels(t.catalog)[sortActive ? choice : sort]
  const sortMenu = (
    <CatalogSortMenu
      active={sortActive}
      checked={checkedCatalogSort(catalogSortValues(sortEntries, kind, sortQuery), sort)}
      entries={sortEntries}
      kind={kind}
      onChange={onSortChange}
      query={sortQuery}
    />
  )

  if (!twoRow) {
    return (
      <PageStickyControls>
        <CatalogSearchHeader
          actions={headerActions}
          hints={searchHints}
          kind={kind}
          onQueryChange={onQueryChange}
          query={query}
          viewToggle={<CatalogViewToggle cardView={cardView} onToggleView={onToggleView} />}
        />
        <CatalogFilterBar
          actions={actions}
          categories={categories}
          facets={facets}
          kind={kind}
          onCategory={onCategory}
          onClear={onClear}
          onInstalled={filters.toggleInstalled}
          onSource={filters.toggleSource}
          onTag={filters.toggleTag}
          onUpdates={filters.toggleUpdates}
          resultCount={resultCount}
          sortControl={sortControl}
          sourceLabels={sourceLabels}
          sources={sources}
          tags={tags}
          updateCount={updateCount}
        />
      </PageStickyControls>
    )
  }

  return (
    <>
      {/* HADESK-624: the active tab's management actions (`+`, `···`) end the tab row, above the
          toolbar they act on. A drill-down keeps them in the toolbar's own row instead. */}
      {!drilldownActive && headerActions ? <PageStickyTabTrailing>{headerActions}</PageStickyTabTrailing> : null}
      <PageStickySecondaryControls>
        <CatalogToolbar
          actions={actions}
          categories={categories}
          facets={facets}
          headerActions={drilldownActive ? headerActions : undefined}
          installedCount={installedCount}
          kind={kind}
          onCategory={onCategory}
          onClear={onClear}
          onClearSort={() => onSortChange('auto')}
          onInstalled={filters.toggleInstalled}
          onQueryChange={onQueryChange}
          onSource={filters.toggleSource}
          onTag={filters.toggleTag}
          onUpdateAll={onUpdateAll}
          onUpdates={filters.toggleUpdates}
          query={query}
          resultCount={resultCount}
          searchHints={searchHints}
          sortActive={sortActive}
          sortLabel={sortLabel}
          sortMenu={sortMenu}
          sourceLabels={sourceLabels}
          sources={sources}
          tags={tags}
          updateAllRunning={updateAllRunning}
          updateCount={updateCount}
        />
      </PageStickySecondaryControls>
    </>
  )
}

function CatalogFilteredCards({
  entries,
  card,
  grid,
  groupInstalledBy,
  more,
  onClear,
  onMore,
  sourceMore,
  sources,
  renderGroupHeader
}: {
  entries: CatalogEntry[]
  card: React.ComponentProps<typeof CatalogDiscovery>['card']
  /** Portal rows share one height (`.catalog-grid`); Classic keeps its masonry lanes. */
  grid: boolean
  groupInstalledBy?: (entry: CatalogEntry) => string | null
  more: boolean
  onClear: () => void
  onMore: () => void
  sourceMore?: SourceMore
  sources?: Record<string, string>
  renderGroupHeader?: (group: string) => ReactNode
}) {
  if (!entries.length) {
    return (
      <div className="catalog-filtered-results pt-(--capabilities-gap-lead) pb-2">
        <CatalogNoResults onClear={onClear} />
      </div>
    )
  }

  const cardGrid = (items: CatalogEntry[], firstAccent: number) => {
    let accent = firstAccent
    const cards = items.map(entry => card(entry, accent++, 'default'))

    return CATALOG_MASONRY && !grid ? (
      <Masonry data-catalog-hover-group>{cards}</Masonry>
    ) : (
      <div className="catalog-grid" data-catalog-hover-group>
        {cards}
      </div>
    )
  }

  // Opt-in sections (skills): entries with a non-null key group under a header;
  // null-key rows (the public feed) stay flat, after the sections. Accents keep
  // running across shelves in page order.
  let body: React.ReactNode

  if (!groupInstalledBy) {
    body = cardGrid(entries, 0)
  } else {
    const byGroup = new Map<string, CatalogEntry[]>()
    const flatRows: CatalogEntry[] = []

    for (const entry of entries) {
      const group = groupInstalledBy(entry)

      if (group === null) {
        flatRows.push(entry)
      } else {
        byGroup.set(group, [...(byGroup.get(group) ?? []), entry])
      }
    }

    const sections = Array.from(byGroup.entries()).sort((a, b) => a[0].localeCompare(b[0]))
    let accent = 0

    body = (
      <div className="space-y-5">
        {sections.map(([group, rows]) => {
          const gridNode = cardGrid(rows, accent)

          accent += rows.length

          return (
            <section className="space-y-2" data-catalog-section={group} key={group}>
              {renderGroupHeader?.(group)}
              {gridNode}
            </section>
          )
        })}
        {flatRows.length > 0 && cardGrid(flatRows, accent)}
      </div>
    )
  }

  return (
    <div className="catalog-filtered-results pt-(--capabilities-gap-lead) pb-2">
      {body}
      {more && <CatalogMoreButton onMore={onMore} />}
      <ProviderMoreButton labels={sources} more={sourceMore} />
    </div>
  )
}

const CatalogCards = memo(function CatalogCards({
  actions,
  card,
  discover,
  discoveryEntries,
  discoveryFacets,
  drilled,
  entries,
  grid,
  groupInstalledBy,
  grouping,
  kind,
  limit,
  onCategory,
  onClear,
  onMore,
  onSource,
  renderGroupHeader,
  scrollKey,
  sourceMore,
  sources
}: {
  actions?: ReactNode
  card: React.ComponentProps<typeof CatalogDiscovery>['card']
  discover: boolean
  /** The shelves' own feed/facets, frozen while a drill-down is open (see useCatalogDrilldown). */
  discoveryEntries: CatalogEntry[]
  discoveryFacets: CatalogFacets
  /** A category drill-down is open or settling: shelves stay mounted (hidden) so Back restores
   *  their state without re-deriving the feed. */
  drilled: boolean
  entries: CatalogEntry[]
  grid: boolean
  groupInstalledBy?: (entry: CatalogEntry) => string | null
  grouping: SkillCategoryGrouping | null
  kind: CatalogKind
  limit: number
  onCategory: (category: string) => void
  onClear: () => void
  onMore: () => void
  onSource: (source: string) => void
  renderGroupHeader?: (group: string) => ReactNode
  scrollKey: string
  sourceMore?: SourceMore
  sources?: Record<string, string>
}) {
  const selectedCategories =
    kind === 'skills'
      ? distinctCategoryCount(discoveryFacets.categories, grouping)
      : discoveryFacets.categories.length

  return (
    <div className="flex h-full min-h-0 flex-col" data-catalog-cards={kind}>
      <div className="capabilities-scroll" data-catalog-scroll key={scrollKey}>
        {(discover || drilled) && (
          <div hidden={!discover}>
            <CatalogDiscovery
              actions={actions}
              byCategory={selectedCategories > 1}
              card={card}
              entries={discoveryEntries}
              kind={kind}
              narrowed={discoveryFacets.sources.length > 0 || selectedCategories > 1}
              onCategory={onCategory}
              onSource={onSource}
              sourceMore={sourceMore}
              sources={sources}
            />
          </div>
        )}
        {!discover && (
          <CatalogFilteredCards
            card={card}
            entries={entries.slice(0, limit)}
            grid={grid}
            groupInstalledBy={groupInstalledBy}
            more={entries.length > limit}
            onClear={onClear}
            onMore={onMore}
            renderGroupHeader={renderGroupHeader}
            sourceMore={sourceMore}
            sources={sources}
          />
        )}
      </div>
    </div>
  )
})

/** Related picks are only worth computing while a detail is on screen. */
const detailRelated = (entries: CatalogEntry[], selected: CatalogEntry | undefined, shown: boolean) =>
  selected && shown ? relatedEntries(entries, selected, RELATED_COUNT) : []

/** A filtered view extends only the provider sources its source facet keeps. */
const visibleSourceMore = (facets: CatalogFacets, sourceMore?: SourceMore) =>
  sourceMore && facets.sources.length
    ? { ...sourceMore, sources: sourceMore.sources.filter(source => facets.sources.includes(source)) }
    : sourceMore

/** Provider rows lead the feed order; appended, they sit behind every page of the public feed. */
const leadWithProviders = (entries: CatalogEntry[], sources?: Record<string, string>) =>
  sources ? [...entries.filter(entry => entry.provider), ...entries.filter(entry => !entry.provider)] : entries

/** A provider preview is fetched from the provider, so the public snapshot hint does not apply. */
const detailFooter = (selected: CatalogEntry, snapshotHint: string) => (selected.provider ? undefined : snapshotHint)

/** Shelves (not a flat grid) while nothing narrows or ranks by use the catalog, and also
 *  while only tiers (plugins) or several categories do: Official / Verified
 *  stay their own shelves, Community and multi-category picks keep their
 *  category shelves. One category is a drill-in, so it stays a flat grid. An explicit sort
 *  (Name, Newest, Recently updated, Most starred…) is a flat sorted grid instead, so the shelves
 *  never re-pack the rows by their own star order. */
const isDiscoverView = (
  facets: CatalogFacets,
  query: string,
  kind: CatalogKind,
  sort: CatalogSort,
  grouping: SkillCategoryGrouping | null
) => {
  const categories =
    kind === 'skills' ? distinctCategoryCount(facets.categories, grouping) : facets.categories.length

  return (
    sort === catalogDefaultSort(kind) &&
    (kind === 'plugins' || !facets.sources.length) &&
    categories !== 1 &&
    !facets.tags.length &&
    !query &&
    !facets.installedOnly &&
    !facets.updatesOnly
  )
}

function CatalogLoadState({ error, kind, onRetry }: { error: Error | null; kind: CatalogKind; onRetry: () => void }) {
  const { t } = useI18n()
  const c = t.catalog
  const redesign = usePortalShell()

  if (!error) {
    return redesign ? <CatalogSkeleton kind={kind} /> : <PageLoader label={t.skills.loading} />
  }

  return (
    <div className="grid h-full place-items-center p-5">
      <ErrorState description={error.message} title={c.loadFailed}>
        <Button onClick={onRetry} size="sm" variant="secondary">
          {c.retry}
        </Button>
      </ErrorState>
    </div>
  )
}

function CatalogNoResults({ onClear }: { onClear: () => void }) {
  const { t } = useI18n()
  const c = t.catalog

  return (
    <PanelEmpty
      action={
        <Button onClick={onClear} size="sm" variant="secondary">
          {c.clearFilters}
        </Button>
      }
      description={c.tryAnother}
      icon="search"
      title={c.noResults}
    />
  )
}

interface AgentCatalogProps extends Pick<
  CatalogBrowserProps,
  | 'kind'
  | 'query'
  | 'onQueryChange'
  | 'searchHints'
  | 'isInstalled'
  | 'actions'
  | 'headerActions'
  | 'installedFailed'
  | 'notice'
  | 'installedOnly'
> {
  entries: CatalogEntry[]
  /** Every entry the library offers, for the banner's count; undefined while it loads. */
  libraryCount?: number
  facets: CatalogFacets
  onClear: () => void
  limit: number
  onMore: () => void
  pending: boolean
  error: Error | null
  onRetry: () => void
  renderAction: (entry: CatalogEntry) => ReactNode
  selected: CatalogEntry | undefined
  detailOpen: boolean
  onDetailEscape?: () => boolean
  onDetailOpenChange: (open: boolean) => void
  onSelect: (id: string) => void
  details: ReactNode
  installedPending: boolean
}

/** The library for a kind, opened on the agent whose page this is: the Capabilities page reads the
 *  agent a link names. */
function useLibraryHref(kind: CatalogKind): string {
  const owner = useSettingsOwner()

  return owner ? agentCapabilityHref(kind, owner) : `/capabilities?tab=${kind}`
}

/** An installed list ends with the one way to more; it has no library to advertise above it. */
function InstalledListLibraryLink({ shown, to, label }: { shown: boolean; to: string; label: string }) {
  // The library page reaches only the open machine's agents: for an agent elsewhere it is no way out.
  const elsewhere = settingsOwnerElsewhere(useSettingsOwner())

  return shown && !elsewhere ? (
    <Button asChild className="justify-self-start" size="inline" variant="text">
      <Link to={to}>{label}</Link>
    </Button>
  ) : null
}

/** Nothing to list: an installed-only page with nothing installed says so under its section's head
 *  (the link out follows the list); anything else is a search or filter that matched nothing. */
function AgentCatalogEmpty({
  installedOnly,
  pending,
  failed,
  searching,
  onClear
}: {
  installedOnly: boolean
  pending: boolean
  /** The installed list failed and says so in its notice: that is not loading. */
  failed: boolean
  searching: boolean
  onClear: () => void
}) {
  const { t } = useI18n()
  const copy = useAgentCapabilityCopy()
  const installed = installedOnly && !searching

  // The installed list failed: its notice above already says so, and an empty-state line (or a
  // skeleton) underneath an error contradicts it.
  if (installedOnly && failed) {
    return null
  }

  // The installed list has not answered yet: its place, not "no results".
  if (installedOnly && pending) {
    return <AgentCapabilitySkeleton />
  }

  return installed ? (
    <section className="agent-capability-section">
      <header>
        <h3>{copy.plugins.onAgent}</h3>
        <p>{t.skills.plugins.emptyAll}</p>
      </header>
    </section>
  ) : (
    <CatalogNoResults onClear={onClear} />
  )
}

/** One agent's Skills or Plugins (Figma 895:14967, 895:16810): the library banner, then the
 *  agent's own sections, each row with its switch and ⋯ (or + Add for what it has not got). */
function AgentCatalog({
  kind,
  query,
  onQueryChange,
  searchHints,
  isInstalled,
  actions,
  headerActions,
  installedFailed,
  notice,
  installedOnly,
  entries,
  libraryCount,
  facets,
  onClear,
  limit,
  onMore,
  pending,
  error,
  onRetry,
  renderAction,
  selected,
  detailOpen,
  onDetailEscape,
  onDetailOpenChange,
  onSelect,
  details,
  installedPending
}: AgentCatalogProps) {
  const { t, locale } = useI18n()
  const c = t.catalog
  const copy = useAgentCapabilityCopy()
  const [expanded, setExpanded] = useState<ReadonlySet<string>>(() => new Set())
  const banner = kind === 'skills' ? copy.skills : copy.plugins

  const activeFacetCount =
    facets.sources.length +
    facets.categories.length +
    facets.tags.length +
    Number(facets.installedOnly) +
    Number(facets.updatesOnly)

  const sections = agentCatalogSections({ kind, entries, isInstalled, copy })
  const browse = useLibraryHref(kind)

  const open = (entry: CatalogEntry) => {
    onSelect(entry.id)
    onDetailOpenChange(true)
  }

  return (
    <div className="agent-capability-list">
      {installedOnly ? null : (
      <AgentCapabilityBanner
        action={
          <Button asChild variant="outline">
            <Link to={browse}>{banner.browse}</Link>
          </Button>
        }
        // The count line is held while the feed loads, so the sections below never move down.
        description={
          libraryCount ? (
            banner.bannerBody(libraryCount.toLocaleString(locale))
          ) : pending ? (
            <Skeleton className="agent-capability-skeleton-line" />
          ) : undefined
        }
        title={banner.bannerTitle}
      />
      )}
      <CapabilitySearch
        actions={
          <>
            {headerActions}
            {actions}
          </>
        }
        hints={searchHints}
        onChange={value => onQueryChange?.(value)}
        placeholder={kind === 'skills' ? c.searchSkills : c.searchPlugins}
        scope={kind === 'skills' ? t.skills.tabSkills : t.skills.tabPlugins}
        value={query ?? ''}
      />
      {activeFacetCount > 0 && (
        <Button className="justify-self-start" onClick={onClear} size="sm" variant="outline">
          {c.clearFilters}
        </Button>
      )}
      {notice}
      {error && (
        <CatalogAlert onRetry={onRetry} retryLabel={c.retry} title={c.loadFailed}>
          {error.message}
        </CatalogAlert>
      )}
      {!entries.length && pending ? <AgentCapabilitySkeleton /> : null}
      {/* Until the installed list answers, the agent's own section holds its place above the library. */}
      {entries.length > 0 && installedPending ? <AgentCapabilitySkeleton /> : null}
      {sections.map(section => {
        if (installedPending && section.id !== 'available') {
          return null
        }

        const all = expanded.has(section.id) || Boolean(query)
        // The library can hold ~100k entries: it opens on a preview, then pages, never "all".
        const cap = section.id === 'available' ? (all ? limit : AVAILABLE_PREVIEW) : all ? undefined : section.preview
        const shown = cap === undefined ? section.entries : section.entries.slice(0, cap)
        const total = section.entries.length
        const expand = () => setExpanded(current => new Set(current).add(section.id))

        const footer =
          shown.length >= total ? null : section.id === 'available' ? (
            <AgentCapabilityMore label={c.more} onClick={all ? onMore : expand} />
          ) : (
            <AgentCapabilityMore label={copy.showAll(total)} onClick={expand} />
          )

        return (
          <AgentCapabilitySection
            description={section.describe(shown.length, total)}
            footer={footer}
            key={section.id}
            title={section.title}
          >
            {shown.map(entry => (
              <AgentCapabilityRow
                controls={renderAction(entry)}
                description={entry.description}
                entryId={entry.id}
                key={entry.id}
                name={entry.name}
                onOpen={() => open(entry)}
                tags={agentCatalogTags(kind, entry)}
              />
            ))}
          </AgentCapabilitySection>
        )
      })}
      {entries.length === 0 && !pending && !error && (
        <AgentCatalogEmpty
          failed={installedFailed ?? Boolean(notice)}
          installedOnly={Boolean(installedOnly)}
          onClear={onClear}
          pending={installedPending}
          searching={Boolean(query)}
        />
      )}
      <InstalledListLibraryLink label={banner.browse} shown={Boolean(installedOnly)} to={browse} />
      {selected && (
        <CatalogDetailDialog
          onEscapeKeyDown={event => {
            if (onDetailEscape?.()) {
              event.preventDefault()
            }
          }}
          onOpenChange={onDetailOpenChange}
          onSelect={onSelect}
          open={detailOpen}
          order={entries}
          selectedId={selected.id}
        >
          {details}
        </CatalogDetailDialog>
      )}
    </div>
  )
}

/** The shell's frame: the sticky tab-tools row, or the same row kept while a category page owns
 *  the header. */
const usesTwoRowLayout = (stickyRow: boolean, drilldownActive: boolean | undefined) =>
  stickyRow || Boolean(drilldownActive)

/** A drilled category page can be empty; its head stays, and the page still renders its frame. */
const hasCatalogPage = (selected: CatalogEntry | undefined, active: CatalogDrilldown | null) =>
  Boolean(selected || active)

/** The shelves' view while a drill-down is open (or settling): the pre-drill record, so neither the
 *  drill nor Back regroups the feed. Once closed, the current facets/entries take over again. */
const drillShelf = (
  active: CatalogDrilldown | null,
  closed: CatalogDrilldown | null,
  facets: CatalogFacets,
  entries: CatalogEntry[],
  currentKey: string
) => {
  const record = active ?? closed

  return {
    entries: record?.previousEntries ?? entries,
    facets: record?.previousFacets ?? facets,
    key: record?.returnKey ?? currentKey,
    record
  }
}

/** The feed's first-paint gate: no rows while the library is still loading (or failed). */
const catalogIsLoading = (entries: CatalogEntry[], pending: boolean, error: unknown) =>
  !entries.length && (pending || Boolean(error))

/** Every input that changes what the shelves hold. Drilling freezes this key to the pre-drill one,
 *  so neither the drill nor Back remounts <CatalogDiscovery> (including a multi-category See all). */
const catalogFilterKey = (facets: CatalogFacets, query: string, sort: CatalogSort) =>
  [
    facets.sources.join(','),
    facets.categories.join(','),
    facets.tags.join(','),
    query,
    sort,
    String(facets.installedOnly),
    String(facets.updatesOnly)
  ].join(':')

/** The redesigned catalog is cards-only; classic keeps the list/card choice it persisted. */
function useCatalogCardView(twoRow: boolean) {
  const saved = useStore($catalogCardView)

  return { cardView: twoRow || saved, savedCardView: saved }
}

/** Exits detail sub-modes (e.g. SKILL.md editor) whenever the actual selected entry changes or unmounts. */
function useDetailExitOnChange(entryId: string | undefined, onDetailExit?: () => void) {
  useEffect(
    () => () => {
      onDetailExit?.()
    },
    [entryId, onDetailExit]
  )
}

// A merged skills category folds several raw feed keys; drilling it selects all of them so
// the menu checkbox, drill trail and one-click clear describe the same canonical category.
function useSkillCategoryGrouping(
  redesign: boolean,
  kind: CatalogKind,
  categories: ReturnType<typeof catalogCategories>,
  chooseCategory: (value: string | readonly string[]) => void
) {
  const grouping = useMemo(
    () => (redesign && kind === 'skills' ? skillCategoryGrouping(categories) : null),
    [redesign, kind, categories]
  )
  const resolveCategoryValues = useCallback(
    (value: string) => (grouping ? categoryValues(value, grouping) : [value]),
    [grouping]
  )
  const chooseCategoryValue = useCallback(
    (value: string) => chooseCategory(resolveCategoryValues(value)),
    [chooseCategory, resolveCategoryValues]
  )

  return { grouping, resolveCategoryValues, chooseCategoryValue }
}

/** True when clearing detailOpen actually hides the detail surface (dialogs or <sm single-column Classic list). */
function hidesDetailOnClose(inDialog: boolean): boolean {
  return inDialog || (typeof window !== 'undefined' && Boolean(window.matchMedia?.('(width < 40rem)').matches))
}

function CatalogDetailOverlay({
  details,
  onEscapeKeyDown,
  onOpenChange,
  onSelect,
  open,
  order,
  selected
}: {
  details: ReactNode
  onEscapeKeyDown?: (event: KeyboardEvent) => void
  onOpenChange: (open: boolean) => void
  onSelect: (id: string) => void
  open: boolean
  order: CatalogEntry[]
  selected: CatalogEntry | undefined
}) {
  if (!selected) {
    return null
  }

  return (
    <CatalogDetailDialog
      onEscapeKeyDown={onEscapeKeyDown}
      onOpenChange={onOpenChange}
      onSelect={onSelect}
      open={open}
      order={order}
      selectedId={selected.id}
    >
      {details}
    </CatalogDetailDialog>
  )
}
interface CatalogClassicListProps {
  currentKey: string
  detailOpen: boolean
  details: ReactNode
  entries: CatalogEntry[]
  /** The detail column's footer; a provider-managed row shows none (its provider owns the snapshot). */
  footer?: ReactNode
  groupInstalledBy?: (entry: CatalogEntry) => string | null
  isInstalled: (entry: CatalogEntry) => boolean
  kind: CatalogKind
  limit: number
  /** Rendered after the public "More" button: the registered sources with a further page. */
  moreSources?: ReactNode
  onCategory: (value: string) => void
  onCloseDetail: () => void
  onMore: () => void
  onOpen: (entry: CatalogEntry) => void
  onSearch: (value: string) => void
  onTag: (value: string | null) => void
  pane?: ReactNode
  renderGroupHeader?: (group: string) => ReactNode
  /** Only called for section rows (the grouped layout); flat rows stay plain. */
  renderRowAction?: (entry: CatalogEntry) => ReactNode
  selectedId: string
}

/** Classic's two-pane list (saved list view): rows on the left, the selected entry's detail docked
 *  on the right. The redesigned catalog is cards-only and never renders it. */
function CatalogClassicList({
  currentKey,
  detailOpen,
  details,
  entries,
  footer,
  groupInstalledBy,
  isInstalled,
  kind,
  limit,
  moreSources,
  onCategory,
  onCloseDetail,
  onMore,
  onOpen,
  onSearch,
  onTag,
  pane,
  renderGroupHeader,
  renderRowAction,
  selectedId
}: CatalogClassicListProps) {
  const { t } = useI18n()

  const page = entries.slice(0, limit)
  const row = (entry: CatalogEntry, inSection = false) => (
    <CatalogListRow
      action={inSection ? renderRowAction?.(entry) : undefined}
      entry={entry}
      indent={inSection}
      installed={isInstalled(entry)}
      key={entry.id}
      kind={kind}
      onCategory={onCategory}
      onOpen={onOpen}
      onSearch={onSearch}
      onTag={onTag}
      selected={entry.id === selectedId}
    />
  )

  // Opt-in sections (skills): keyed rows group under a header; null-key rows
  // (the public feed) stay flat, after the sections.
  let rows: React.ReactNode

  if (!groupInstalledBy) {
    rows = page.map(entry => row(entry))
  } else {
    const byGroup = new Map<string, CatalogEntry[]>()
    const flatRows: CatalogEntry[] = []

    for (const entry of page) {
      const group = groupInstalledBy(entry)

      if (group === null) {
        flatRows.push(entry)
      } else {
        byGroup.set(group, [...(byGroup.get(group) ?? []), entry])
      }
    }

    const sections = Array.from(byGroup.entries()).sort((a, b) => a[0].localeCompare(b[0]))

    rows = (
      <>
        {sections.map(([group, groupRows]) => (
          <div className="contents" key={group}>
            {renderGroupHeader?.(group)}
            {groupRows.map(entry => row(entry, true))}
          </div>
        ))}
        {flatRows.map(entry => row(entry))}
      </>
    )
  }

  return (
    <div
      className={cn(
        'h-full min-h-0',
        detailOpen ? '[&_aside]:max-sm:hidden' : '[&_main]:max-sm:hidden [&>.master-detail>section]:max-sm:hidden'
      )}
      data-catalog-list={kind}
    >
      <MasterDetail pane={pane} resizeId="capabilities-split" split="wide">
        <ListColumn key={currentKey}>
          {rows}
          {entries.length > limit && <CatalogMoreButton onMore={onMore} />}
          {moreSources}
        </ListColumn>
        <DetailColumn footer={footer}>
          <div className="sm:hidden">
            <Button onClick={onCloseDetail} size="sm" variant="text">
              <Codicon name="arrow-left" />
              {t.catalog.back}
            </Button>
          </div>
          {details}
        </DetailColumn>
      </MasterDetail>
    </div>
  )
}

/** Clearing the query only widens results, and a deep link clears it while selecting its target.
 *  A deep link asks to open one entry; selection stays local afterwards. */
function useCatalogSelectionSync(
  deferredQuery: string,
  selectedEntryId: string | null | undefined,
  setLimit: Dispatch<SetStateAction<number>>,
  setSelectedId: Dispatch<SetStateAction<string | null>>,
  setDetailOpen: Dispatch<SetStateAction<boolean>>
) {
  useEffect(() => {
    setLimit(PAGE_SIZE)

    if (deferredQuery) {
      setSelectedId(null)
    }
  }, [deferredQuery, setLimit, setSelectedId])

  useEffect(() => {
    if (!selectedEntryId) {
      return
    }

    setSelectedId(selectedEntryId)
    setDetailOpen(true)
  }, [selectedEntryId, setDetailOpen, setSelectedId])
}

/** The browser's own root: the redesign scrolls the page (its catalog box gives up the wheel);
 *  Classic scrolls the tab and tracks the pointer over it. */
function useCatalogRoot(redesign: boolean) {
  const root = useRef<HTMLDivElement>(null)
  const pageScroller = useCallback(() => {
    const node = root.current

    return (
      (node?.closest('.page-scroll') as HTMLElement | null) ??
      node?.querySelector<HTMLElement>('[data-catalog-scroll]') ??
      null
    )
  }, [])
  useEffect(
    () => (CATALOG_POINTER_ENABLED && !redesign && root.current ? trackCatalogPointer(root.current) : undefined),
    [redesign]
  )

  return { pageScroller, root }
}

// Props take no destructuring defaults: React Compiler 1.0 skips components that have them.
export const CatalogBrowser = memo(function CatalogBrowser({
  kind,
  agentLayout,
  isInstalled,
  onInstall,
  isInstalling,
  isSuperseded,
  installedEntries,
  matchInstalled,
  actions,
  headerActions,
  onUpdateAll,
  updateAllRunning,
  installedFailed,
  installedPending,
  notice,
  renderDetailPane,
  onDetailEscape,
  onDetailExit,
  renderInstalledDetail,
  renderInstalledAction,
  groupInstalledBy,
  renderGroupHeader,
  installedOnly,
  selectedEntryId,
  detailSuppressed,
  sources,
  sourceMore,
  query,
  onQueryChange,
  searchHints,
  drilldownActive,
  onDrilldownChange
}: CatalogBrowserProps) {
  const { t } = useI18n()
  const c = t.catalog
  const redesign = usePortalShell()
  // The redesigned page gives this tab its own tools row under the tab row (HADESK-336); classic,
  // embedded and headerless surfaces keep the one-row header they have always had. A category
  // drill-down hides that header, so the shell's frame keeps this tab's row layout while open.
  const twoRow = usesTwoRowLayout(usePageStickySecondary(), drilldownActive)
  // The redesigned catalog is cards/discovery only, even if classic saved a list preference;
  // classic keeps that stored choice for itself.
  const { cardView, savedCardView } = useCatalogCardView(twoRow)
  const inDialog = Boolean(agentLayout || cardView)

  const { data, fetched, installed, isPending, error, refetch } = useDeferredCatalog(
    kind,
    installedEntries,
    Boolean(installedOnly)
  )

  const normalizedQuery = (query ?? '').trim().toLowerCase()
  const deferredRawQuery = useDeferredValue(normalizedQuery)
  const deferredQuery = normalizedQuery ? deferredRawQuery : ''
  const [selectedId, setSelectedId] = useState<string | null>(selectedEntryId ?? null)
  const [detailOpen, setDetailOpen] = useState(false)
  const [limit, setLimit] = useState(PAGE_SIZE)

  const handleDetailOpenChange = useCallback(
    (open: boolean) => {
      setDetailOpen(open)

      if (!open) {
        onDetailExit?.()
      }
    },
    [onDetailExit]
  )

  const closeDetailSurface = useCallback(() => {
    setDetailOpen(false)

    if (hidesDetailOnClose(inDialog)) {
      onDetailExit?.()
    }
  }, [inDialog, onDetailExit])

  const resetSelection = () => {
    setLimit(PAGE_SIZE)
    setSelectedId(null)
    closeDetailSurface()
  }

  const filters = useCatalogFilters(kind, resetSelection)
  const { chooseCategory, facets, restore, setSort, setSortQuiet, sort: sortChoice, toggleCategory, toggleTag } = filters
  useSourceRetirement(sources, facets.sources, filters.dropSources)

  // `auto` follows the query: Relevance while searching, the kind's browse default otherwise. An
  // explicit pick (Name, Newest, …) sticks until the user changes it.
  const sort = resolveCatalogSort(sortChoice, kind, deferredQuery)

  // Clearing the query widens results; a deep link clears it and opens its target.
  useCatalogSelectionSync(deferredQuery, selectedEntryId, setLimit, setSelectedId, setDetailOpen)

  const { pageScroller, root } = useCatalogRoot(redesign)
  // A browser that unmounts while its category page is open (a tab/scope switch) must not leave
  // the shell's header hidden.
  useEffect(() => () => onDrilldownChange?.(false), [onDrilldownChange])

  const { entries, visible, updateCount } = catalogRows(data ?? NO_ROWS, installed, matchInstalled, isSuperseded, sources)

  const installedCount = useMemo(() => visible.filter(isInstalled).length, [visible, isInstalled])
  const filtered = catalogResults(visible, facets, deferredQuery, isInstalled, kind, sort, sources)
  const visibleById = memoCatalogById(visible)
  const categories = memoCatalogCategories(visible)
  const sourceFacets = memoCatalogSources(visible, kind, sources)
  const tags = memoCatalogTags(visible, facets.tags, TAG_LIMIT)
  const { grouping, resolveCategoryValues, chooseCategoryValue } = useSkillCategoryGrouping(redesign, kind, categories, chooseCategory)

  const discover = isDiscoverView(facets, deferredQuery, kind, sort, grouping)
  const pageOrder = filtered
  const currentKey = catalogFilterKey(facets, deferredQuery, sort)

  const selected = (selectedId ? visibleById.get(selectedId) : undefined) ?? filtered[0]
  const related = detailRelated(filtered, selected, !cardView || detailOpen)

  useDetailExitOnChange(selected?.id, onDetailExit)

  const handleQueryChange = useCatalogQueryHandler(onQueryChange, query, sortChoice, setSortQuiet)

  const searchFor = useCallback(
    (value: string) => {
      handleQueryChange(value)
      setLimit(PAGE_SIZE)
      setSelectedId(null)
      closeDetailSurface()
    },
    [closeDetailSurface, handleQueryChange]
  )

  const restoreQuery = handleQueryChange
  const { active, back, closed, drill, reset } = useCatalogDrilldown({
    currentKey,
    enabled: twoRow,
    entries: filtered,
    facets,
    onActiveChange: onDrilldownChange,
    onChoose: chooseCategory,
    onRestoreFacets: restore,
    onRestoreQuery: restoreQuery,
    onRestoreSort: setSort,
    query: query ?? '',
    resolveValues: resolveCategoryValues,
    scroller: pageScroller,
    sort: sortChoice
  })
  const { entries: discoveryEntries, facets: discoveryFacets, key: scrollKey, record } = drillShelf(
    active,
    closed,
    facets,
    filtered,
    currentKey
  )
  const head = (
    <CatalogDrilldownHead active={active} count={filtered.length} grouping={grouping} kind={kind} onBack={back} />
  )

  const clearFilters = () => {
    reset()
    handleQueryChange('')
    filters.clear()
    setSort('auto')
  }

  const toggleCategoryFilter = useCallback(
    (value: string | readonly string[] | null) => {
      reset()
      toggleCategory(value)
    },
    [reset, toggleCategory]
  )

  const openEntry = useCallback((entry: CatalogEntry) => {
    setSelectedId(entry.id)
    setDetailOpen(true)
  }, [])

  const loadMore = useCallback(() => setLimit(value => value + PAGE_SIZE), [])
  // Installed entries get the owner's switch + ⋯ menu; the rest get a one-way +.
  // Hero cards and the detail have room to spell it out: "+ Install".
  const entryAction = useCallback(
    (entry: CatalogEntry, labeled?: boolean, surface: 'detail' | 'item' = 'item') => {
      const installedAction = renderInstalledAction?.(entry, surface)

      if (installedAction === false) {
        return null
      }

      return (
        installedAction || (
          <CatalogEntryInstall
            entry={entry}
            installed={isInstalled(entry)}
            installedPending={Boolean(installedPending)}
            installing={isInstalling?.(entry) ?? false}
            kind={kind}
            labeled={labeled}
            onInstall={() => {
              if (kind === 'plugins') {
                setDetailOpen(false)
              }

              onInstall(entry)
            }}
          />
        )
      )
    },
    [installedPending, isInstalled, isInstalling, kind, onInstall, renderInstalledAction]
  )

  const card = useCallback(
    (
      entry: CatalogEntry,
      accentIndex: number,
      variant: CatalogCardVariant = 'default',
      placement?: React.CSSProperties
    ) => (
      <CatalogCard
        accentIndex={accentIndex}
        action={entryAction(entry, variant === 'hero')}
        entry={entry}
        key={entry.id}
        onCategory={drill}
        onOpen={openEntry}
        onSearch={searchFor}
        onTag={toggleTag}
        style={placement}
        variant={variant}
      />
    ),
    [drill, entryAction, openEntry, searchFor, toggleTag]
  )
  const details = selected ? (
    <CatalogDetail
      action={entryAction(selected, true, 'detail')}
      dialog={inDialog}
      entry={selected}
      kind={kind}
      management={renderInstalledDetail?.(selected, inDialog)}
      onCategory={drill}
      onRelated={entry => setSelectedId(entry.id)}
      onSearch={searchFor}
      onTag={toggleTag}
      related={related}
    />
  ) : null

  const toggleView = () => {
    handleDetailOpenChange(false)
    $catalogCardView.set(!savedCardView)
  }

  if (agentLayout) {
    return (
      <AgentCatalog
        actions={actions}
        detailOpen={showCatalogDetail(detailOpen, detailSuppressed)}
        details={details}
        entries={filtered}
        error={error}
        facets={facets}
        headerActions={headerActions}
        installedFailed={installedFailed}
        installedOnly={installedOnly}
        installedPending={Boolean(installedPending)}
        isInstalled={isInstalled}
        kind={kind}
        libraryCount={fetched?.length}
        limit={limit}
        notice={notice}
        onClear={clearFilters}
        onDetailEscape={onDetailEscape}
        onDetailOpenChange={handleDetailOpenChange}
        onMore={() => setLimit(value => value + PAGE_SIZE)}
        onQueryChange={handleQueryChange}
        onRetry={() => void refetch()}
        onSelect={setSelectedId}
        pending={isPending}
        query={query}
        renderAction={entryAction}
        searchHints={searchHints}
        selected={selected}
      />
    )
  }

  return (
    <div className="@container/catalog flex h-full min-h-0 min-w-0" data-catalog={kind} ref={root}>
      <div className="flex min-h-0 min-w-0 flex-1 flex-col">
        <div className="flex min-h-0 min-w-0 flex-1 flex-col" data-catalog-results>
          {/* A category page draws the shared HADESK-387 head itself; the shell hides its own. */}
          {head}
          {/* HADESK-336: the tab row is tabs only; this tab's search, filters, Sort and setup
              actions own the tools row beneath it. Classic keeps one inline row with its view
              toggle. */}
          <CatalogControlRows
            actions={actions}
            cardView={cardView}
            categories={categories}
            drilldownActive={Boolean(drilldownActive)}
            facets={facets}
            filters={filters}
            headerActions={headerActions}
            installedCount={installedCount}
            kind={kind}
            onCategory={toggleCategoryFilter}
            onClear={clearFilters}
            onQueryChange={handleQueryChange}
            onToggleView={toggleView}
            onUpdateAll={onUpdateAll}
            query={query}
            resultCount={filtered.length}
            searchHints={searchHints}
            sortState={{ choice: sortChoice, entries: visible, onChange: setSort, query: deferredQuery, value: sort }}
            sourceLabels={sources}
            sources={sourceFacets}
            tags={tags}
            twoRow={twoRow}
            updateAllRunning={Boolean(updateAllRunning)}
            updateCount={updateCount}
          />
          {notice}
          {error && entries.length > 0 && (
            <CatalogAlert onRetry={() => void refetch()} retryLabel={c.retry} title={c.loadFailed}>
              {error.message}
            </CatalogAlert>
          )}
          <div className="min-h-0 flex-1">
            {catalogIsLoading(entries, isPending, error) ? (
              <CatalogLoadState error={error} kind={kind} onRetry={() => void refetch()} />
            ) : !hasCatalogPage(selected, active) ? (
              <CatalogNoResults onClear={clearFilters} />
            ) : cardView ? (
              <>
                <CatalogCards
                  actions={actions}
                  card={card}
                  discover={discover}
                  discoveryEntries={discoveryEntries}
                  discoveryFacets={discoveryFacets}
                  drilled={Boolean(record)}
                  entries={filtered}
                  grid={twoRow}
                  grouping={grouping}
                  groupInstalledBy={groupInstalledBy}
                  kind={kind}
                  limit={limit}
                  onCategory={drill}
                  onClear={clearFilters}
                  onMore={loadMore}
                  onSource={filters.toggleSource}
                  renderGroupHeader={renderGroupHeader}
                  scrollKey={scrollKey}
                  sourceMore={visibleSourceMore(facets, sourceMore)}
                  sources={sources}
                />
                <CatalogDetailOverlay
                  details={details}
                  onEscapeKeyDown={event => {
                    if (onDetailEscape?.()) {
                      event.preventDefault()
                    }
                  }}
                  onOpenChange={handleDetailOpenChange}
                  onSelect={setSelectedId}
                  open={showCatalogDetail(detailOpen, detailSuppressed)}
                  order={pageOrder}
                  selected={selected}
                />
              </>
            ) : (
              <CatalogClassicList
                currentKey={currentKey}
                detailOpen={detailOpen}
                details={details}
                entries={filtered}
                footer={detailFooter(selected, c.snapshotHint)}
                groupInstalledBy={groupInstalledBy}
                isInstalled={isInstalled}
                kind={kind}
                limit={limit}
                moreSources={<ProviderMoreButton labels={sources} more={visibleSourceMore(facets, sourceMore)} />}
                onCategory={chooseCategoryValue}
                onCloseDetail={() => handleDetailOpenChange(false)}
                onMore={loadMore}
                onOpen={openEntry}
                onSearch={searchFor}
                onTag={filters.toggleTag}
                pane={renderDetailPane?.(selected)}
                renderGroupHeader={renderGroupHeader}
                renderRowAction={groupInstalledBy ? entry => entryAction(entry) : undefined}
                selectedId={selected.id}
              />
            )}
          </div>
        </div>
      </div>
    </div>
  )
})
