import { useStore } from '@nanostores/react'
import { memo, type ReactNode, useCallback, useDeferredValue, useEffect, useRef, useState } from 'react'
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
import { PageStickyControls, PageStickySecondaryControls, usePageStickySecondary } from '../../page-search-shell'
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
import { CatalogFilterBar } from './catalog-filter-bar'
import { CatalogListRow } from './catalog-list-row'
import { CATALOG_POINTER_ENABLED, trackCatalogPointer } from './catalog-pointer'
import {
  catalogCategories,
  type CatalogFacets,
  type CatalogSort,
  catalogSortOptions,
  catalogTags,
  filterCatalog,
  relatedEntries,
  sortCatalog,
  sourceFacetValues
} from './catalog-query'
import { CatalogSkeleton } from './catalog-skeleton'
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
  installedPending?: boolean
  notice?: ReactNode
  renderInstalledDetail?: (entry: CatalogEntry) => ReactNode
  renderInstalledAction?: (entry: CatalogEntry) => ReactNode
  selectedEntryId?: string | null
  detailSuppressed?: boolean
  sources?: Record<string, string>
  /** Provider sources with a further page and the fetch that loads it; rendered under their rows. */
  sourceMore?: SourceMore
  /** List what is installed and nothing else: no library section, and no library fetch. Installing
   *  happens on the page the banner links to. */
  installedOnly?: boolean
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
    sort: CatalogSort
  ) => sortCatalog(filterCatalog(visible, facets, query, isInstalled, kind), sort, kind)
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
  onChange
}: {
  entries: CatalogEntry[]
  kind: CatalogKind
  value: CatalogSort
  onChange: (value: CatalogSort) => void
}) {
  const { t } = useI18n()
  const c = t.catalog

  return (
    <Select onValueChange={next => onChange(next as CatalogSort)} value={value}>
      <SelectTrigger aria-label={c.sortBy} className="w-full" size="sm">
        <SelectValue placeholder={c.sortBy} />
      </SelectTrigger>
      <SelectContent>
        {catalogSortOptions(entries, kind, catalogSortLabels(c)).map(({ value: option, label }) => (
          <SelectItem key={option} value={option}>
            {label}
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  )
}

/** Row 2's Sort, standing beside Filters instead of inside its popover (HADESK-336). Renders
 *  nothing when the catalog has no sort options of its own. */
function CatalogSortMenu({
  entries,
  kind,
  value,
  onChange
}: {
  entries: CatalogEntry[]
  kind: CatalogKind
  value: CatalogSort
  onChange: (value: CatalogSort) => void
}) {
  const { t } = useI18n()
  const c = t.catalog
  const options = catalogSortOptions(entries, kind, catalogSortLabels(c))

  if (options.length === 0) {
    return null
  }

  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <Button
          aria-label={c.sortBy}
          className="catalog-filter-btn catalog-sort-btn"
          size="sm"
          type="button"
          variant="ghost"
        >
          <Codicon name="sort-precedence" />
          <span className="catalog-filter-btn-label">{c.sortBy}</span>
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end">
        <DropdownMenuRadioGroup onValueChange={next => onChange(next as CatalogSort)} value={value}>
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

/** Row 2's Sort: standalone and skills-only on the redesigned page; classic keeps the popover
 *  select for both catalogs (HADESK-336). */
function catalogSortControl(
  twoRow: boolean,
  kind: CatalogKind,
  entries: CatalogEntry[],
  value: CatalogSort,
  onChange: (value: CatalogSort) => void
) {
  if (!twoRow) {
    return <CatalogSortSelect entries={entries} kind={kind} onChange={onChange} value={value} />
  }

  return kind === 'skills' ? <CatalogSortMenu entries={entries} kind={kind} onChange={onChange} value={value} /> : null
}

interface CatalogControlRowsProps {
  actions: ReactNode
  categories: React.ComponentProps<typeof CatalogFilterBar>['categories']
  facets: CatalogFacets
  filters: ReturnType<typeof useCatalogFilters>
  headerActions?: ReactNode
  kind: CatalogKind
  onClear: () => void
  onQueryChange?: (value: string) => void
  query?: string
  resultCount: number
  searchHints?: string[]
  sortControl: ReactNode
  sourceLabels?: Record<string, string>
  sources: string[]
  tags: React.ComponentProps<typeof CatalogFilterBar>['tags']
  twoRow: boolean
  updateCount: number
  cardView: boolean
  onToggleView: () => void
}

/** The catalog's controls in the page header: one inline row in classic, and on the redesigned page
 *  this tab's own tools row under the tab row (HADESK-336). */
function CatalogControlRows({
  actions,
  categories,
  facets,
  filters,
  headerActions,
  kind,
  onClear,
  onQueryChange,
  query,
  resultCount,
  searchHints,
  sortControl,
  sourceLabels,
  sources,
  tags,
  twoRow,
  updateCount,
  cardView,
  onToggleView
}: CatalogControlRowsProps) {
  const filterBar = (
    <CatalogFilterBar
      actions={actions}
      categories={categories}
      facets={facets}
      kind={kind}
      onCategory={filters.toggleCategory}
      onClear={onClear}
      onInstalled={filters.toggleInstalled}
      onSource={filters.toggleSource}
      onTag={filters.toggleTag}
      onUpdates={filters.toggleUpdates}
      resultCount={resultCount}
      sortControl={sortControl}
      sortInline={twoRow}
      sourceLabels={sourceLabels}
      sources={sources}
      tags={tags}
      updateCount={updateCount}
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
        {filterBar}
      </PageStickyControls>
    )
  }

  return (
    <PageStickySecondaryControls>
      <CatalogSearchHeader hints={searchHints} kind={kind} onQueryChange={onQueryChange} query={query} />
      {filterBar}
      {headerActions ? <div className="catalog-row-actions">{headerActions}</div> : null}
    </PageStickySecondaryControls>
  )
}

function CatalogMoreButton({ onMore }: { onMore: () => void }) {
  const { t } = useI18n()

  return (
    <Button onClick={onMore} size="sm" variant="text">
      {t.catalog.more}
    </Button>
  )
}

function CatalogFilteredCards({
  entries,
  card,
  more,
  onMore,
  sourceMore,
  sources
}: {
  entries: CatalogEntry[]
  card: React.ComponentProps<typeof CatalogDiscovery>['card']
  more: boolean
  onMore: () => void
  sourceMore?: SourceMore
  sources?: Record<string, string>
}) {
  const cards = entries.map((entry, index) => card(entry, index, 'default'))

  return (
    <div className="catalog-filtered-results pt-(--capabilities-gap-lead) pb-2">
      {CATALOG_MASONRY ? (
        <Masonry data-catalog-hover-group>{cards}</Masonry>
      ) : (
        <div className="catalog-grid" data-catalog-hover-group>
          {cards}
        </div>
      )}
      {more && <CatalogMoreButton onMore={onMore} />}
      <ProviderMoreButton labels={sources} more={sourceMore} />
    </div>
  )
}

const CatalogCards = memo(function CatalogCards({
  actions,
  card,
  discover,
  entries,
  facets,
  kind,
  limit,
  onCategory,
  onMore,
  onSource,
  scrollKey,
  sourceMore,
  sources
}: {
  actions?: ReactNode
  card: React.ComponentProps<typeof CatalogDiscovery>['card']
  discover: boolean
  entries: CatalogEntry[]
  facets: CatalogFacets
  kind: CatalogKind
  limit: number
  onCategory: (category: string) => void
  onMore: () => void
  onSource: (source: string) => void
  scrollKey: string
  sourceMore?: SourceMore
  sources?: Record<string, string>
}) {
  return (
    <div className="flex h-full min-h-0 flex-col" data-catalog-cards={kind}>
      <div className="capabilities-scroll" data-catalog-scroll key={scrollKey}>
        {discover ? (
          <CatalogDiscovery
            actions={actions}
            byCategory={facets.categories.length > 1}
            card={card}
            entries={entries}
            kind={kind}
            narrowed={facets.sources.length > 0 || facets.categories.length > 1}
            onCategory={onCategory}
            onSource={onSource}
            sourceMore={sourceMore}
            sources={sources}
          />
        ) : (
          <CatalogFilteredCards
            card={card}
            entries={entries.slice(0, limit)}
            more={entries.length > limit}
            onMore={onMore}
            sourceMore={visibleSourceMore(facets, sourceMore)}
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

/** Discovery shelves show only while browsing everything. */
/** Shelves (not a flat grid) while nothing narrows or ranks by use the catalog, and also
 *  while only tiers (plugins) or several categories do: Official / Verified
 *  stay their own shelves, Community and multi-category picks keep their
 *  category shelves. One category is a drill-in, so it stays a flat grid. */
const isDiscoverView = (facets: CatalogFacets, query: string, kind: CatalogKind, sort: CatalogSort) =>
  sort !== 'usage' &&
  (kind === 'plugins' || !facets.sources.length) &&
  facets.categories.length !== 1 &&
  !facets.tags.length &&
  !query &&
  !facets.installedOnly &&
  !facets.updatesOnly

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
          failed={Boolean(notice)}
          installedOnly={Boolean(installedOnly)}
          onClear={onClear}
          pending={installedPending}
          searching={Boolean(query)}
        />
      )}
      <InstalledListLibraryLink label={banner.browse} shown={Boolean(installedOnly)} to={browse} />
      {selected && (
        <CatalogDetailDialog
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

/** The redesigned catalog is cards-only; classic keeps the list/card choice it persisted. */
function useCatalogCardView(twoRow: boolean) {
  const saved = useStore($catalogCardView)

  return { cardView: twoRow || saved, savedCardView: saved }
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
  installedPending,
  notice,
  renderInstalledDetail,
  renderInstalledAction,
  installedOnly,
  selectedEntryId,
  detailSuppressed,
  sources,
  sourceMore,
  query,
  onQueryChange,
  searchHints
}: CatalogBrowserProps) {
  const { t } = useI18n()
  const c = t.catalog
  const redesign = usePortalShell()
  // The redesigned page gives this tab its own tools row under the tab row (HADESK-336); classic,
  // embedded and headerless surfaces keep the one-row header they have always had.
  const twoRow = usePageStickySecondary()
  // The redesigned catalog is cards/discovery only, even if classic saved a list preference;
  // classic keeps that stored choice for itself.
  const { cardView, savedCardView } = useCatalogCardView(twoRow)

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

  const resetSelection = () => {
    setLimit(PAGE_SIZE)
    setSelectedId(null)
    setDetailOpen(false)
  }

  const filters = useCatalogFilters(kind, resetSelection)
  const { facets, sort } = filters
  useSourceRetirement(sources, facets.sources, filters.dropSources)

  // Clearing the query only widens results, and a deep link clears it while selecting its target.
  useEffect(() => {
    setLimit(PAGE_SIZE)

    if (deferredQuery) {
      setSelectedId(null)
    }
  }, [deferredQuery])

  // A deep link asks to open one entry; selection stays local afterwards.
  useEffect(() => {
    if (!selectedEntryId) {
      return
    }

    setSelectedId(selectedEntryId)
    setDetailOpen(true)
  }, [selectedEntryId])

  const root = useRef<HTMLDivElement>(null)
  useEffect(
    () => (CATALOG_POINTER_ENABLED && !redesign && root.current ? trackCatalogPointer(root.current) : undefined),
    [redesign]
  )

  const { entries, visible, updateCount } = catalogRows(data ?? NO_ROWS, installed, matchInstalled, isSuperseded, sources)

  const filtered = catalogResults(visible, facets, deferredQuery, isInstalled, kind, sort)
  const visibleById = memoCatalogById(visible)
  const categories = memoCatalogCategories(visible)
  const sourceFacets = memoCatalogSources(visible, kind, sources)
  const tags = memoCatalogTags(visible, facets.tags, TAG_LIMIT)

  const discover = isDiscoverView(facets, deferredQuery, kind, sort)
  const pageOrder = filtered

  const selected = (selectedId ? visibleById.get(selectedId) : undefined) ?? filtered[0]
  const related = detailRelated(filtered, selected, !cardView || detailOpen)

  const searchFor = useCallback(
    (value: string) => {
      onQueryChange?.(value)
      setLimit(PAGE_SIZE)
      setSelectedId(null)
      setDetailOpen(false)
    },
    [onQueryChange]
  )

  const clearFilters = () => {
    onQueryChange?.('')
    filters.clear()
  }

  const openEntry = useCallback((entry: CatalogEntry) => {
    setSelectedId(entry.id)
    setDetailOpen(true)
  }, [])

  const loadMore = useCallback(() => setLimit(value => value + PAGE_SIZE), [])
  // Installed entries get the owner's switch + ⋯ menu; the rest get a one-way +.
  // Hero cards and the detail have room to spell it out: "+ Install".
  const entryAction = useCallback(
    (entry: CatalogEntry, labeled?: boolean) =>
      renderInstalledAction?.(entry) || (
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
      ),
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
        onCategory={filters.chooseCategory}
        onOpen={openEntry}
        onSearch={searchFor}
        onTag={filters.toggleTag}
        style={placement}
        variant={variant}
      />
    ),
    [entryAction, filters.chooseCategory, filters.toggleTag, openEntry, searchFor]
  )
  const details = selected ? (
    <CatalogDetail
      action={entryAction(selected, true)}
      dialog={agentLayout || cardView}
      entry={selected}
      kind={kind}
      management={renderInstalledDetail?.(selected)}
      onCategory={filters.chooseCategory}
      onRelated={entry => setSelectedId(entry.id)}
      onSearch={searchFor}
      onTag={filters.toggleTag}
      related={related}
    />
  ) : null

  const toggleView = () => {
    setDetailOpen(false)
    $catalogCardView.set(!savedCardView)
  }
  // Row 2's Sort is standalone (after Filters) and skills-only; classic keeps its popover select.
  const sortControl = catalogSortControl(twoRow, kind, visible, sort, filters.setSort)

  const filterKey = [facets.sources, facets.categories, facets.tags].map(list => list.join(',')).join(':')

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
        installedOnly={installedOnly}
        installedPending={Boolean(installedPending)}
        isInstalled={isInstalled}
        kind={kind}
        libraryCount={fetched?.length}
        limit={limit}
        notice={notice}
        onClear={clearFilters}
        onDetailOpenChange={setDetailOpen}
        onMore={() => setLimit(value => value + PAGE_SIZE)}
        onQueryChange={onQueryChange}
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
          {/* HADESK-336: the tab row is tabs only; this tab's search, filters, Sort and setup
              actions own the tools row beneath it. Classic keeps one inline row with its view
              toggle. */}
          <CatalogControlRows
            actions={actions}
            cardView={cardView}
            categories={categories}
            facets={facets}
            filters={filters}
            headerActions={headerActions}
            kind={kind}
            onClear={clearFilters}
            onQueryChange={onQueryChange}
            onToggleView={toggleView}
            query={query}
            resultCount={filtered.length}
            searchHints={searchHints}
            sortControl={sortControl}
            sourceLabels={sources}
            sources={sourceFacets}
            tags={tags}
            twoRow={twoRow}
            updateCount={updateCount}
          />
          {notice}
          {error && entries.length > 0 && (
            <CatalogAlert onRetry={() => void refetch()} retryLabel={c.retry} title={c.loadFailed}>
              {error.message}
            </CatalogAlert>
          )}
          <div className="min-h-0 flex-1">
            {!entries.length && (isPending || error) ? (
              <CatalogLoadState error={error} kind={kind} onRetry={() => void refetch()} />
            ) : !selected ? (
              <CatalogNoResults onClear={clearFilters} />
            ) : cardView ? (
              <>
                <CatalogCards
                  actions={actions}
                  card={card}
                  discover={discover}
                  entries={filtered}
                  facets={facets}
                  kind={kind}
                  limit={limit}
                  onCategory={filters.chooseCategory}
                  onMore={loadMore}
                  onSource={filters.toggleSource}
                  scrollKey={`${filterKey}:${sort}:${deferredQuery}:${facets.installedOnly}:${facets.updatesOnly}`}
                  sourceMore={sourceMore}
                  sources={sources}
                />
                <CatalogDetailDialog
                  onOpenChange={setDetailOpen}
                  onSelect={setSelectedId}
                  open={showCatalogDetail(detailOpen, detailSuppressed)}
                  order={pageOrder}
                  selectedId={selected.id}
                >
                  {details}
                </CatalogDetailDialog>
              </>
            ) : (
              <div
                className={cn('h-full min-h-0', detailOpen ? '[&_aside]:max-sm:hidden' : '[&_main]:max-sm:hidden')}
                data-catalog-list={kind}
              >
                <MasterDetail resizeId="capabilities-split" split="wide">
                  <ListColumn key={`${filterKey}:${deferredQuery}`}>
                    {filtered.slice(0, limit).map(entry => (
                      <CatalogListRow
                        entry={entry}
                        installed={isInstalled(entry)}
                        key={entry.id}
                        kind={kind}
                        onCategory={filters.chooseCategory}
                        onOpen={openEntry}
                        onSearch={searchFor}
                        onTag={filters.toggleTag}
                        selected={entry.id === selected.id}
                      />
                    ))}
                    {filtered.length > limit && (
                      <CatalogMoreButton onMore={() => setLimit(value => value + PAGE_SIZE)} />
                    )}
                    <ProviderMoreButton labels={sources} more={visibleSourceMore(facets, sourceMore)} />
                  </ListColumn>
                  <DetailColumn footer={detailFooter(selected, c.snapshotHint)}>
                    <div className="sm:hidden">
                      <Button onClick={() => setDetailOpen(false)} size="sm" variant="text">
                        <Codicon name="arrow-left" />
                        {c.back}
                      </Button>
                    </div>
                    {details}
                  </DetailColumn>
                </MasterDetail>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  )
})
