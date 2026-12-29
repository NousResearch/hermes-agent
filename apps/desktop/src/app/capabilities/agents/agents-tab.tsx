import '../catalog/catalog-discovery.css'
import './agents.css'

import { useRef, useState } from 'react'
import { useSearchParams } from 'react-router'

import { Button } from '@/components/ui/button'
import { ErrorState } from '@/components/ui/error-state'
import { Sheet, SheetContent, useSheetExitPayload } from '@/components/ui/sheet'
import { useI18n } from '@/i18n'

import { PageStickySecondaryControls } from '../../page-search-shell'
import { CatalogSortMenu } from '../catalog/catalog-browser'
import { CatalogCard } from '../catalog/catalog-card'
import type { CatalogEntry } from '../catalog/catalog-data'
import { CatalogDeveloper } from '../catalog/catalog-developer'
import { CatalogFeaturedSlider } from '../catalog/catalog-featured-slider'
import { CatalogToolbar } from '../catalog/catalog-filter-bar'
import {
  catalogCategories,
  catalogSources,
  EMPTY_FACETS,
  filterCatalog,
  resolveCatalogSort,
  sortCatalog
} from '../catalog/catalog-query'
import { CatalogSkeleton } from '../catalog/catalog-skeleton'
import { useCatalogFilters } from '../catalog/use-catalog-filters'
import type { CapabilityScope } from '../scope-selector'

import { AgentCardActions } from './agent-card-actions'
import { AgentCredit } from './agent-credit'
import { AgentDetails } from './agent-details'
import { searchAgents } from './agent-search'
import { type AgentRecipe, useAgentCatalog } from './catalog'
import { useMarketCopy } from './market-copy'
import { useMarketAgents } from './use-market-agents'

export function AgentsTab({ scope }: { scope: CapabilityScope }) {
  return <AgentBrowser key={scope.key} scope={scope} />
}

function AgentBrowser({ scope }: { scope: CapabilityScope }) {
  const { t } = useI18n()
  const copy = useMarketCopy()
  const market = useMarketAgents(scope)
  const catalog = useAgentCatalog(market.entries, market.installed)
  const { cards, entriesById, featured } = catalog
  const sources = catalogSources(cards, 'agents')
  const categories = catalogCategories(cards.filter(card => !card.unlisted))
  const [query, setQuery] = useState('')
  const [selection, setView] = useState<AgentRecipe | null>(null)
  const [busy, setBusy] = useState(false)
  const root = useRef<HTMLDivElement>(null)
  const [params, setParams] = useSearchParams()
  const slug = params.get('agent')
  const linked = slug === null ? undefined : entriesById.get(slug)
  // The machine's own release can replace the hosted row while its sheet is open. Follow the listing,
  // and keep what was opened only if the agent leaves it.
  const selected = selection && (entriesById.get(selection.id) ?? selection)
  // The URL owns a linked sheet, including Back/Forward. A normal card stays local.
  const view = slug === null ? selected : (linked ?? null)
  const { payload, release } = useSheetExitPayload(view)

  function clearLink() {
    if (slug !== null) {
      const next = new URLSearchParams(params)
      next.delete('agent')
      setParams(next, { replace: true })
    }
  }
  function dismiss() {
    setView(null)
    clearLink()
  }
  function resetPosition() {
    const scroller = root.current?.closest('.page-scroll') ?? root.current
    if (scroller) {
      scroller.scrollTop = 0
    }
  }
  const filters = useCatalogFilters('agents', () => {
    dismiss()
    resetPosition()
  })
  const { facets } = filters
  const added = new Map<string, string[]>()
  for (const { id, name } of market.installed) {
    const copies = added.get(id) ?? []
    copies.push(name)
    added.set(id, copies)
  }
  const installed = (entry: CatalogEntry) => added.has(entry.id)
  const search = query.trim()
  const sort = resolveCatalogSort(filters.sort, 'agents', search)
  const matches = searchAgents(filterCatalog(cards, facets, '', installed, 'agents'), search)
  const items = sort === 'relevance' ? matches : sortCatalog(matches, sort, 'agents')
  const discover =
    !search && sort === 'discover' && !facets.installedOnly && !facets.categories.length && !facets.sources.length
  const alphabetical = sort === 'name'
  const reset = () => {
    filters.clear()
    filters.setSort('auto')
    setQuery('')
  }
  function browseTier(source: AgentRecipe['tier']) {
    setQuery('')
    const onlyTier =
      facets.sources.length === 1 &&
      facets.sources[0] === source &&
      !search &&
      !facets.installedOnly &&
      !facets.categories.length
    filters.restore({ ...EMPTY_FACETS, sources: onlyTier ? [] : [source] })
  }
  function open(entry: CatalogEntry) {
    clearLink()
    setView(entriesById.get(entry.id) ?? null)
  }

  function card(entry: CatalogEntry, index: number, hero = false) {
    const recipe = entriesById.get(entry.id)!
    const copies = added.get(entry.id) ?? []
    const footer = (
      <div className="catalog-card-footer">
        {entry.category && (
          <button
            className="market-category relative z-10"
            onClick={() => filters.chooseCategory(entry.category)}
            type="button"
          >
            {entry.categoryLabel}
          </button>
        )}
        <AgentCardActions
          copies={copies}
          key={copies.length === 1 ? copies[0] : undefined}
          market={market}
          onOpen={() => open(entry)}
          title={entry.name}
        />
      </div>
    )
    return (
      <CatalogCard
        accentIndex={index}
        byline={<AgentCredit onTier={browseTier} recipe={recipe} selected={facets.sources.includes(recipe.tier)} />}
        entry={entry}
        footer={footer}
        key={entry.id}
        onCategory={filters.chooseCategory}
        onOpen={open}
        onSearch={setQuery}
        onTag={filters.toggleTag}
        variant={hero ? 'hero' : 'compact'}
      />
    )
  }

  function renderResults() {
    return (
      <section data-catalog-section="agents">
        <header className="catalog-section-heading">
          <h2>
            {search
              ? copy.results
              : facets.installedOnly
                ? t.catalog.added
                : facets.sources.length === 1
                  ? t.catalog.tierLabels[facets.sources[0] as AgentRecipe['tier']]
                  : copy.all}{' '}
            <span className="catalog-count">{items.length}</span>
          </h2>
        </header>
        {items.length ? (
          <div className="catalog-bento" data-catalog-hover-group>
            {items.map((entry, index) => card(entry, index))}
          </div>
        ) : (
          <div className="market-empty" role="status">
            <strong>
              {market.loading
                ? t.common.loading
                : facets.installedOnly && !search && !added.size && !market.error
                  ? copy.emptyAdded
                  : copy.empty}
            </strong>
            <Button onClick={reset} variant="secondary">
              {copy.tryAll}
            </Button>
          </div>
        )}
      </section>
    )
  }

  function renderDiscovery() {
    return (
      <>
        {slug !== null && !linked && (
          <div className="market-error" role="alert">
            <span>{copy.notFound}</span>{' '}
            <Button onClick={reset} size="inline" variant="textStrong">
              {copy.tryAll}
            </Button>
          </div>
        )}
        {market.error && (
          <div className="market-error" role="alert">
            {copy.offline}{' '}
            <Button onClick={market.refresh} size="inline" variant="textStrong">
              {copy.retry}
            </Button>
          </div>
        )}
        {discover && featured.length > 0 && (
          <section data-catalog-section="featured">
            <header className="catalog-section-heading">
              <h2>{copy.marketplace}</h2>
            </header>
            <CatalogFeaturedSlider slides={featured.map((entry, index) => card(entry, index, true))} />
          </section>
        )}
      </>
    )
  }

  return (
    <>
      <PageStickySecondaryControls>
        <CatalogToolbar
          categories={categories}
          facets={facets}
          installedCount={cards.filter(installed).length}
          kind="agents"
          onCategory={filters.toggleCategory}
          onClear={reset}
          onClearSort={() => filters.setSort('auto')}
          onInstalled={filters.toggleInstalled}
          onQueryChange={value => {
            clearLink()
            resetPosition()
            setQuery(value)
          }}
          onSource={filters.toggleSource}
          onTag={filters.toggleTag}
          onUpdates={filters.toggleUpdates}
          query={query}
          resultCount={items.length}
          sortActive={alphabetical}
          sortLabel={alphabetical ? t.catalog.alphabetical : t.catalog.featured}
          sortMenu={
            <CatalogSortMenu
              active={alphabetical}
              checked={sort}
              entries={cards}
              kind="agents"
              onChange={filters.setSort}
              query={search}
            />
          }
          sources={sources}
          tags={[]}
          updateCount={0}
        />
      </PageStickySecondaryControls>
      <div className="flex min-h-0 flex-1 flex-col" data-catalog-results>
        {catalog.pending || (catalog.failed && market.receiptsPending) ? (
          <CatalogSkeleton />
        ) : catalog.failed ? (
          <div className="grid h-full place-items-center p-5" role="alert">
            <ErrorState title={t.catalog.loadFailed}>
              <Button
                onClick={() => {
                  void catalog.retry()
                  market.refresh()
                }}
                size="sm"
                variant="secondary"
              >
                {copy.retry}
              </Button>
            </ErrorState>
          </div>
        ) : (
          <div className="capabilities-scroll" data-catalog-scroll ref={root}>
            <div className="catalog-discovery agent-market">
              {renderDiscovery()}
              {renderResults()}
              {discover && <CatalogDeveloper kind="agents" />}
            </div>
          </div>
        )}
      </div>
      <Sheet
        onOpenChange={open => {
          if (!open && !busy) {
            dismiss()
          }
        }}
        open={view !== null}
      >
        <SheetContent
          className="market-detail w-full gap-0 sm:max-w-lg"
          onEscapeKeyDown={event => {
            // The sheet hears Escape before the name field does. There it only ends the rename.
            if (event.target instanceof HTMLElement && event.target.id === 'agent-name') {
              event.preventDefault()
            }
          }}
          onExitComplete={release}
          showCloseButton={!busy}
        >
          {payload && (
            <AgentDetails
              busy={busy}
              key={JSON.stringify([market.connectionId, payload.id])}
              market={market}
              onClose={dismiss}
              recipe={payload}
              setBusy={setBusy}
            />
          )}
        </SheetContent>
      </Sheet>
    </>
  )
}
