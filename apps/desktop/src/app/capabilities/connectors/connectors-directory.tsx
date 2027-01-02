import { type ReactNode } from 'react'

import { PanelEmpty } from '@/app/overlays/panel'
import { Button } from '@/components/ui/button'
import { ErrorBanner } from '@/components/ui/error-state'
import { type Translations, useI18n } from '@/i18n'

import { CapabilitySearch } from '../ui/capability-search'

import { browseConnectors, type BrowseSection } from './browse'
import { ConnectorRowCard } from './connector-row-card'
import { ConnectorsFilterBar } from './connectors-filter-bar'
import { cardKey, EMPTY_CONNECTORS_FILTER } from './derive'
import { showsAttentionFirst } from './derive-page'
import { type ConnectionsCopy, useConnectionsCopy } from './redesign/connections-copy'
import type { ConnectionCategoryKey } from './redesign/taxonomy'
import { ToolsWash } from './tools-status'
import type { ConnectorCardModel, ConnectorsFilter } from './types'

export interface ConnectorsDirectoryProps {
  addYourOwn?: ReactNode
  busyKey?: null | string
  cards: ConnectorCardModel[]
  filter: ConnectorsFilter
  hostedFailed?: boolean
  loading?: boolean
  notices?: ReactNode
  onFilterChange: (next: ConnectorsFilter) => void
  onOpen: (card: ConnectorCardModel) => void
  onPrefetch?: (card: ConnectorCardModel) => void
  onRetryHosted?: () => void
  onServerToggle?: (card: ConnectorCardModel, next: boolean) => void
  onVerb?: (card: ConnectorCardModel) => void
  selectedKey?: null | string
  /** Whose connectors the installed groups are ("Agent in ops"), said under each one's head. */
  owner?: string
}

export function ConnectorsDirectory({
  addYourOwn,
  busyKey = null,
  cards,
  filter,
  hostedFailed = false,
  loading = false,
  notices,
  onFilterChange,
  onOpen,
  onPrefetch,
  onRetryHosted,
  onServerToggle,
  onVerb,
  owner,
  selectedKey = null
}: ConnectorsDirectoryProps) {
  const { t } = useI18n()
  const copy = t.connectorsPage
  const conn = useConnectionsCopy()
  const set = (patch: Partial<ConnectorsFilter>) => onFilterChange({ ...filter, ...patch })
  const categoryName = (id: ConnectionCategoryKey) => (id === 'other' ? conn.sections.other : conn.categories[id].name)

  const model = browseConnectors(cards, filter, categoryName)

  return (
    <div className="flex min-h-0 flex-1 flex-col" data-slot="connectors-directory">
      {cards.length === 0 ? null : (
        <>
          <CapabilitySearch
            actions={addYourOwn}
            onChange={query => set({ query })}
            placeholder={copy.searchPlaceholder(cards.length)}
            scope={copy.title}
            value={filter.query}
          />

          <ConnectorsFilterBar categoryName={categoryName} filter={filter} model={model} onFilterChange={onFilterChange} />
        </>
      )}

      {notices ? <div className="mt-(--capabilities-gap-controls) shrink-0 empty:hidden">{notices}</div> : null}

      {hostedFailed && onRetryHosted ? (
        <ErrorBanner className="mt-(--capabilities-gap-controls) shrink-0 items-center">
          <span className="flex flex-wrap items-center gap-x-1.5 gap-y-1">
            <span className="font-medium">{copy.page.hostedFailedTitle}</span>
            <span className="opacity-80">{copy.page.hostedFailedBody}</span>
            <Button className="text-destructive" onClick={onRetryHosted} size="xs" variant="text">
              {copy.page.retry}
            </Button>
          </span>
        </ErrorBanner>
      ) : null}

      {loading ? (
        <div className="mt-(--capabilities-gap-lead)"><ToolsWash label={copy.page.loading} rows={10} /></div>
      ) : model.sections.length > 0 ? (
        <div className="capabilities-sections min-h-0 flex-1 overflow-y-auto overscroll-contain pb-4">
          {model.sections.map(section => (
            <Section
              busyKey={busyKey}
              key={section.id}
              onOpen={onOpen}
              onPrefetch={onPrefetch}
              onServerToggle={onServerToggle}
              onVerb={onVerb}
              owner={section.id === 'yours' || section.id === 'off' ? owner : undefined}
              section={section}
              selectedKey={selectedKey}
            />
          ))}
        </div>
      ) : cards.length === 0 ? (
        hostedFailed ? null : (
          <PanelEmpty action={addYourOwn} icon="plug" title={copy.page.emptyTitle} />
        )
      ) : (
        <PanelEmpty
          action={
            <div className="flex items-center gap-2">
              <Button onClick={() => set(EMPTY_CONNECTORS_FILTER)} size="xs" variant="secondary">
                {copy.page.clearSearch}
              </Button>
              {addYourOwn}
            </div>
          }
          description={copy.page.noMatchBody}
          icon="search"
          title={copy.page.noMatchTitle}
        />
      )}
    </div>
  )
}

function sectionHead(
  { cards, id }: BrowseSection,
  copy: Translations['connectorsPage']['group'],
  conn: ConnectionsCopy
): { subtitle?: string; title: string } {
  if (id === 'yours') {
    return { subtitle: showsAttentionFirst({ cards, id: 'connected' }) ? copy.connectedNote : undefined, title: copy.connected }
  }

  if (id === 'off') {
    return { subtitle: copy.offNote, title: copy.off }
  }

  return id === 'other' ? { title: conn.sections.other } : { subtitle: conn.categories[id].subtitle, title: conn.categories[id].name }
}

function Section({
  busyKey,
  onOpen,
  onPrefetch,
  onServerToggle,
  onVerb,
  owner,
  section,
  selectedKey
}: {
  busyKey: null | string
  onOpen: (card: ConnectorCardModel) => void
  onPrefetch?: (card: ConnectorCardModel) => void
  onServerToggle?: (card: ConnectorCardModel, next: boolean) => void
  onVerb?: (card: ConnectorCardModel) => void
  owner?: string
  section: BrowseSection
  selectedKey: null | string
}) {
  const { t } = useI18n()
  const copy = t.connectorsPage.group
  const conn = useConnectionsCopy()
  const { subtitle, title } = sectionHead(section, copy, conn)

  return (
    <section data-connectors-section={section.id}>
      <header className="catalog-section-heading">
        <div>
          <h2>
            {title}
            <span className="ml-2 font-normal tabular-nums text-(--ui-text-tertiary)">{section.cards.length}</span>
          </h2>
          {subtitle ? <p>{subtitle}</p> : null}
          {owner ? <p>{owner}</p> : null}
        </div>
      </header>

      <div className="grid gap-3 sm:grid-cols-2">
        {section.cards.map(card => {
          const key = cardKey(card)

          return (
            <ConnectorRowCard
              busy={busyKey === key}
              card={card}
              key={key}
              onOpen={() => onOpen(card)}
              onPrefetch={onPrefetch ? () => onPrefetch(card) : undefined}
              onServerToggle={onServerToggle ? next => onServerToggle(card, next) : undefined}
              onVerb={onVerb ? () => onVerb(card) : undefined}
              selected={selectedKey === key}
            />
          )
        })}
      </div>
    </section>
  )
}
