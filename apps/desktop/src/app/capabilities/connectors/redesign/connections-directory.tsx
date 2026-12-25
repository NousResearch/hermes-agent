import './connections.css'

import { memo, type ReactNode, useDeferredValue, useMemo } from 'react'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { ConnectorLogo } from '@/components/ui/connector-logo'
import { useI18n } from '@/i18n'
import { connectorIconUrl } from '@/lib/connector-tools'
import { cn } from '@/lib/utils'

import { PageStickyControls } from '../../../page-search-shell'
import { PageCard, PageSection } from '../../../redesign/page-section'
import { AccessAvatar } from '../access/access-row'
import { accessLevel, type Agent, none } from '../access/model'
import { type AgentAccess, useAgentAccess } from '../access/use-agent-access'
import { cardKey } from '../derive'
import type { ConnectorCardModel, ConnectorState } from '../types'

import { type ConnectionsCopy, useConnectionsCopy } from './connections-copy'
import { ConnectionsToolbar } from './connections-filter'
import {
  type ConnectionCardSection,
  type ConnectionsFilterState,
  EMPTY_CONNECTIONS_FILTER,
  groupCardsForMainPage
} from './filter-logic'
import { cardCtaKind, categoryOfCard, type ConnectionCategoryId, type ConnectionInterfaceMode } from './taxonomy'

/** One status dot and label line per local MCP server, as the classic directory draws it. The tone
 *  picks a Portal status token in CSS; the label comes from the connector vocabulary the app drawer
 *  already uses, so both surfaces name a state the same way. */
const STATUS_TONE = {
  available: 'idle',
  broken: 'error',
  connected: 'online',
  connecting: 'waiting',
  expired: 'expired',
  off: 'idle',
  unknown: 'idle'
} satisfies Record<ConnectorState, string>

function AgentCluster({ agents }: { agents: Agent[] }) {
  if (!agents.length) {
    return null
  }
  const names = agents.map(agent => agent.name).join(', ')
  return (
    <span aria-label={names} className="flex shrink-0 -space-x-1.5" role="img" title={names}>
      {agents.slice(0, 5).map(agent => (
        <AccessAvatar agent={agent} key={agent.key} size={22} />
      ))}
    </span>
  )
}

function agentsForCard(access: AgentAccess | undefined, card: ConnectorCardModel) {
  if (!access || !card.ways.hosted?.connected) {
    return []
  }
  const accounts = access.accounts.filter(account => account.connector === card.slug)
  return access.agents.filter(agent =>
    accounts.some(account => accessLevel(agent.accounts[account.id] ?? none) !== 'none')
  )
}

export interface ConnectorAppRowProps {
  agents?: Agent[]
  busy: boolean
  card: ConnectorCardModel
  onCta: (card: ConnectorCardModel) => void
  onOpen: (card: ConnectorCardModel) => void
  onPrefetch?: (card: ConnectorCardModel) => void
}

/** One app line: the 50px mark, a name and one clipped description, then its action. */
export const ConnectorAppRow = memo(function ConnectorAppRow({
  agents,
  busy,
  card,
  onCta,
  onOpen,
  onPrefetch
}: ConnectorAppRowProps) {
  const copy = useConnectionsCopy()
  const { t } = useI18n()
  const kind = cardCtaKind(card)
  const category = categoryOfCard(card)
  const description =
    card.description?.trim() || (category === 'other' ? copy.sections.other : copy.categories[category].subtitle)
  const label = busy ? copy.card.waiting : copy.card[kind]
  // A local MCP server's live state, the one thing the classic card could tell at a glance. Hosted
  // apps keep their account summary in the drawer: their row has no probe behind it.
  const status = card.residency === 'local' ? t.connectorsPage.card.state[card.stateWord] : null
  const reason =
    card.residency === 'local' && card.reason
      ? (card.reason.text ?? t.connectorsPage.card.reason[card.reason.key])
      : undefined

  return (
    <div className="conn-app-row" onMouseEnter={() => onPrefetch?.(card)}>
      <button
        className="conn-app-trigger"
        onClick={() => onOpen(card)}
        onFocus={() => onPrefetch?.(card)}
        type="button"
      >
        <span className="conn-logo-tile">
          <ConnectorLogo
            className="conn-logo-mark"
            connector={{
              iconUrl: card.residency === 'local' ? undefined : connectorIconUrl(card.slug),
              name: card.slug,
              title: card.name
            }}
          />
        </span>
        <span className="conn-app-text">
          <span className="conn-app-head">
            <span className="conn-app-name">{card.name}</span>
            {status === null ? null : (
              <span
                className="conn-app-status"
                data-slot="connection-status"
                data-state={card.state}
                data-tone={STATUS_TONE[card.state]}
                title={reason ?? status}
              >
                <span aria-hidden className="conn-app-status-dot" />
                <span className="conn-app-status-text">{status}</span>
              </span>
            )}
          </span>
          <span className={cn('conn-app-desc', reason !== undefined && 'is-reason')} title={reason}>
            {reason ?? description}
          </span>
        </span>
        {agents && <AgentCluster agents={agents} />}
      </button>
      <Button
        className={cn('conn-cta-btn', kind === 'manage' && 'is-manage')}
        disabled={busy}
        onClick={() => onCta(card)}
        size="sm"
        type="button"
        variant="secondary"
      >
        {label}
      </Button>
    </div>
  )
})

function sectionTitle(section: ConnectionCardSection, copy: ConnectionsCopy): string {
  if (section.id === 'connected') {
    return copy.sections.connected
  }

  if (section.id === 'suggested') {
    return copy.sections.suggested
  }

  return section.id === 'other' ? copy.sections.other : copy.categories[section.id].name
}

function DirectorySkeleton() {
  return (
    <div aria-busy="true" className="conn-sections">
      {[0, 1].map(section => (
        <section className="portal-section conn-section" key={section}>
          <div className="portal-section-head">
            <span className="conn-skeleton-heading" />
          </div>
          <PageCard>
            <div className="conn-grid">
              {[0, 1, 2, 3].map(row => (
                <div className="conn-app-row conn-skeleton-row" key={row}>
                  <span className="conn-skeleton-tile" />
                  <span className="conn-skeleton-lines">
                    <span className="conn-skeleton-line" />
                    <span className="conn-skeleton-line is-short" />
                  </span>
                  <span className="conn-skeleton-cta" />
                </div>
              ))}
            </div>
          </PageCard>
        </section>
      ))}
    </div>
  )
}

function DirectoryEmpty({ filter, onClear }: { filter: ConnectionsFilterState; onClear: () => void }) {
  const copy = useConnectionsCopy()
  const query = filter.query.trim()

  return (
    <PageCard className="conn-empty">
      <p className="conn-empty-title">{copy.filters.noResultsTitle}</p>
      <p className="conn-empty-body">
        {query.length > 0 ? copy.filters.noResultsQuery(query) : copy.filters.noResultsBody}
      </p>
      <button className="conn-chips-clear" onClick={onClear} type="button">
        {copy.filters.clear}
      </button>
    </PageCard>
  )
}

export interface ConnectionsDirectoryRedesignProps {
  addDisabled?: boolean
  busyKey?: null | string
  cards: readonly ConnectorCardModel[]
  filter: ConnectionsFilterState
  hideHeader?: boolean
  hostedFailed?: boolean
  loading?: boolean
  mode: ConnectionInterfaceMode
  notices?: ReactNode
  onAddServer?: () => void
  onCtaClick: (card: ConnectorCardModel) => void
  onFilterChange: (next: ConnectionsFilterState) => void
  onOpenCard: (card: ConnectorCardModel) => void
  onPrefetch?: (card: ConnectorCardModel) => void
  onRetryHosted?: () => void
  onSelectCategory: (category: ConnectionCategoryId) => void
}

/**
 * Figma `1515:11577`: Connected, Suggested, then every category in the mode's
 * order, each a two-column surface of app rows. The page defers the drawer,
 * connect and install flows to its parent through the row callbacks.
 */
export function ConnectionsDirectoryRedesign(props: ConnectionsDirectoryRedesignProps) {
  return window.hermesDesktop?.portalAgentAccess ? <DirectoryWithAccess {...props} /> : <Directory {...props} />
}

function DirectoryWithAccess(props: ConnectionsDirectoryRedesignProps) {
  const access = useAgentAccess('sheet')
  return <Directory {...props} access={access} />
}

function Directory({
  access,
  addDisabled = false,
  busyKey = null,
  cards,
  filter,
  hideHeader = false,
  hostedFailed = false,
  loading = false,
  mode,
  notices,
  onAddServer,
  onCtaClick,
  onFilterChange,
  onOpenCard,
  onPrefetch,
  onRetryHosted,
  onSelectCategory
}: ConnectionsDirectoryRedesignProps & { access?: AgentAccess }) {
  const copy = useConnectionsCopy()
  const deferredQuery = useDeferredValue(filter.query)
  const sections = useMemo(
    () =>
      groupCardsForMainPage(cards, mode, deferredQuery === filter.query ? filter : { ...filter, query: deferredQuery }),
    [cards, mode, filter, deferredQuery]
  )
  const showSkeleton = loading && cards.length === 0
  const addAction =
    onAddServer === undefined ? undefined : (
      <Button className="conn-add-btn" disabled={addDisabled} onClick={onAddServer} type="button" variant="secondary">
        <Codicon aria-hidden name="add" size="0.875rem" />
        <span>{copy.filters.addMcpServer}</span>
      </Button>
    )

  return (
    <div className="conn-page" data-conn-mode={mode}>
      {hideHeader ? null : (
        <header className="conn-header">
          <h1 className="conn-title">{copy.page.title}</h1>
          <p className="conn-subtitle">{copy.page.subtitle}</p>
        </header>
      )}

      {notices ? <div className="conn-notices">{notices}</div> : null}

      {hostedFailed ? (
        <div className="conn-banner conn-banner-error" role="alert">
          <span className="conn-banner-text">
            <strong>{copy.errors.loadTitle}</strong>
            <span>{copy.errors.loadBody}</span>
          </span>
          {onRetryHosted ? (
            <button className="conn-retry" onClick={onRetryHosted} type="button">
              {copy.errors.tryAgain}
            </button>
          ) : null}
        </div>
      ) : null}

      <PageStickyControls>
        <ConnectionsToolbar
          cards={cards}
          extraAction={addAction}
          filter={filter}
          mode={mode}
          onFilterChange={onFilterChange}
          searchPlaceholder={copy.search.placeholder}
        />
      </PageStickyControls>

      {showSkeleton ? (
        <DirectorySkeleton />
      ) : sections.length === 0 ? (
        <DirectoryEmpty filter={filter} onClear={() => onFilterChange(EMPTY_CONNECTIONS_FILTER)} />
      ) : (
        <div className="conn-sections">
          {sections.map(section => {
            const category =
              section.id === 'connected' || section.id === 'suggested' || section.id === 'other' ? null : section.id

            return (
              <PageSection
                action={
                  category !== null ? (
                    <button className="conn-section-link" onClick={() => onSelectCategory(category)} type="button">
                      {copy.sections.seeAll(section.totalCount)}
                    </button>
                  ) : undefined
                }
                className="conn-section"
                key={`${section.kind}:${section.id}`}
                meta={category === null && section.kind === 'category' ? section.totalCount : undefined}
                title={sectionTitle(section, copy)}
              >
                {section.cards.length === 0 ? (
                  // Every app in this category already sits in Connected or
                  // Suggested above; say so instead of leaving a bare heading.
                  <p className="conn-section-note">{copy.sections.shownAbove}</p>
                ) : (
                  <PageCard>
                    <div className="conn-grid">
                      {section.cards.map(card => (
                        <ConnectorAppRow
                          agents={agentsForCard(access, card)}
                          busy={busyKey === card.slug || busyKey === cardKey(card)}
                          card={card}
                          key={cardKey(card)}
                          onCta={onCtaClick}
                          onOpen={onOpenCard}
                          onPrefetch={onPrefetch}
                        />
                      ))}
                    </div>
                  </PageCard>
                )}
              </PageSection>
            )
          })}
        </div>
      )}
    </div>
  )
}
