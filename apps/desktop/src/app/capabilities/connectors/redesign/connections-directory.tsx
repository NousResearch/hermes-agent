import './connections.css'

import { memo, type ReactNode, useDeferredValue, useMemo } from 'react'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { ConnectorLogo } from '@/components/ui/connector-logo'
import { useI18n } from '@/i18n'
import { connectorIconUrl } from '@/lib/connector-tools'
import { cn } from '@/lib/utils'
import { openFreeTierSignIn } from '@/store/free-tier-sign-in'

import { PageStickyControls } from '../../../page-search-shell'
import { PageCard, PageSection } from '../../../redesign/page-section'
import { cardKey } from '../derive'
import type { ConnectorCardModel, ConnectorState, HostedPhase } from '../types'

import { type ConnectionsCopy, useConnectionsCopy } from './connections-copy'
import { ConnectionsToolbar } from './connections-filter'
import {
  type ConnectionCardSection,
  type ConnectionsFilterState,
  EMPTY_CONNECTIONS_FILTER,
  groupCardsForMainPage,
  isConnectionsFilterActive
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

export interface ConnectorAppRowProps {
  busy: boolean
  card: ConnectorCardModel
  onCta: (card: ConnectorCardModel) => void
  onOpen: (card: ConnectorCardModel) => void
  onPrefetch?: (card: ConnectorCardModel) => void
}

/** One app line: the 50px mark, a name and one clipped description, then its action. */
export const ConnectorAppRow = memo(function ConnectorAppRow({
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

export function DirectorySkeleton() {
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

type ConnectionsLoadErrorProps = Pick<ConnectionsDirectoryRedesignProps, 'offline' | 'onRetryHosted'>

/** Apps could not be read: what happened, and the retry. Rows that did arrive stay below it. */
export function ConnectionsLoadError({ offline = false, onRetryHosted }: ConnectionsLoadErrorProps) {
  const copy = useConnectionsCopy()

  return (
    <div className="conn-banner conn-banner-error" role="alert">
      <span className="conn-banner-text">
        <strong>{offline ? copy.empty.offlineTitle : copy.errors.loadTitle}</strong>
        <span>{offline ? copy.empty.offlineBody : copy.errors.loadBody}</span>
      </span>
      {onRetryHosted ? (
        <button className="conn-retry" onClick={onRetryHosted} type="button">
          {copy.errors.tryAgain}
        </button>
      ) : null}
    </div>
  )
}

type DirectoryEmptyProps = Pick<
  ConnectionsDirectoryRedesignProps,
  'addDisabled' | 'filter' | 'onAddServer' | 'onFilterChange' | 'phase'
>

/** No rows: the filters are the reason only when one is set, else what the catalog itself answered. */
export function DirectoryEmpty({ addDisabled, filter, onAddServer, onFilterChange, phase }: DirectoryEmptyProps) {
  const copy = useConnectionsCopy()

  // ConnectionsLoadError above says it. A search over half a list has not missed anything yet.
  if (phase === 'failed') {
    return null
  }

  if (!isConnectionsFilterActive(filter)) {
    if (phase === 'signedOut') {
      return (
        <PageCard className="conn-empty">
          <p className="conn-empty-title">{copy.empty.signedOutTitle}</p>
          <p className="conn-empty-body">{copy.empty.signedOutBody}</p>
          <Button onClick={() => openFreeTierSignIn()} type="button" variant="secondary">
            {copy.empty.signIn}
          </Button>
        </PageCard>
      )
    }

    return (
      <PageCard className="conn-empty">
        <p className="conn-empty-title">{copy.page.emptyTitle}</p>
        {onAddServer ? (
          <>
            <p className="conn-empty-body">{copy.empty.addBody}</p>
            <Button disabled={addDisabled} onClick={onAddServer} type="button" variant="secondary">
              {copy.filters.addMcpServer}
            </Button>
          </>
        ) : null}
      </PageCard>
    )
  }

  const query = filter.query.trim()

  return (
    <PageCard className="conn-empty">
      <p className="conn-empty-title">{copy.filters.noResultsTitle}</p>
      <p className="conn-empty-body">
        {query.length > 0 ? copy.filters.noResultsQuery(query) : copy.filters.noResultsBody}
      </p>
      <button className="conn-chips-clear" onClick={() => onFilterChange(EMPTY_CONNECTIONS_FILTER)} type="button">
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
  loading?: boolean
  /** No account app has arrived yet, so rows on the page come from elsewhere. */
  loadingApps?: boolean
  mode: ConnectionInterfaceMode
  notices?: ReactNode
  offline?: boolean
  onAddServer?: () => void
  onCtaClick: (card: ConnectorCardModel) => void
  onFilterChange: (next: ConnectionsFilterState) => void
  onOpenCard: (card: ConnectorCardModel) => void
  onPrefetch?: (card: ConnectorCardModel) => void
  onRetryHosted?: () => void
  onSelectCategory: (category: ConnectionCategoryId) => void
  phase: HostedPhase
}

/**
 * Figma `1515:11577`: Connected, Suggested, then every category in the mode's
 * order, each a two-column surface of app rows. The page defers the drawer,
 * connect and install flows to its parent through the row callbacks.
 */
export function ConnectionsDirectoryRedesign({
  addDisabled = false,
  busyKey = null,
  cards,
  filter,
  hideHeader = false,
  loading = false,
  loadingApps = false,
  mode,
  notices,
  offline = false,
  onAddServer,
  onCtaClick,
  onFilterChange,
  onOpenCard,
  onPrefetch,
  onRetryHosted,
  onSelectCategory,
  phase
}: ConnectionsDirectoryRedesignProps) {
  const copy = useConnectionsCopy()
  const { categories, status } = filter
  const query = useDeferredValue(filter.query)
  const resultFilter = useMemo(() => ({ categories, query, status }), [categories, query, status])
  const sections = useMemo(() => groupCardsForMainPage(cards, mode, resultFilter), [cards, mode, resultFilter])
  const showSkeleton = loading && sections.length === 0
  // The signed-out empty state carries the note's sign-in itself.
  const emptyAsksSignIn =
    phase === 'signedOut' && !showSkeleton && sections.length === 0 && !isConnectionsFilterActive(resultFilter)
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

      {notices && !emptyAsksSignIn ? <div className="conn-notices">{notices}</div> : null}

      {phase === 'failed' ? <ConnectionsLoadError offline={offline} onRetryHosted={onRetryHosted} /> : null}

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
        <DirectoryEmpty
          addDisabled={addDisabled}
          filter={resultFilter}
          onAddServer={onAddServer}
          onFilterChange={onFilterChange}
          phase={phase}
        />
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
          {loadingApps ? <DirectorySkeleton /> : null}
        </div>
      )}
    </div>
  )
}
