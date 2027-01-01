import './connections.css'

import { PageBreadcrumb } from '../../../redesign/page-breadcrumb'
import { PageCard, PageSection } from '../../../redesign/page-section'
import { cardKey } from '../derive'
import type { ConnectorCardModel, HostedPhase } from '../types'

import { useConnectionsCopy } from './connections-copy'
import { ConnectionsLoadError, ConnectorAppRow, DirectoryEmpty, DirectorySkeleton } from './connections-directory'
import { ConnectionsToolbar } from './connections-filter'
import { type ConnectionsFilterState, groupCardsBySubgroup } from './filter-logic'
import { categoryOfCard, type ConnectionCategoryId, type ConnectionInterfaceMode } from './taxonomy'

export interface ConnectionsCategoryDetailProps {
  busyKey?: null | string
  cards: readonly ConnectorCardModel[]
  category: ConnectionCategoryId
  filter: ConnectionsFilterState
  loading?: boolean
  mode: ConnectionInterfaceMode
  offline?: boolean
  onBack: () => void
  onCtaClick: (card: ConnectorCardModel) => void
  onFilterChange: (next: ConnectionsFilterState) => void
  onOpenCard: (card: ConnectorCardModel) => void
  onPrefetch?: (card: ConnectorCardModel) => void
  onRetryHosted?: () => void
  phase: HostedPhase
}

/**
 * Figma `1591:17731`: one category's every app, split into its taxonomy
 * subgroups in display order. The toolbar keeps search and status but hides
 * the category picker, which this page already is.
 */
export function ConnectionsCategoryDetail({
  busyKey = null,
  cards,
  category,
  filter,
  loading = false,
  mode,
  offline = false,
  onBack,
  onCtaClick,
  onFilterChange,
  onOpenCard,
  onPrefetch,
  onRetryHosted,
  phase
}: ConnectionsCategoryDetailProps) {
  const copy = useConnectionsCopy()
  const scopedFilter: ConnectionsFilterState = { ...filter, categories: [] }
  const categoryCards = cards.filter(card => categoryOfCard(card) === category)
  const groups = groupCardsBySubgroup(cards, category, scopedFilter)

  return (
    <div className="conn-page" data-conn-mode={mode} data-owns-header="true">
      <div className="conn-page-head">
        <PageBreadcrumb
          items={[
            { label: copy.page.title, onClick: onBack },
            { label: copy.categories[category].name }
          ]}
          label={copy.page.title}
        />
        <header className="conn-header">
          <h1 className="conn-title">{copy.categories[category].name}</h1>
          <p className="conn-subtitle">
            {copy.categories[category].subtitle}
            <span aria-hidden className="conn-subtitle-divider">
              {' '}
              ·{' '}
            </span>
            {copy.filters.resultCount(categoryCards.length)}
          </p>
        </header>
      </div>

      {phase === 'failed' ? <ConnectionsLoadError offline={offline} onRetryHosted={onRetryHosted} /> : null}

      <ConnectionsToolbar
        cards={categoryCards}
        filter={scopedFilter}
        hideCategoryFilter
        mode={mode}
        onFilterChange={next => onFilterChange({ ...next, categories: [] })}
        searchPlaceholder={copy.filters.searchCategory(copy.categories[category].name)}
      />

      {groups.length === 0 && loading ? (
        <DirectorySkeleton />
      ) : groups.length === 0 ? (
        <DirectoryEmpty filter={scopedFilter} onFilterChange={onFilterChange} phase={phase} />
      ) : (
        <div className="conn-sections">
          {groups.map(group => (
            <PageSection
              className="conn-section"
              key={group.id}
              meta={group.cards.length}
              title={copy.subgroups[group.id]}
            >
              <PageCard>
                <div className="conn-grid">
                  {group.cards.map(card => (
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
            </PageSection>
          ))}
        </div>
      )}
    </div>
  )
}
