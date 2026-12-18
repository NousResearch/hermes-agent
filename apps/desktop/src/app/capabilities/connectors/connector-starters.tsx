import type { ProfileScope } from '@/hermes'

import { type CatalogStarters, CatalogStarterSection, type StarterReadiness } from '../catalog/catalog-starters'
import { curatedConnectorStarters } from '../catalog/curated-starters'
import { stageStarterDraft, starterAgentFor } from '../catalog/stage-starter'

import type { ConnectorCardModel, ConnectorState } from './types'

/** What a connector's state means for a drafted ask. An app turned off (by the user or their
 *  organisation) is blocked: the section says so before anything is staged, and choosing a starter
 *  still only drafts it. Nothing here connects, signs in or turns the app back on. */
const READINESS = {
  available: 'needsConnect',
  broken: 'needsConnect',
  connected: 'ready',
  connecting: 'checking',
  expired: 'needsConnect',
  off: 'blocked',
  unknown: 'checking'
} satisfies Record<ConnectorState, StarterReadiness>

export function connectorStarters(card: ConnectorCardModel, profile: ProfileScope): CatalogStarters {
  const readiness = READINESS[card.state]

  return {
    prompts: curatedConnectorStarters(card.slug),
    readiness,
    onChoose: prompt =>
      void stageStarterDraft(
        starterAgentFor(profile),
        prompt,
        readiness === 'blocked' ? { name: card.name } : undefined
      )
  }
}

export function ConnectorStarters({
  card,
  className = 'border-t border-(--ui-stroke-tertiary) px-5 py-3',
  profile
}: {
  card: ConnectorCardModel
  className?: string
  profile: ProfileScope
}) {
  const starters = connectorStarters(card, profile)

  if (!starters.prompts.length) {
    return null
  }

  return (
    <div className={className} data-connector-starters="">
      <CatalogStarterSection name={card.name} starters={starters} />
    </div>
  )
}
