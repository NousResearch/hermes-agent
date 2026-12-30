import type { ReactNode } from 'react'

import type { CatalogProfile } from '@/api/profiles'

import type { AppPackDependency } from './app-pack'
import { useAppPackCopy } from './app-pack-copy'
import type { AgentRecipe } from './catalog'
import { useMarketCopy } from './market-copy'
import { MarketRoutines } from './market-routines'
import type { useMarketSetup } from './market-setup'
import { McpDisclosure } from './mcp-disclosure'
import { itemTitle, PluginIdentity } from './plugin-identity'
import { scheduleLabel, useScheduleWords } from './schedule-label'
import { ChipList, SectionCard } from './section-card'

type Setup = ReturnType<typeof useMarketSetup>

/** Why an item cannot be used, known before the agent is added. */
function Unavailable({ item }: { item: AppPackDependency }) {
  const pack = useAppPackCopy()
  if (item.status !== 'recalled' && item.status !== 'blocked') {
    return item.knownIssues?.map(issue => <p key={issue}>{issue}</p>)
  }
  return (
    <p className={item.status === 'recalled' ? 'text-destructive' : undefined}>
      {[pack[item.status], item.removedReason].filter(Boolean).join(' · ')}
    </p>
  )
}

/** One item before it can be set up: what it is, and for a server what it does. */
function PreviewRow({ item, children }: { item: AppPackDependency; children: ReactNode }) {
  const copy = useMarketCopy()
  return (
    <li>
      {children}
      {item.server?.enabled === false && <span className="market-quiet">{copy.offUntil}</span>}
      {item.server && <McpDisclosure server={item.server} />}
      <Unavailable item={item} />
    </li>
  )
}

/** What the agent cannot work without, beside the button that adds it or starts its chat. */
export function RequiredItems({ setup }: { setup: Setup }) {
  const copy = useMarketCopy()
  const { managed, pack } = setup
  const items = pack.items.filter(item => item.required)
  if (!items.length) {
    return null
  }
  return (
    <section className="market-required">
      <h3>
        {copy.required} <span className="market-quiet">{pack.progress(items) ?? items.length}</span>
      </h3>
      <ul className={managed ? 'app-pack' : 'market-rows'}>
        {items.map(item => {
          const name = item.kind === 'env' ? <code dir="ltr">{item.name}</code> : <strong>{itemTitle(item)}</strong>
          const lead = (
            <>
              {name}
              <span className="market-quiet">{copy[item.kind]}</span>
            </>
          )
          return managed ? (
            pack.row(item, lead)
          ) : (
            <PreviewRow item={item} key={`${item.kind}:${item.name}`}>
              {lead}
            </PreviewRow>
          )
        })}
      </ul>
    </section>
  )
}

const byName = (item: AppPackDependency) => ({
  key: item.name,
  label: itemTitle(item),
  hint: item.description || undefined
})

/** The optional plugins, connectors, servers and keys. An added copy sets them up here. */
export function OptionalSetup({ setup }: { setup: Setup }) {
  const copy = useMarketCopy()
  const labels = useAppPackCopy()
  const { managed, pack } = setup
  const cards = [
    { kind: 'plugin', title: copy.optionalPlugins, info: copy.about.plugins },
    { kind: 'connector', title: copy.connectors, info: undefined },
    { kind: 'mcp', title: copy.servers, info: undefined },
    { kind: 'env', title: copy.optionalKeys, info: undefined }
  ] as const

  function preview(kind: AppPackDependency['kind'], items: readonly AppPackDependency[]) {
    if (kind === 'connector' || kind === 'env') {
      return <ChipList items={items.map(byName)} />
    }
    return (
      <>
        {kind === 'plugin' && (
          <p>
            {labels.preview} {labels.charges}
          </p>
        )}
        <ul className="market-rows" data-kind={kind}>
          {items.map(item => (
            <PreviewRow item={item} key={`${item.name}:${item.ref}`}>
              {kind === 'plugin' ? (
                <PluginIdentity hint={item.description} item={item} />
              ) : (
                <>
                  <strong>{itemTitle(item)}</strong>
                  {item.description && <p>{item.description}</p>}
                </>
              )}
            </PreviewRow>
          ))}
        </ul>
      </>
    )
  }

  return cards.map(({ kind, title, info }) => {
    const items = pack.items.filter(item => item.kind === kind && !item.required)
    return (
      items.length > 0 && (
        <SectionCard
          defaultOpen={managed}
          info={info}
          key={kind}
          title={title}
          value={pack.progress(items) ?? items.length}
        >
          {managed ? (
            <ul className="app-pack">
              {items.map(item =>
                pack.row(item, kind === 'plugin' ? <PluginIdentity item={item} /> : <strong>{itemTitle(item)}</strong>)
              )}
            </ul>
          ) : (
            preview(kind, items)
          )}
        </SectionCard>
      )
    )
  })
}

interface RoutinesProps {
  recipe: AgentRecipe
  installed?: CatalogProfile
  setup: Setup
  busy: boolean
  setBusy: (busy: boolean) => void
}

export function RoutinesCard({ recipe, installed, setup, busy, setBusy }: RoutinesProps) {
  const copy = useMarketCopy()
  const words = useScheduleWords()
  const { routines } = recipe
  if (!routines.length) {
    return null
  }
  const owner = installed && setup.owner
  return (
    <SectionCard defaultOpen={Boolean(owner)} title={copy.scheduled} value={routines.length}>
      {owner ? (
        <MarketRoutines
          busy={busy}
          key={JSON.stringify([owner.connectionId, owner.profile])}
          onBusyChange={setBusy}
          owner={owner}
          routines={routines}
        />
      ) : (
        <ul className="market-rows">
          {routines.map(job => (
            <li key={job.id}>
              <strong>{job.name}</strong>
              <span className="market-type">{copy.paused}</span>
              <p>{scheduleLabel(job.schedule, words)}</p>
              {job.description && <p>{job.description}</p>}
            </li>
          ))}
        </ul>
      )}
    </SectionCard>
  )
}
