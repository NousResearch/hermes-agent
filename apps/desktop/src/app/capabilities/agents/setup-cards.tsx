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

/** What the agent cannot work without, beside the button that adds it. */
export function RequiredItems({ setup }: { setup: Setup }) {
  const copy = useMarketCopy()
  const items = setup.items.filter(item => item.required)
  if (!items.length) {
    return null
  }
  return (
    <section className="market-required">
      <h3>
        {copy.required} <span className="market-quiet">{items.length}</span>
      </h3>
      <ul className="market-rows">
        {items.map(item => (
          <PreviewRow item={item} key={`${item.kind}:${item.name}`}>
            {item.kind === 'env' ? <code dir="ltr">{item.name}</code> : <strong>{itemTitle(item)}</strong>}
            <span className="market-quiet">{copy[item.kind]}</span>
          </PreviewRow>
        ))}
      </ul>
    </section>
  )
}

/** The setup of an added copy: a card for each item, what it requires first. */
export function SetupTasks({ setup, items }: { setup: Setup; items: Setup['items'] }) {
  const labels = useAppPackCopy()
  const { pack } = setup
  const groups = [
    { title: labels.requiredSetup, rows: items.filter(item => item.required) },
    { title: labels.optionalSetup, rows: items.filter(item => !item.required) }
  ]
  return groups.map(
    ({ title, rows }) =>
      rows.length > 0 && (
        <section className="market-text app-pack" data-required={rows[0].required || undefined} key={title}>
          <h3>
            {title} <span className="market-quiet">{pack.progress(rows)}</span>
          </h3>
          <ul className="market-setup-list">{rows.map(pack.card)}</ul>
        </section>
      )
  )
}

const byName = (item: AppPackDependency) => ({
  key: item.name,
  label: itemTitle(item),
  hint: item.description || undefined
})

/** The optional plugins, connectors, servers and keys, before the agent is added. */
export function OptionalSetup({ setup }: { setup: Setup }) {
  const copy = useMarketCopy()
  const labels = useAppPackCopy()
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
    const items = setup.items.filter(item => item.kind === kind && !item.required)
    return (
      items.length > 0 && (
        <SectionCard info={info} key={kind} title={title} value={items.length}>
          {preview(kind, items)}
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

export function Routines({ recipe, installed, setup, busy, setBusy }: RoutinesProps) {
  const copy = useMarketCopy()
  const words = useScheduleWords()
  const { routines } = recipe
  if (!routines.length) {
    return null
  }
  const owner = installed && setup.owner
  if (owner) {
    return (
      <section className="market-text app-pack">
        <h3>{copy.scheduled}</h3>
        <MarketRoutines
          busy={busy}
          key={JSON.stringify([owner.connectionId, owner.profile])}
          onBusyChange={setBusy}
          owner={owner}
          routines={routines}
        />
      </section>
    )
  }
  return (
    <SectionCard title={copy.scheduled} value={routines.length}>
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
    </SectionCard>
  )
}
