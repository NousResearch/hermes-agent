import type { DataUseFact, RouteDataUse } from '@hermes/shared'
import { useEffect, useState } from 'react'

import { DocsLink } from '@/components/onboarding/flow'
import { useI18n } from '@/i18n'
import { readPrivacyDataUse, type SharedMetricsRequester } from '@/store/shared-metrics'

import { ListRow } from './primitives'
import { SettingsCard } from './settings-card'

type DataUseCopy = ReturnType<typeof useI18n>['t']['sharedMetrics']['dataUse']

function factText(fact: DataUseFact, copy: DataUseCopy): string {
  switch (fact.state) {
    case 'not_by_default':
      return copy.notByDefault
    case 'trains':
      return copy.trains
    case 'depends':
      return copy.depends
    case 'days':
      return typeof fact.days === 'number' ? copy.days(fact.days) : copy.unknown
    default:
      return copy.unknown
  }
}

function FactRow({ copy, fact, label }: { copy: DataUseCopy; fact: DataUseFact; label: string }) {
  return (
    <ListRow
      action={
        <span className="text-sm text-muted-foreground" data-fact-state={fact.state}>
          {factText(fact, copy)}
        </span>
      }
      below={fact.source ? <DocsLink href={fact.source}>{copy.source}</DocsLink> : undefined}
      title={label}
    />
  )
}

function RouteRows({ copy, route }: { copy: DataUseCopy; route: RouteDataUse }) {
  return (
    <div data-route-verified={route.verified} data-slot="provider-data-use-route">
      <ListRow
        below={route.controls_url ? <DocsLink href={route.controls_url}>{copy.controls}</DocsLink> : undefined}
        description={route.verified ? undefined : copy.unverified}
        title={[route.provider, route.model].filter(Boolean).join(' · ')}
      />
      <FactRow copy={copy} fact={route.training} label={copy.training} />
      <FactRow copy={copy} fact={route.retention} label={copy.retention} />
      {route.warning && (
        <p className="whitespace-pre-wrap py-2 text-xs text-warning" data-slot="provider-data-use-warning" role="note">
          {route.warning}
        </p>
      )}
    </div>
  )
}

/**
 * Settings › Privacy, under the usage-stats switch: what Hermes shares (never
 * chats or files) apart from what each configured route's vendor documents.
 * Read once per owner; the usage-stats switch never re-reads it, because
 * that answer does not change any vendor's policy.
 */
export function ProviderDataUse({ request }: { request: SharedMetricsRequester }) {
  const { t } = useI18n()
  const copy = t.sharedMetrics.dataUse
  const [routes, setRoutes] = useState<RouteDataUse[] | null>(null)

  useEffect(() => {
    let cancelled = false

    void readPrivacyDataUse(request).then(next => {
      if (!cancelled) {
        setRoutes(next)
      }
    })

    return () => {
      cancelled = true
    }
  }, [request])

  // An older backend without the read: nothing to show, and nothing guessed.
  if (routes === null) {
    return null
  }

  return (
    <SettingsCard classicClassName="grid gap-1" id="setting-provider-data-use">
      <ListRow description={copy.intro} title={copy.title} />
      <ListRow action={<span className="text-sm text-muted-foreground">{copy.chatsValue}</span>} title={copy.chats} />
      {routes.length === 0 ? (
        <ListRow title={copy.noRoute} />
      ) : (
        routes.map(route => <RouteRows copy={copy} key={`${route.provider}|${route.model}`} route={route} />)
      )}
    </SettingsCard>
  )
}
