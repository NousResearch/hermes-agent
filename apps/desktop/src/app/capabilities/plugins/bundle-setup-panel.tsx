import { useState } from 'react'

import { Button } from '@/components/ui/button'
import type { ProfileScope } from '@/hermes'
import { useI18n } from '@/i18n'
import { connectorTitle } from '@/lib/connector-tools'
import type { AgentPluginRow } from '@/store/agent-plugins'

import { Pill } from '../../settings/primitives'
import { connectorSetupRoute } from '../connectors/data/deep-link'
import { useHostedConnectors } from '../connectors/data/queries'

import {
  type BundleNeed,
  bundleNeeds,
  type BundleNeedState,
  declaresNeeds,
  type HostedAppsView,
  openNeeds
} from './bundle-setup'

type Row = Pick<AgentPluginRow, 'connectors' | 'servers'>

const TONE = {
  blocked: 'destructive',
  needsSetup: 'warn',
  needsSignIn: 'warn',
  ready: 'success',
  unknown: 'muted'
} as const satisfies Record<BundleNeedState, 'destructive' | 'muted' | 'success' | 'warn'>

const NO_APPS: HostedAppsView = { phase: 'ready', rows: [] }

/** The setup checklist for one installed plugin. Apps a skill declares read the agent's own account
 *  state (the Connections page's join), so an app connected once is never asked for again. */
export function BundleSetupPanel({ row, scope }: { row: null | Row | undefined; scope: ProfileScope }) {
  if (!row || !declaresNeeds(row)) {
    return null
  }

  const declaresApps = (row.connectors ?? []).some(ref => ref.basis === 'declared')

  return declaresApps ? (
    <WithApps row={row} scope={scope} />
  ) : (
    <BundleSetupList apps={NO_APPS} row={row} scope={scope} />
  )
}

function WithApps({ row, scope }: { row: Row; scope: ProfileScope }) {
  const hosted = useHostedConnectors(scope)

  return <BundleSetupList apps={{ phase: hosted.phase, rows: hosted.rows }} row={row} scope={scope} />
}

export function BundleSetupList({ apps, row, scope }: { apps: HostedAppsView; row: Row; scope: ProfileScope }) {
  const { t } = useI18n()
  const p = t.skills.plugins
  const [deferred, setDeferred] = useState(false)
  const needs = bundleNeeds(row, apps)
  const open = openNeeds(needs)
  const ready = needs.filter(need => need.state === 'ready').length

  if (needs.length === 0) {
    return null
  }

  if (deferred && open.length > 0) {
    return (
      <div className="mt-2">
        <Button data-testid="bundle-setup-resume" onClick={() => setDeferred(false)} size="sm" variant="outline">
          {p.bundleResume(open.length)}
        </Button>
      </div>
    )
  }

  const stateLabel = (need: BundleNeed): string => {
    if (need.kind === 'server' && need.state === 'needsSetup') {
      const server = row.servers?.find(entry => entry.name === need.id)

      return server ? p.serverStates[server.state] : p.bundleNeedUnknown
    }

    return {
      blocked: p.bundleNeedBlocked,
      needsSetup: p.bundleNeedUnknown,
      needsSignIn: p.bundleNeedSignIn,
      ready: p.bundleNeedReady,
      unknown: p.bundleNeedUnknown
    }[need.state]
  }

  return (
    <div
      className="mt-2 flex flex-col gap-1.5 rounded-md border border-(--ui-border-subtle) px-3 py-2"
      data-testid="bundle-setup"
    >
      <div className="flex items-center gap-2 text-[length:var(--conversation-caption-font-size)] font-medium text-foreground">
        <span className="flex-1">{p.bundleSetupTitle(ready, needs.length)}</span>
        {open.length > 0 && (
          <Button data-testid="bundle-setup-later" onClick={() => setDeferred(true)} size="sm" variant="ghost">
            {p.bundleLater}
          </Button>
        )}
      </div>
      <ul className="flex flex-col gap-1">
        {needs.map(need => {
          const title = need.kind === 'app' ? connectorTitle(need.id) : need.id

          return (
            <li
              className="flex items-center gap-2 text-[length:var(--conversation-caption-font-size)]"
              data-state={need.state}
              data-testid={`bundle-need-${need.kind}-${need.id}`}
              key={`${need.kind}:${need.id}`}
            >
              <span className="min-w-0 flex-1 truncate text-(--ui-text-secondary)">{title}</span>
              <Pill tone={TONE[need.state]}>{stateLabel(need)}</Pill>
              {need.kind === 'app' && need.state === 'needsSignIn' && (
                <Button
                  onClick={() => (window.location.hash = connectorSetupRoute(need.id, scope))}
                  size="sm"
                  variant="outline"
                >
                  {p.bundleConnect(title)}
                </Button>
              )}
            </li>
          )
        })}
      </ul>
      {(open.length > 0 || ready === needs.length) && (
        <div className="text-[length:var(--conversation-caption-font-size)] text-(--ui-text-tertiary)">
          {open.length > 0 ? p.bundleSetupPartial : p.bundleSetupDone}
        </div>
      )}
    </div>
  )
}
