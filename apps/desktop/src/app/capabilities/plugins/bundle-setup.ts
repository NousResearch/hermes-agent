import type { AgentPluginRow } from '@/store/agent-plugins'

import type { HostedConnectorInput, HostedPhase } from '../connectors/types'

/** Where one thing a plugin needs stands for the agent the page is scoped to. */
export type BundleNeedState = 'blocked' | 'needsSetup' | 'needsSignIn' | 'ready' | 'unknown'

export interface BundleNeed {
  /** `app`: a connected app a skill declares; `server`: an app-backed MCP server the package ships. */
  kind: 'app' | 'server'
  /** App slug or server name. */
  id: string
  state: BundleNeedState
}

/** What the hosted-app read knows for this agent (the Connections page's own join). */
export interface HostedAppsView {
  phase: HostedPhase
  rows: readonly Pick<HostedConnectorInput, 'connected' | 'enabled' | 'orgLocked' | 'slug'>[]
}

function appState(slug: string, apps: HostedAppsView): BundleNeedState {
  // Without a Nous sign-in (connected apps unavailable) there are no app accounts at
  // all: each app still needs one, and Connections is where that sign-in starts.
  if (apps.phase === 'signedOut' || apps.phase === 'unavailable') {
    return 'needsSignIn'
  }

  // A read that has not answered (or failed) never claims an app is missing or connected.
  if (apps.phase !== 'ready') {
    return 'unknown'
  }

  const row = apps.rows.find(entry => entry.slug === slug)

  if (row?.orgLocked) {
    return 'blocked'
  }

  if (row?.connected) {
    return row.enabled ? 'ready' : 'blocked'
  }

  return 'needsSignIn'
}

/**
 * The connected apps and app-backed servers one installed plugin needs, each with its own state, so a
 * user finishes only the setups still open. An app counts only when a skill DECLARES it
 * (`requires_tools` / `fallback_for_tools`); an app the package merely mentions is not a requirement.
 * Account state is the agent's existing one: an app already connected is never asked for again.
 */
export function bundleNeeds(row: Pick<AgentPluginRow, 'connectors' | 'servers'>, apps: HostedAppsView): BundleNeed[] {
  const declared = (row.connectors ?? []).filter(ref => ref.basis === 'declared')

  return [
    ...declared.map(ref => ({ id: ref.slug, kind: 'app' as const, state: appState(ref.slug, apps) })),
    ...(row.servers ?? []).map(server => ({
      id: server.name,
      kind: 'server' as const,
      state: server.state === 'connected' ? ('ready' as const) : ('needsSetup' as const)
    }))
  ]
}

/** Whether the plugin declares anything that needs an account or an app before all of it works. */
export const declaresNeeds = (row: Pick<AgentPluginRow, 'connectors' | 'servers'>): boolean =>
  (row.connectors ?? []).some(ref => ref.basis === 'declared') || (row.servers?.length ?? 0) > 0

/** Setups the user can still finish (sign-in or app setup), excluding what policy blocks. */
export const openNeeds = (needs: readonly BundleNeed[]): BundleNeed[] =>
  needs.filter(need => need.state === 'needsSignIn' || need.state === 'needsSetup')
