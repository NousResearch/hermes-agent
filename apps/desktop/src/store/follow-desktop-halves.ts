import { LOCAL_CONNECTION_ID } from '@hermes/shared'

import { $pluginRecords, enablePackageDesktopHalf, hasUndecidedPackageDesktopHalves } from '@/contrib/plugins-store'
import { translateNow } from '@/i18n'
import type { AgentPluginRow, GatewayRequest } from '@/store/agent-plugins'
import { notify } from '@/store/notifications'
import { $activeGatewayProfile, normalizeProfileKey } from '@/store/profile'
import { $connection } from '@/store/session'

type FollowableRow = Pick<AgentPluginRow, 'has_desktop_half' | 'installed_sha' | 'installed_source' | 'key' | 'name'> &
  Partial<Pick<AgentPluginRow, 'status'>>

/** Failures already told, so an unreachable repository is not announced on every reconnect. */
const told = new Set<string>()

function parseOwnerKey(ownerKey: string): [string, string] {
  if (!ownerKey.startsWith('[')) {
    return ['', '']
  }

  try {
    const parsed = JSON.parse(ownerKey) as unknown

    return Array.isArray(parsed) && typeof parsed[0] === 'string' && typeof parsed[1] === 'string'
      ? [parsed[0], parsed[1]]
      : ['', '']
  } catch {
    return ['', '']
  }
}

/** True when `(ownerKey, profile)` names the agent this window is currently attached to. */
export function isActiveWindowAgentScope(ownerKey: string | undefined, profile: null | string): boolean {
  const connection = $connection.get()
  const activeConnectionId =
    connection?.mode === 'remote' && connection.connectionId ? connection.connectionId : LOCAL_CONNECTION_ID
  const activeProfile = normalizeProfileKey($activeGatewayProfile.get())

  if (ownerKey) {
    const [connectionId, owner] = parseOwnerKey(ownerKey)

    return Boolean(connectionId) && connectionId === activeConnectionId && normalizeProfileKey(owner) === activeProfile
  }

  return profile === null || normalizeProfileKey(profile) === activeProfile
}

/** Which agent on which other machine a plugin list is asked of; null for this computer, or when the request
 *  names no agent (one connection serves several, and answers such a request for its own). Ask before sending:
 *  the window may be on another machine by the time the answer is here. */
export function followerFor(ownerKey: string | undefined, profile: null | string): null | string {
  if (ownerKey) {
    // `useSettingsGatewayRequest` writes [connection, profile]; any other key names nobody here.
    const [connectionId, owner] = parseOwnerKey(ownerKey)

    return connectionId && connectionId !== LOCAL_CONNECTION_ID
      ? JSON.stringify([connectionId, normalizeProfileKey(owner)])
      : null
  }

  const connection = $connection.get()

  return profile && connection?.mode === 'remote'
    ? JSON.stringify([connection.connectionId ?? '', normalizeProfileKey(profile)])
    : null
}

/** Electron's door; absent in a browser tab, an older app and tests without a window. */
const bridge = () => (typeof window === 'undefined' ? undefined : window.hermesDesktop?.followDesktopHalf)

/** True when this window can follow anything: native Desktop, with at least one plugin page of a package. */
export const canFollowDesktopHalves = () =>
  Boolean(bridge()) && Object.values($pluginRecords.get()).some(record => record.packageName)

/** Turn on undecided desktop halves whose agent half is already enabled in the active profile
 *  (CLI `hermes plugins enable`, `config.yaml` `plugins.enabled`, or another Webapp browser origin).
 *  Leaves disabled agent packages inert (`GHSA-mcfc-hp25-cjv7`), preserves explicit user opt-outs
 *  (`keepUserChoice`), and leaves author-opt-in halves (`plugin.defaultEnabled === false`) off. */
export async function syncEnabledDesktopHalves(rows: readonly FollowableRow[]): Promise<void> {
  if (!hasUndecidedPackageDesktopHalves()) {
    return
  }

  const seen = new Set<string>()

  for (const row of rows) {
    if (row.status !== 'enabled' || row.has_desktop_half === false) {
      continue
    }

    for (const candidate of [row.key, row.name]) {
      if (candidate && !seen.has(candidate)) {
        seen.add(candidate)
        await enablePackageDesktopHalf(candidate, { keepUserChoice: true, respectPluginDefault: true })
      }
    }
  }
}

/** Ask the window's own agent, by name, which commits its plugins are at (and which unified packages
 *  are enabled), then follow commits and activate undecided desktop halves of enabled packages. */
export async function checkDesktopHalves(request: GatewayRequest): Promise<void> {
  const profile = normalizeProfileKey($activeGatewayProfile.get())
  const follower = canFollowDesktopHalves() ? followerFor(undefined, profile) : null
  const syncEnabled = hasUndecidedPackageDesktopHalves()

  if (!follower && !syncEnabled) {
    return
  }

  const result = await request<{ plugins?: AgentPluginRow[] }>('plugins.manage', { action: 'list', profile })
  const rows = result?.plugins ?? []

  if (follower) {
    await followDesktopHalves(rows, follower)
  }

  if (syncEnabled || hasUndecidedPackageDesktopHalves()) {
    await syncEnabledDesktopHalves(rows)
  }
}

/** Move the pages this app already has to the commits `rows` report, then reload the ones that changed.
 *  Electron decides whether a page follows this agent at all (`electron/desktop-plugin-follow.ts`). */
export async function followDesktopHalves(rows: readonly FollowableRow[], follower: null | string): Promise<void> {
  const follow = bridge()

  if (!follow || !follower) {
    return
  }

  const packages = new Set(Object.values($pluginRecords.get()).flatMap(record => record.packageName ?? []))
  let updated = false

  for (const row of rows) {
    const name = [row.key, row.name].find(id => id && packages.has(id))
    const { installed_sha: sha, installed_source: source } = row

    if (!name || !row.has_desktop_half || !sha || !source) {
      continue
    }

    const result = await follow({ package: name, source, sha, follower }).catch(error => ({
      status: 'failed' as const,
      error: error instanceof Error ? error.message : String(error)
    }))

    updated ||= result.status === 'updated'

    if (result.status === 'failed' && !told.has(`${name}@${sha}`)) {
      told.add(`${name}@${sha}`)
      notify({
        kind: 'warning',
        message: translateNow('skills.plugins.updateDesktopHalfFailed', row.name, result.error ?? '')
      })
    }
  }

  if (updated) {
    // Loaded on use: the loader's module graph is the app's plugin host, not this list's.
    const { discoverRuntimePlugins } = await import('@/contrib/runtime-loader')

    await discoverRuntimePlugins()
  }
}
