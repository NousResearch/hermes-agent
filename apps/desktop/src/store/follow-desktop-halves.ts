import { LOCAL_CONNECTION_ID } from '@hermes/shared'

import { $pluginRecords } from '@/contrib/plugins-store'
import { translateNow } from '@/i18n'
import type { AgentPluginRow, GatewayRequest } from '@/store/agent-plugins'
import { notify } from '@/store/notifications'
import { $activeGatewayProfile, normalizeProfileKey } from '@/store/profile'
import { $connection } from '@/store/session'

type FollowableRow = Pick<
  AgentPluginRow,
  'has_desktop_half' | 'installed_sha' | 'installed_source' | 'key' | 'name'
>

/** Failures already told, so an unreachable repository is not announced on every reconnect. */
const told = new Set<string>()

/** Which agent on which other machine a plugin list is asked of; null for this computer, or when the request
 *  names no agent (one connection serves several, and answers such a request for its own). Ask before sending:
 *  the window may be on another machine by the time the answer is here. */
export function followerFor(ownerKey: string | undefined, profile: null | string): null | string {
  if (ownerKey) {
    // `useSettingsGatewayRequest` writes [connection, profile]; any other key names nobody here.
    const [connectionId, owner] = ownerKey.startsWith('[') ? (JSON.parse(ownerKey) as [string, string]) : ['', '']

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
  Boolean(bridge()) &&
  Object.values($pluginRecords.get()).some(record => record.packageName)

/** Ask the window's own agent, by name, which commits its plugins are at, and follow them. */
export async function checkDesktopHalves(request: GatewayRequest): Promise<void> {
  const profile = normalizeProfileKey($activeGatewayProfile.get())
  const follower = canFollowDesktopHalves() ? followerFor(undefined, profile) : null

  if (follower) {
    const result = await request<{ plugins?: AgentPluginRow[] }>('plugins.manage', { action: 'list', profile })

    await followDesktopHalves(result?.plugins ?? [], follower)
  }
}

/** Move the pages this app already has to the commits `rows` report, then reload the ones that changed.
 *  Electron decides whether a page follows this agent at all (`electron/desktop-plugin-follow.ts`). */
export async function followDesktopHalves(
  rows: readonly FollowableRow[],
  follower: null | string
): Promise<void> {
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
