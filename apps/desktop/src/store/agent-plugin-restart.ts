import { atom } from 'nanostores'

import { ambientOwnerConnectionId, getApiRequestProfile, type ProfileScope } from '@/api/client'
import { dismissNotification } from '@/store/notifications'
import { $gatewayState } from '@/store/session'

/**
 * Backend plugins waiting on a gateway restart. A `plugins.manage` toggle that answers
 * `restart_required: true` marks its `(ownerKey, profile, key)` here; toggling off, uninstalling, a list that
 * no longer shows it enabled, or a confirmed restart of the gateway it reached clears it, and so does tearing
 * the gateway connection down. Each entry's warning toast shares its id, so clearing the entry dismisses it.
 */

/** The gateway a pending restart belongs to: its registry connection (`''` when only the legacy primary resolver
 *  knows it) and the profile it serves. */
export interface AgentPluginGatewayOwner {
  connection: string
  profile: string
}

export interface AgentPluginPendingRestart {
  key: string
  profile: null | string
  ownerKey?: string
  /** Resolved when the toggle ran, so a later restart clears it only if it restarted that gateway. */
  owner: AgentPluginGatewayOwner
  missingDependencies?: string[]
  missingIn?: ('gateway' | 'backend')[]
}

/** Enabled plugins whose toggle reported `restart_required: true`, keyed by `(ownerKey, profile, key)`. */
export const $agentPluginsPendingRestart = atom<ReadonlyMap<string, AgentPluginPendingRestart>>(new Map())

export function agentPluginRestartScopeKey(key: string, profile?: null | string, ownerKey?: string): string {
  return JSON.stringify([ownerKey ?? '', profile ?? null, key])
}

/** Stable notification id for a plugin's restart-required warning toast so toggle-off or restart dismisses it. */
export function agentPluginRestartNotificationId(key: string, profile?: null | string, ownerKey?: string): string {
  return `plugin-restart:${agentPluginRestartScopeKey(key, profile, ownerKey)}`
}

export function isAgentPluginRestartRequired(
  pending: ReadonlyMap<string, AgentPluginPendingRestart>,
  key: string | undefined,
  profile?: null | string,
  ownerKey?: string
): boolean {
  return Boolean(key && pending.has(agentPluginRestartScopeKey(key, profile, ownerKey)))
}

export function pendingRestartKeysInScope(
  pending: ReadonlyMap<string, AgentPluginPendingRestart>,
  profile?: null | string,
  ownerKey?: string
): string[] {
  const scope = profile ?? null
  const keys: string[] = []

  for (const entry of pending.values()) {
    if (entry.ownerKey === ownerKey && entry.profile === scope) {
      keys.push(entry.key)
    }
  }

  return keys
}

/** Bumped by every global clear: a toggle reply that lands after one belongs to a gateway this window has left. */
let teardowns = 0

/** What a toggle knew when it was sent: the gateway it reached and the teardowns before it. */
export interface AgentPluginToggleDispatch {
  owner: AgentPluginGatewayOwner
  teardowns: number
}

/** Take this before sending a `plugins.manage` toggle; `markAgentPluginPendingRestart` needs it. */
export function agentPluginToggleDispatch(
  ownerKey: string | undefined,
  profile: null | string
): AgentPluginToggleDispatch {
  return { owner: pluginRequestOwner(ownerKey, profile), teardowns }
}

/** Mark a toggled plugin pending restart for the gateway its toggle reached. Returns false, marking nothing,
 *  when the gateway connection was torn down after the toggle was sent. */
export function markAgentPluginPendingRestart(
  entry: Omit<AgentPluginPendingRestart, 'owner'>,
  sent: AgentPluginToggleDispatch
): boolean {
  if (sent.teardowns !== teardowns) {
    return false
  }

  const next = new Map($agentPluginsPendingRestart.get())
  next.set(agentPluginRestartScopeKey(entry.key, entry.profile, entry.ownerKey), { ...entry, owner: sent.owner })
  $agentPluginsPendingRestart.set(next)

  return true
}

/** Settle a toggle reply: mark the plugin pending when `pending` (it was turned on and the backend could not
 *  load it live) and the connection survived; otherwise clear it, since a disable reply also says
 *  `restart_required` and must not leave an enable-restart badge behind. */
export function settleAgentPluginToggleRestart(
  entry: Omit<AgentPluginPendingRestart, 'owner'>,
  pending: boolean,
  sent: AgentPluginToggleDispatch
): void {
  if (!(pending && markAgentPluginPendingRestart(entry, sent))) {
    clearAgentPluginPendingRestart(entry.key, entry.profile, entry.ownerKey)
  }
}

/** Drop one plugin's pending restart and its warning toast: toggled off, hot-reloaded or uninstalled. */
export function clearAgentPluginPendingRestart(key: string, profile: null | string, ownerKey?: string): void {
  const current = $agentPluginsPendingRestart.get()
  const id = agentPluginRestartScopeKey(key, profile, ownerKey)

  dismissNotification(agentPluginRestartNotificationId(key, profile, ownerKey))

  if (current.has(id)) {
    const next = new Map(current)
    next.delete(id)
    $agentPluginsPendingRestart.set(next)
  }
}

function dropPendingRestarts(matches: (entry: AgentPluginPendingRestart) => boolean): void {
  const current = $agentPluginsPendingRestart.get()
  let next: Map<string, AgentPluginPendingRestart> | null = null

  for (const [id, entry] of current) {
    if (matches(entry)) {
      dismissNotification(agentPluginRestartNotificationId(entry.key, entry.profile, entry.ownerKey))
      next ??= new Map(current)
      next.delete(id)
    }
  }

  if (next) {
    $agentPluginsPendingRestart.set(next)
  }
}

/** Drop `(ownerKey, profile)` entries a freshly loaded list no longer shows enabled. */
export function prunePendingRestartForList(
  rows: readonly { key?: string; status: string }[],
  profile: null | string,
  ownerKey: string | undefined
): void {
  const enabledKeys = new Set(rows.filter(row => row.status === 'enabled' && row.key).map(row => row.key!))

  dropPendingRestarts(entry => entry.ownerKey === ownerKey && entry.profile === profile && !enabledKeys.has(entry.key))
}

const profileName = (profile?: null | string) => (profile ?? '').trim() || 'default'
const ambientConnection = () => ambientOwnerConnectionId() ?? ''

/** `useSettingsGatewayRequest` pins an embedded owner as `JSON.stringify([connectionId, profile])`. */
function pinnedOwner(ownerKey: string | undefined): { connectionId: string; profile: string } | null {
  try {
    const parsed: unknown = ownerKey ? JSON.parse(ownerKey) : null

    return Array.isArray(parsed) && typeof parsed[0] === 'string' && typeof parsed[1] === 'string'
      ? { connectionId: parsed[0].trim(), profile: parsed[1] }
      : null
  } catch {
    return null
  }
}

/** The gateway a `plugins.manage` call reached: an embedded owner's pinned pair, else this window's connection
 *  and the requested profile (unset → the active profile the untagged call was served by). An empty pinned
 *  connection rides the ambient route, as `requestGatewayForAgent(null, …)` does. */
function pluginRequestOwner(ownerKey: string | undefined, profile: null | string): AgentPluginGatewayOwner {
  const pinned = pinnedOwner(ownerKey)

  return {
    connection: pinned?.connectionId || ambientConnection(),
    profile: profileName(profile ?? pinned?.profile ?? getApiRequestProfile())
  }
}

/** The gateway a restart request for `scope` reaches, routed as `capabilityScoped` routes it: an object pin's
 *  connection, else this window's; the named profile, or the primary when untagged; `undefined` → the active one.
 *  Resolve it when the restart is sent: the ambient scope can move while the restart is polled. */
export function agentPluginRestartTarget(scope?: ProfileScope): AgentPluginGatewayOwner {
  if (scope && typeof scope === 'object') {
    return { connection: scope.connectionId?.trim() || ambientConnection(), profile: profileName(scope.profile) }
  }

  return { connection: ambientConnection(), profile: profileName(scope === undefined ? getApiRequestProfile() : scope) }
}

/** Forget every pending restart: the gateway connection was torn down or replaced, so none is known any more. */
export function clearAgentPluginRestartRequired(): void {
  teardowns += 1
  dropPendingRestarts(() => true)
}

/** After a confirmed restart of `target` (from `agentPluginRestartTarget`): clear the restarted profile and the
 *  `sharedProfiles` the same multiplexer serves, on that connection only. A standalone gateway beside it did not
 *  restart. */
export function clearAgentPluginRestartAfterGatewayRestart(
  target: AgentPluginGatewayOwner,
  sharedProfiles: readonly string[] = []
): void {
  const restarted = new Set([target.profile, ...sharedProfiles.map(profileName)])

  dropPendingRestarts(entry => entry.owner.connection === target.connection && restarted.has(entry.owner.profile))
}

let sawGatewayDisconnect = false

$gatewayState.listen((next, prev) => {
  if (next === 'closed' || next === 'error') {
    sawGatewayDisconnect = true

    return
  }

  if (next === 'open' && (sawGatewayDisconnect || prev === 'closed' || prev === 'error')) {
    sawGatewayDisconnect = false
    clearAgentPluginRestartRequired()
  }
})
