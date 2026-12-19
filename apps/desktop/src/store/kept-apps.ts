import type {
  KeptApp,
  KeptAppAction,
  KeptAppActionResult,
  KeptAppGetResult,
  KeptAppProposalsResult,
  KeptAppReceipt,
  KeptAppReceiptResult,
  KeptAppResult,
  KeptAppSnapshotResult,
  KeptAppsPayload
} from '@hermes/shared'
import { randomUuid } from '@hermes/shared'
import { atom, computed } from 'nanostores'

import { $focusedAgentOwner } from './focused-agent'
import { requestGatewayForAgent } from './gateway'

/**
 * KEPT APPS — generated pages the user kept as personal apps. The backend is authoritative: they
 * live in the agent's profile home (`apps.*`, hermes_cli/kept_apps.py), so another window, a
 * restart or another surface sees the same list. This atom is the last list read for the agent
 * the window is focused on.
 */

export type KeptAppUpkeep = KeptApp['upkeep']

/** The agent (connection + profile) a list was read for. Every call about an app in that list
 *  goes to this owner, whatever the window is focused on by the time it is sent. */
export interface KeptAppsOwner {
  connectionId: null | string
  key: string
  profile: string
}

export interface KeptAppsState {
  apps: KeptApp[]
  error: unknown
  loaded: boolean
  /** The agent `apps` belong to; a focus change reads again. */
  owner: KeptAppsOwner | null
}

export const $keptApps = atom<KeptAppsState>({ apps: [], error: null, loaded: false, owner: null })

export function currentKeptAppsOwner(): KeptAppsOwner {
  const owner = $focusedAgentOwner.get()
  const profile = owner?.profile || 'default'
  const connectionId = owner?.connectionId || null

  return { connectionId, key: `${connectionId ?? ''}::${profile}`, profile }
}

function request<T>(owner: KeptAppsOwner, method: string, params: Record<string, unknown> = {}): Promise<T> {
  return requestGatewayForAgent<T>(owner.connectionId, owner.profile, method, { ...params, profile: owner.profile })
}

/** Key of the agent the window is focused on: the Apps list and an open app follow it. */
export const $focusedKeptAppsOwnerKey = computed($focusedAgentOwner, () => currentKeptAppsOwner().key)

/** The list, only when it was read for the agent with this key. */
export function keptAppsFor(state: KeptAppsState, key: string): KeptApp[] {
  return state.owner?.key === key ? state.apps : []
}

let readSeq = 0

/** Read the focused agent's apps. A failed read keeps the previous list only when it belongs to
 *  the same agent; another agent's apps are never shown (or opened) under this one's name. */
export async function loadKeptApps(): Promise<void> {
  const owner = currentKeptAppsOwner()
  const seq = ++readSeq

  try {
    const { apps } = await request<KeptAppsPayload>(owner, 'apps.list')

    if (seq === readSeq) {
      $keptApps.set({ apps, error: null, loaded: true, owner })
    }
  } catch (error) {
    if (seq === readSeq) {
      const previous = $keptApps.get()
      const apps = previous.owner?.key === owner.key ? previous.apps : []
      $keptApps.set({ apps, error, loaded: true, owner })
    }
  }
}

export interface KeepAppInput {
  html: string
  network: boolean
  source: string
  title: string
  upkeep: KeptAppUpkeep
}

export async function keepApp(input: KeepAppInput): Promise<KeptApp> {
  const { app } = await request<KeptAppResult>(currentKeptAppsOwner(), 'apps.keep', { ...input })

  void loadKeptApps()

  return app
}

export function getKeptApp(owner: KeptAppsOwner, id: string): Promise<KeptAppGetResult> {
  return request<KeptAppGetResult>(owner, 'apps.get', { id })
}

export async function saveKeptAppEntries(
  owner: KeptAppsOwner,
  id: string,
  entries: Record<string, string>
): Promise<void> {
  await request(owner, 'apps.data.set', { entries, id })
}

export async function removeKeptApp(owner: KeptAppsOwner, id: string): Promise<void> {
  await request(owner, 'apps.remove', { id })
  const state = $keptApps.get()

  if (state.owner?.key === owner.key) {
    $keptApps.set({ ...state, apps: state.apps.filter(app => app.id !== id) })
  }
}

/** The owner approves a host-rendered button for an app: each press proposes one item on `target`. */
export async function approveKeptAppAction(
  owner: KeptAppsOwner,
  id: string,
  label: string,
  target: string
): Promise<KeptAppAction> {
  const { action } = await request<KeptAppActionResult>(owner, 'apps.action.approve', { id, label, target })

  return action
}

/** One id per confirmation: resending it (double click, retry) returns the first receipt. */
export function newActionRequestId(): string {
  return `run-${randomUuid()}`
}

export async function runKeptAppAction(
  owner: KeptAppsOwner,
  id: string,
  action: string,
  value: string,
  requestId: string
): Promise<KeptAppReceipt> {
  const { receipt } = await request<KeptAppReceiptResult>(owner, 'apps.action.run', {
    action,
    id,
    request_id: requestId,
    value
  })

  return receipt
}

/** Items the app's approved buttons proposed, oldest first; read from the host, never the page. */
export async function listKeptAppProposals(owner: KeptAppsOwner, id: string): Promise<KeptAppReceipt[]> {
  const { items } = await request<KeptAppProposalsResult>(owner, 'apps.proposals', { id })

  return items
}

/** Withdraw an approved button: later presses are refused, items it already proposed stay. */
export async function revokeKeptAppAction(owner: KeptAppsOwner, id: string, action: string): Promise<void> {
  await request(owner, 'apps.action.revoke', { action, id })
}

export function exportKeptAppSnapshot(owner: KeptAppsOwner, id: string): Promise<KeptAppSnapshotResult> {
  return request<KeptAppSnapshotResult>(owner, 'apps.snapshot', { id })
}

/** The kept app a preview became, if it was kept before: keeping it again adds a revision. */
export function keptAppFromSource(apps: readonly KeptApp[], source: string): KeptApp | null {
  return apps.find(app => app.source === source) ?? null
}
