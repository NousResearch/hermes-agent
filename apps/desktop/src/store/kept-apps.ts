import type { KeptApp, KeptAppGetResult, KeptAppResult, KeptAppsPayload } from '@hermes/shared'
import { atom } from 'nanostores'

import { $focusedAgentOwner } from './focused-agent'
import { requestGatewayForAgent } from './gateway'

/**
 * KEPT APPS — generated pages the user kept as personal apps. The backend is authoritative: they
 * live in the agent's profile home (`apps.*`, hermes_cli/kept_apps.py), so another window, a
 * restart or another surface sees the same list. This atom is the last list read for the agent
 * the window is focused on.
 */

export type KeptAppUpkeep = KeptApp['upkeep']

export interface KeptAppsState {
  apps: KeptApp[]
  error: unknown
  loaded: boolean
  /** `connection::profile` the list was read for; a focus change reads again. */
  owner: null | string
}

export const $keptApps = atom<KeptAppsState>({ apps: [], error: null, loaded: false, owner: null })

interface Owner {
  connectionId: null | string
  key: string
  profile: string
}

function currentOwner(): Owner {
  const owner = $focusedAgentOwner.get()
  const profile = owner?.profile || 'default'
  const connectionId = owner?.connectionId || null

  return { connectionId, key: `${connectionId ?? ''}::${profile}`, profile }
}

function request<T>(owner: Owner, method: string, params: Record<string, unknown> = {}): Promise<T> {
  return requestGatewayForAgent<T>(owner.connectionId, owner.profile, method, { ...params, profile: owner.profile })
}

let readSeq = 0

export async function loadKeptApps(): Promise<void> {
  const owner = currentOwner()
  const seq = ++readSeq

  try {
    const { apps } = await request<KeptAppsPayload>(owner, 'apps.list')

    if (seq === readSeq) {
      $keptApps.set({ apps, error: null, loaded: true, owner: owner.key })
    }
  } catch (error) {
    if (seq === readSeq) {
      $keptApps.set({ ...$keptApps.get(), error, loaded: true, owner: owner.key })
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
  const { app } = await request<KeptAppResult>(currentOwner(), 'apps.keep', { ...input })

  void loadKeptApps()

  return app
}

export function getKeptApp(id: string): Promise<KeptAppGetResult> {
  return request<KeptAppGetResult>(currentOwner(), 'apps.get', { id })
}

export async function saveKeptAppEntries(id: string, entries: Record<string, string>): Promise<void> {
  await request(currentOwner(), 'apps.data.set', { entries, id })
}

export async function removeKeptApp(id: string): Promise<void> {
  await request(currentOwner(), 'apps.remove', { id })
  $keptApps.set({ ...$keptApps.get(), apps: $keptApps.get().apps.filter(app => app.id !== id) })
}

/** The kept app a preview became, if it was kept before: keeping it again adds a revision. */
export function keptAppFromSource(apps: readonly KeptApp[], source: string): KeptApp | null {
  return apps.find(app => app.source === source) ?? null
}
