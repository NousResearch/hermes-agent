import { atom } from 'nanostores'

import { $apiRequestScope, ambientOwnerConnectionId } from '@/api/client'
import { getStarmapGraph } from '@/hermes'
import type { StarmapGraph } from '@/types/hermes'

// On-demand cache for the star map. The graph scan touches the skills catalog +
// usage ledger + memory files, so we fetch it only when the panel opens (and on
// an explicit refresh), never on a turn boundary.
export const $starmapGraph = atom<StarmapGraph | null>(null)
export const $starmapLoading = atom(false)
export const $starmapError = atom<null | string>(null)

let inflight: Promise<void> | null = null

// Bumped by resetStarmapGraph on a profile switch: a load still awaiting the
// previous profile's graph must not publish it, nor clear the newer slot.
let starmapEpoch = 0

/** The (connection, profile) a graph was scanned on. `connectionId` is the backend an untagged
 *  request lands on ('local' in local mode), resolved when the owner is captured, never later. */
export interface StarmapOwner {
  connectionId: null | string
  profile: null | string
}

/** Owner of the published graph and of the in-flight load (keys from starmapOwnerKey). */
let graphOwner: null | string = null
let inflightOwner: null | string = null

export function starmapOwnerKey(owner: StarmapOwner): string {
  return `${owner.connectionId?.trim() || ''}::${owner.profile?.trim() || 'default'}`
}

/** Resolve a request scope's owner NOW: an untagged connection becomes the backend untagged
 *  requests land on at this moment, so a later machine switch cannot move it. */
export function resolveStarmapOwner(scope?: StarmapOwner): StarmapOwner {
  const ambient = $apiRequestScope.get()

  return {
    connectionId: scope?.connectionId?.trim() || ambientOwnerConnectionId() || null,
    profile: (scope ? scope.profile : ambient.profile)?.trim() || null
  }
}

export async function loadStarmapGraph(force = false): Promise<void> {
  if (inflight) {
    return inflight
  }

  if ($starmapGraph.get() && !force) {
    return
  }

  $starmapLoading.set(true)
  $starmapError.set(null)

  const epoch = starmapEpoch
  const owner = starmapOwnerKey(resolveStarmapOwner())
  inflightOwner = owner

  inflight = (async () => {
    try {
      // `inflight` is this GET's only coalescer. A shared API-layer flight could be one a reset
      // stranded (a pre-edit read), whose stale graph would then publish under the new epoch.
      const graph = await getStarmapGraph(undefined, { fresh: true })

      if (epoch === starmapEpoch) {
        $starmapGraph.set(graph)
        graphOwner = owner
      }
    } catch (err) {
      if (epoch === starmapEpoch) {
        $starmapError.set(err instanceof Error ? err.message : String(err))
      }
    } finally {
      // Same epoch means this is still the only flight; a stranded one leaves
      // the newer load's spinner and slot alone.
      if (epoch === starmapEpoch) {
        $starmapLoading.set(false)
        inflight = null
        inflightOwner = null
      }
    }
  })()

  return inflight
}

/** Drop one node from the cached graph immediately; return rollback. */
export function evictStarmapNode(id: string): () => void {
  const prev = $starmapGraph.get()

  if (!prev) {
    return () => {}
  }

  const next: StarmapGraph = {
    ...prev,
    nodes: prev.nodes.filter(node => node.id !== id),
    edges: prev.edges.filter(edge => edge.source !== id && edge.target !== id)
  }

  $starmapGraph.set(next)

  return () => $starmapGraph.set(prev)
}

/** Drop the cache (and strand any in-flight load) so the next load scans the new scope. Does not
 *  reload: a gateway switch resets before the new connection is active; callers reload an open
 *  view once the new request scope is published (reloadOpenStarmapGraph). */
export function resetStarmapGraph(): void {
  starmapEpoch += 1
  inflight = null
  inflightOwner = null
  graphOwner = null
  $starmapGraph.set(null)
  $starmapError.set(null)
  // The stranded load no longer owns the spinner; a fresh load re-raises it.
  $starmapLoading.set(false)
}

let openStarmapViews = 0

/** Reload a mounted Star Map view after a reset, once requests route to the new scope. A view
 *  loads on mount only, so nothing else would refetch it. */
export function reloadOpenStarmapGraph(): void {
  if (openStarmapViews > 0) {
    void loadStarmapGraph()
  }
}

/** Load the graph for a mounted Star Map view and keep it loaded across profile/gateway resets
 *  while the view stays open. Returns the unmount cleanup. */
export function watchStarmapGraph(): () => void {
  openStarmapViews += 1
  void loadStarmapGraph()

  return () => {
    openStarmapViews -= 1
  }
}

/** An edit outside the Star Map (Settings › Remembered details) changed `owner`'s memory. Drop the
 *  graph only when the cached or loading one is that owner's, and reload a mounted view only while
 *  requests still route to that owner: another owner's cache, or a reset a switch already did,
 *  is left alone, so this never starts a read for an owner the window has left. */
export function invalidateStarmapGraphFor(owner: StarmapOwner): void {
  const key = starmapOwnerKey(owner)
  const holds = (inflight && inflightOwner === key) || ($starmapGraph.get() && graphOwner === key)

  if (!holds) {
    return
  }

  resetStarmapGraph()

  if (starmapOwnerKey(resolveStarmapOwner()) === key) {
    reloadOpenStarmapGraph()
  }
}
