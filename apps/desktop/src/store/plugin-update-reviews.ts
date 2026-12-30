import { backendScopeKey, backendScopePrefix, LOCAL_CONNECTION_ID } from '@hermes/shared'
import { atom, computed } from 'nanostores'

import type { AgentRouteOwner } from '@/app/agent-settings/data'
import type { AgentPluginRow } from '@/store/agent-plugins'

/**
 * Plugin updates automatic updating refused and left to a person, per agent (connection + profile). Read from
 * that agent's own `plugins.manage list`, and kept apart from `$agentPlugins`: that one list belongs to the
 * open Plugins page and moves this app's plugin pages when it loads. Only the active agent's are shown.
 */

export interface PluginUpdateReview {
  name: string
  /** Every name a notice may call this plugin by: its manifest name, registry key and folder. */
  aliases: string[]
  /** The plugin and what its update moves to: a newer target is another review. */
  revision: string
}

export interface OwnerPluginReviews {
  owner: AgentRouteOwner
  reviews: PluginUpdateReview[]
  /** The bell's news: it changes when a review is added, never when one of several is resolved. */
  announced: string[]
}

/** The agent's backend scope key, this computer spelled one way. */
export const pluginReviewOwnerKey = (owner: AgentRouteOwner) => backendScopeKey(owner.connectionId, owner.profile)

const LOCAL_PREFIX = backendScopePrefix(LOCAL_CONNECTION_ID)

/** A gateway notice's `backend` as that same key: its frame may or may not name this computer's connection. */
export const pluginReviewBackendKey = (backend: string) =>
  backend.startsWith(LOCAL_PREFIX) ? backend.slice(LOCAL_PREFIX.length) : backend

export const $pluginUpdateReviews = atom<Readonly<Record<string, OwnerPluginReviews>>>({})

/** The agent this window is on while its gateway is connected, else null. */
export const $pluginReviewOwner = atom<AgentRouteOwner | null>(null)

/** The active agent's unresolved reviews; null when it has none or is not connected. */
export const $activePluginReviews = computed([$pluginUpdateReviews, $pluginReviewOwner], (all, owner) =>
  owner ? (all[pluginReviewOwnerKey(owner)] ?? null) : null
)

/** Bumped when something says the list may have changed; the refresher (use-plugin-update-reviews.ts) re-reads. */
export const $pluginReviewsStale = atom(0)

export const markPluginReviewsStale = () => $pluginReviewsStale.set($pluginReviewsStale.get() + 1)

type ReviewRow = Pick<
  AgentPluginRow,
  'catalog_sha' | 'install_dir' | 'key' | 'name' | 'update_review_status' | 'update_target'
>

/** The rows a person can settle. One waiting for a newer Hermes has nothing to review yet. */
export function reviewsFromRows(rows: readonly ReviewRow[]): PluginUpdateReview[] {
  return rows
    .filter(row => row.update_review_status === 'needs_review' || row.update_review_status === 'failed')
    .map(row => {
      const id = row.key ?? row.name
      const folder = row.install_dir?.split(/[\\/]/).pop()

      return {
        aliases: [...new Set([row.name, id, ...(folder ? [folder] : [])])],
        name: row.name,
        revision: `${id}@${row.update_target ?? row.catalog_sha ?? ''}`
      }
    })
}

export function setPluginReviews(owner: AgentRouteOwner, reviews: PluginUpdateReview[]): void {
  const key = pluginReviewOwnerKey(owner)
  const { [key]: previous, ...others } = $pluginUpdateReviews.get()

  if (!reviews.length) {
    if (previous) {
      $pluginUpdateReviews.set(others)
    }

    return
  }

  const revisions = reviews.map(review => review.revision).sort()

  if (previous && JSON.stringify(previous.reviews) === JSON.stringify(reviews)) {
    return
  }

  const known = previous && revisions.every(revision => previous.announced.includes(revision))

  $pluginUpdateReviews.set({ ...others, [key]: { announced: known ? previous.announced : revisions, owner, reviews } })
}

/** The active agent is the one behind `backend`, and already lists a review for the plugin a notice names. */
export function pluginReviewListed(backend: string, name: string): boolean {
  const active = $activePluginReviews.get()

  return Boolean(
    active &&
      pluginReviewOwnerKey(active.owner) === pluginReviewBackendKey(backend) &&
      active.reviews.some(review => review.aliases.includes(name))
  )
}
