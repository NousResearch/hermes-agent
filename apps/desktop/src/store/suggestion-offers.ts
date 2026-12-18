import { atom } from 'nanostores'

import { acceptCronSuggestion, type CronOwnerScope, dismissCronSuggestion, getCronSuggestions } from '@/api/cron'
import { offerKey } from '@/lib/suggestion-offers'
import type { CronSuggestion, CronSuggestionAccept } from '@/types/cron'

/**
 * Suggestions offered on the empty chat, for the agent the chat belongs to. The backend's store
 * (cron/suggestions.py) is the authority: this is its cache for one owner at a time.
 *
 * - `checking` until the owner's list arrives, `unavailable` when it cannot be read (an older
 *   backend without the route, a dropped connection) or the profile's `cron.proactive` is neither
 *   on nor off, `off` when it is off: all three show nothing, and chat is untouched. Only a list
 *   whose policy reads `on` is ever shown.
 * - A list requested for one owner never lands after the owner changed, and a list older than the
 *   one already shown (its store revision) never replaces it.
 * - A dismissal hides the offer here at once (a tombstone keyed by owner + id) until the backend's
 *   list stops naming it; a failed dismissal brings it back.
 */
export type OfferStatus = 'checking' | 'idle' | 'off' | 'ready' | 'unavailable'

export interface OfferState {
  items: CronSuggestion[]
  owner: null | string
  revision: string
  status: OfferStatus
}

export interface OfferApi {
  accept: typeof acceptCronSuggestion
  dismiss: typeof dismissCronSuggestion
  list: typeof getCronSuggestions
}

const EMPTY: OfferState = { items: [], owner: null, revision: '', status: 'idle' }
const defaultApi: OfferApi = { accept: acceptCronSuggestion, dismiss: dismissCronSuggestion, list: getCronSuggestions }

export const $suggestionOffers = atom<OfferState>(EMPTY)
export const $offerTombstones = atom<ReadonlySet<string>>(new Set())

let generation = 0
const opening = new Set<string>()

export function offerOwnerKey(owner: CronOwnerScope): string {
  return `${(owner.connectionId ?? '').trim()}::${(owner.profile ?? '').trim()}`
}

function setTombstone(key: string, on: boolean) {
  const next = new Set($offerTombstones.get())

  if (on ? next.has(key) : !next.delete(key)) {
    return
  }

  if (on) {
    next.add(key)
  }

  $offerTombstones.set(next)
}

/** Drop this owner's tombstones for ids the backend no longer lists: the dismissal has landed. */
function settleTombstones(owner: string, items: readonly CronSuggestion[]) {
  const listed = new Set(items.map(item => offerKey(owner, item.id)))
  const prefix = offerKey(owner, '').slice(0, -2)
  const kept = [...$offerTombstones.get()].filter(key => !key.startsWith(prefix) || listed.has(key))

  if (kept.length !== $offerTombstones.get().size) {
    $offerTombstones.set(new Set(kept))
  }
}

export async function refreshSuggestionOffers(owner: CronOwnerScope, api: OfferApi = defaultApi): Promise<void> {
  const key = offerOwnerKey(owner)
  const mine = ++generation

  if ($suggestionOffers.get().owner !== key) {
    $suggestionOffers.set({ ...EMPTY, owner: key, status: 'checking' })
  }

  try {
    const list = await api.list(owner)
    const current = $suggestionOffers.get()

    if (mine !== generation || current.owner !== key) {
      return
    }

    if (list.policy !== 'on') {
      // Off, unreadable, or not reported at all: drop anything shown for this owner, whatever revision.
      $suggestionOffers.set({ ...EMPTY, owner: key, status: list.policy === 'off' ? 'off' : 'unavailable' })

      return
    }

    if (current.status === 'ready' && list.revision < current.revision) {
      return
    }

    $suggestionOffers.set({ items: list.suggestions ?? [], owner: key, revision: list.revision, status: 'ready' })
    settleTombstones(key, list.suggestions ?? [])
  } catch {
    if (mine === generation && $suggestionOffers.get().owner === key) {
      $suggestionOffers.set({ ...EMPTY, owner: key, status: 'unavailable' })
    }
  }
}

/** Dismiss in the owner's profile; false (and the offer back on screen) when the backend refused. */
export async function dismissSuggestionOffer(
  owner: CronOwnerScope,
  id: string,
  api: OfferApi = defaultApi
): Promise<boolean> {
  const key = offerKey(offerOwnerKey(owner), id)

  setTombstone(key, true)

  try {
    await api.dismiss(owner, id)
  } catch {
    setTombstone(key, false)

    return false
  }

  if ($suggestionOffers.get().owner === offerOwnerKey(owner)) {
    void refreshSuggestionOffers(owner, api)
  }

  return true
}

/**
 * Accept one offer. A step comes back with its draft only for the click that opened it; a second
 * click while the first is in flight, or after it, gets null and opens nothing. A job comes back
 * created. Either way the offer leaves the list.
 */
export async function acceptSuggestionOffer(
  owner: CronOwnerScope,
  id: string,
  api: OfferApi = defaultApi,
  specDigest?: string
): Promise<CronSuggestionAccept | null> {
  const key = offerKey(offerOwnerKey(owner), id)

  if (opening.has(key)) {
    return null
  }

  opening.add(key)

  try {
    const result = await api.accept(owner, id, specDigest)

    setTombstone(key, true)
    if ($suggestionOffers.get().owner !== offerOwnerKey(owner)) {
      return null
    }
    void refreshSuggestionOffers(owner, api)

    return result.kind === 'step' && !result.opened ? null : result
  } finally {
    opening.delete(key)
  }
}
