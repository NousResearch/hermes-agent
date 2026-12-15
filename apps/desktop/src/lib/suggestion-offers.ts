import type { CronSuggestion } from '@/types/cron'

/** How many offers the empty chat shows at once; the rest wait behind "Show all". */
export const VISIBLE_OFFER_LIMIT = 3

/** One offer in one agent: the owner (connection + profile) and the store's id, encoded as JSON so
 *  an id or profile carrying commas or colons can never collide with another pair. */
export function offerKey(owner: string, id: string): string {
  return JSON.stringify([owner, id])
}

export interface VisibleOffers {
  shown: CronSuggestion[]
  /** Every offer still eligible (pending, not dismissed here), shown or not. */
  total: number
}

/**
 * The offers to show for `owner`: pending ones in the store's order, minus those dismissed here and
 * not yet gone from the backend's list, one per id and per dedup key (a starter offered twice shows
 * once), capped at `limit`. Nothing is dropped: the rest are counted in `total`.
 */
export function visibleOffers(
  items: readonly CronSuggestion[],
  hidden: ReadonlySet<string>,
  owner: string,
  limit: number = VISIBLE_OFFER_LIMIT
): VisibleOffers {
  const seen = new Set<string>()
  const eligible: CronSuggestion[] = []

  for (const item of items) {
    const keys = [`id:${item.id}`, ...(item.dedup_key ? [`dedup:${item.dedup_key}`] : [])]

    if (item.status !== 'pending' || hidden.has(offerKey(owner, item.id)) || keys.some(k => seen.has(k))) {
      continue
    }

    keys.forEach(k => seen.add(k))
    eligible.push(item)
  }

  return { shown: eligible.slice(0, Math.max(0, limit)), total: eligible.length }
}
