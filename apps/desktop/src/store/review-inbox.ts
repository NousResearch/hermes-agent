import { atom, computed } from 'nanostores'

import type { HermesReviewInboxItem, HermesReviewResponsibility } from '@/global'
import { desktopGit } from '@/lib/desktop-git'
import { persistentAtom } from '@/lib/persisted'
import { $activeConnectionId } from '@/store/connections'
import { $activeGatewayProfile } from '@/store/profile'
import { reviewRepoCwd } from '@/store/review'

/** Which slice of the Review inbox is on screen. */
export type ReviewInboxFilter = 'all' | 'pinned' | HermesReviewResponsibility

export const REVIEW_INBOX_FILTERS: ReviewInboxFilter[] = ['all', 'personal', 'team', 'assigned', 'authored', 'pinned']

export interface ReviewInboxState {
  ghReady: boolean
  items: HermesReviewInboxItem[]
  loading: boolean
  repo: null | string
}

export const $reviewInbox = atom<ReviewInboxState>({ ghReady: false, items: [], loading: false, repo: null })

export const $reviewInboxFilter = persistentAtom<ReviewInboxFilter>('hermes.desktop.reviewInboxFilter', 'all', {
  decode: raw => (REVIEW_INBOX_FILTERS.includes(raw as ReviewInboxFilter) ? (raw as ReviewInboxFilter) : 'all'),
  encode: value => value
})

/** Pins live on this computer only, one list per (connection, profile): the agent
 *  you switch to never sees another agent's pins. Values are `owner/repo#number`. */
const $pinsByScope = persistentAtom<Record<string, string[]>>('hermes.desktop.reviewInboxPins', {})

export const reviewInboxPinKey = (item: Pick<HermesReviewInboxItem, 'number' | 'repo'>): string =>
  `${item.repo}#${item.number}`

export const reviewInboxPinScope = (connectionId: null | string, profile: string): string =>
  `${connectionId ?? 'local'}\u0000${profile || 'default'}`

/** The pins of the agent on screen; re-derives when the profile or machine switches. */
export const $reviewInboxPins = computed(
  [$pinsByScope, $activeConnectionId, $activeGatewayProfile],
  (byScope, connectionId, profile) => new Set(byScope[reviewInboxPinScope(connectionId, profile)] ?? [])
)

export function toggleReviewInboxPin(item: Pick<HermesReviewInboxItem, 'number' | 'repo'>): void {
  const scope = reviewInboxPinScope($activeConnectionId.get(), $activeGatewayProfile.get())
  const all = $pinsByScope.get()
  const current = all[scope] ?? []
  const key = reviewInboxPinKey(item)
  const next = current.includes(key) ? current.filter(pin => pin !== key) : [...current, key]
  const rest = Object.fromEntries(Object.entries(all).filter(([k]) => k !== scope))

  $pinsByScope.set(next.length ? { ...rest, [scope]: next } : rest)
}

/** The rows a filter shows. Each PR appears at most once, whatever its reasons. */
export function filterReviewInbox(
  items: HermesReviewInboxItem[],
  filter: ReviewInboxFilter,
  pins: ReadonlySet<string>
): HermesReviewInboxItem[] {
  if (filter === 'all') {
    return items
  }

  if (filter === 'pinned') {
    return items.filter(item => pins.has(reviewInboxPinKey(item)))
  }

  return items.filter(item => item.reasons.includes(filter))
}

let seq = 0

export async function refreshReviewInbox(): Promise<void> {
  const cwd = reviewRepoCwd()
  const review = desktopGit()?.review
  const mine = ++seq

  if (!cwd || !review?.inbox) {
    $reviewInbox.set({ ghReady: false, items: [], loading: false, repo: null })

    return
  }

  $reviewInbox.set({ ...$reviewInbox.get(), loading: true })

  try {
    const result = await review.inbox(cwd)

    if (mine === seq) {
      $reviewInbox.set({ ...result, loading: false })
    }
  } catch {
    if (mine === seq) {
      $reviewInbox.set({ ghReady: false, items: [], loading: false, repo: null })
    }
  }
}
