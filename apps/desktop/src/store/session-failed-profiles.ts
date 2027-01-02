import type { SessionInfo } from '@/types/hermes'

// Error scope for a failed unified read (Electron's primary fan-out): every
// profile in the aggregate went unread, not a profile literally named `all`.
const ALL_PROFILES_SCAN = 'all'

function sidebarProfileKey(session: Pick<SessionInfo, 'profile'>): string {
  return (session.profile ?? '').trim() || 'default'
}

function sessionListIdentity(session: Pick<SessionInfo, 'id' | 'profile'>): string {
  return `${sidebarProfileKey(session)}::${session.id}`
}

/**
 * Re-attach previous rows for profiles whose sidebar slice failed this refresh.
 *
 * The batched sidebar endpoint reports a disk I/O / lock failure as HTTP 200
 * with `recents: []` and `errors: [{ profile }]`. `mergeSessionPage` only keeps
 * working / pinned / selected ids, so idle Yesterday / This-week rows would
 * otherwise vanish until a later successful scan (#73847, #88528).
 *
 * Successful profiles are left alone: their incoming page is still authoritative.
 * So are the rows of each gateway in `uncovered`: saved, but no rows read from it (a gateway that
 * answered with none is covered).
 */
export function carryForwardFailedProfileSessions(
  previous: SessionInfo[],
  incoming: SessionInfo[],
  errors: Array<{ profile?: string; error?: string }> | undefined | null,
  uncovered?: readonly string[]
): SessionInfo[] {
  if ((!errors?.length && !uncovered?.length) || previous.length === 0) {
    return incoming
  }

  const failed = new Set((errors ?? []).map(error => (error.profile ?? '').trim() || 'default'))
  const unread = new Set(uncovered)
  const incomingIds = new Set(incoming.map(sessionListIdentity))
  const carried: SessionInfo[] = []

  for (const session of previous) {
    // A hidden row (canonical Bot Chat) is LISTED-NEVER by design: the
    // failed-slice carry must not ride it back into the sidebar (#113273).
    if (
      session.hidden ||
      !(
        failed.has(ALL_PROFILES_SCAN) ||
        failed.has(sidebarProfileKey(session)) ||
        unread.has(session.connection_id ?? '')
      ) ||
      incomingIds.has(sessionListIdentity(session))
    ) {
      continue
    }

    carried.push(session)
  }

  if (carried.length === 0) {
    return incoming
  }

  // Incoming-first concat parks the failed profile at the tail of an
  // all-profiles list. Re-rank by the same recency key the backend uses.
  const recency = (session: SessionInfo): number => Math.max(session.last_active || 0, session.started_at || 0)

  return [...incoming, ...carried].sort((a, b) => recency(b) - recency(a))
}

/** Keep previous per-profile sidebar meta for profiles whose slice failed.
 *
 *  A failed scan returns `{}` / falsey truncated flags. Applying those
 *  would zero usage and hide Load more under a list we just carried forward.
 */
export function keepFailedProfileMeta<T>(
  previous: Record<string, T>,
  incoming: Record<string, T>,
  errors: Array<{ profile?: string; error?: string }> | undefined | null
): Record<string, T> {
  if (!errors?.length) {
    return incoming
  }

  if (errors.some(error => error.profile?.trim() === ALL_PROFILES_SCAN)) {
    return previous
  }

  const next = { ...incoming }

  for (const error of errors) {
    const key = (error.profile ?? '').trim() || 'default'

    if (Object.prototype.hasOwnProperty.call(previous, key)) {
      next[key] = previous[key]
    } else {
      delete next[key]
    }
  }

  return next
}

/** Whether the last recents scan left `profile` unread: it failed, alone or as part of a failed
 *  unified read. Its rows may be carried forward, but an empty section for it would claim
 *  "No sessions yet" about a store nobody could read. */
export function isSessionProfileUnread(failed: readonly string[], profile: string): boolean {
  return failed.includes(ALL_PROFILES_SCAN) || failed.includes(sidebarProfileKey({ profile }))
}
