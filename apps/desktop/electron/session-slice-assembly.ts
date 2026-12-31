/** Recombination of the batched sidebar's three slices, plus the per-profile
 *  "there is another page" flags the Load more button and profile headers read.
 *  Electron fans the batched sidebar out to per-slice reads whenever remote profiles or
 *  connected registry gateways exist; the reassembled answer must keep the recents
 *  metadata the batched backend reports, or every owner profile loses its Load more
 *  button past the first page (HADESK-1174). */

/** One property of a value that may not be an object. */
function fieldOf(data: unknown, key: string): unknown {
  return data && typeof data === 'object' && key in data ? (data as Record<string, unknown>)[key] : undefined
}

function rowsOf(data: unknown): unknown[] {
  const sessions = fieldOf(data, 'sessions')

  return Array.isArray(sessions) ? sessions : []
}

function nonNegativeNumber(value: unknown): number | null {
  return typeof value === 'number' && Number.isInteger(value) && value >= 0 ? value : null
}

function recordOf(value: unknown): Record<string, unknown> {
  return value && typeof value === 'object' && !Array.isArray(value) ? (value as Record<string, unknown>) : {}
}

function errorsOf(data: unknown): Array<{ profile: string; error: string }> | undefined {
  const errors = fieldOf(data, 'errors')

  return Array.isArray(errors) && errors.length ? (errors as Array<{ profile: string; error: string }>) : undefined
}

/** Per-profile "another page exists?" flags for a session window. `totals` must describe the
 *  same connection scope the window is counted in: rows tagged with another registry
 *  connection (`connection_id`) belong to that gateway, whose own agent pages through its
 *  connection window instead (HADESK-1174). A profile whose total is not a count is omitted
 *  rather than guessed. */
export function deriveProfilesTruncated(
  rows: readonly unknown[],
  totals: Record<string, unknown> | null | undefined,
  options: { ownerConnectionId?: null | string; requireOwnerTag?: boolean } = {}
): Record<string, boolean> {
  const ownerConnectionId = String(options.ownerConnectionId ?? '').trim()
  const counts = new Map<string, number>()

  for (const row of rows) {
    if (!row || typeof row !== 'object') {
      continue
    }

    const rawConnection = fieldOf(row, 'connection_id')
    const connection = typeof rawConnection === 'string' ? rawConnection.trim() : ''

    if ((connection || options.requireOwnerTag) && connection !== ownerConnectionId) {
      continue
    }

    const profile = fieldOf(row, 'profile')
    const key = (typeof profile === 'string' ? profile.trim() : '') || 'default'

    counts.set(key, (counts.get(key) ?? 0) + 1)
  }

  const flags: Record<string, boolean> = {}

  for (const [profile, value] of Object.entries(totals ?? {})) {
    const total = nonNegativeNumber(value)

    if (total !== null) {
      flags[profile] = (counts.get(profile) ?? 0) < total
    }
  }

  return flags
}

/** The flags a sidebar slice carries for its profiles: "another page exists?" per profile. */
export type ProfilesTruncated = Record<string, boolean>

/** Stamp a single-profile slice's "there is another page" flag from its own rows and declared
 *  total, for the sidebar's Load more. An answer that already carries the flags (the batched
 *  backend computes them from its unpaged count) is left alone. */
export function withProfileTruncatedFlag<T extends object>(
  data: T,
  profile: string
): T & { profiles_truncated?: ProfilesTruncated } {
  const flags = fieldOf(data, 'profiles_truncated')

  if (flags && typeof flags === 'object') {
    return data
  }

  const total =
    nonNegativeNumber(fieldOf(fieldOf(data, 'profile_totals'), profile)) ?? nonNegativeNumber(fieldOf(data, 'total'))

  if (total === null) {
    return data
  }

  return { ...data, profiles_truncated: { [profile]: rowsOf(data).length < total } }
}

/** Reassemble the batched sidebar response from its three per-slice reads,
 *  keeping each slice's `errors` so a failed scan is never read as an
 *  authoritative empty slice. `profiles_truncated` / `profiles_usage` ride the
 *  recents slice: the sidebar's Load more and profile headers read them there,
 *  and a spliced aggregate that dropped them left every owner profile with no
 *  Load more at all (HADESK-1174). */
export function assembleSidebarSessionSlices(recents: unknown, cron: unknown, messaging: unknown) {
  const slice = (data: unknown) => {
    const errors = errorsOf(data)
    const uncovered = fieldOf(data, 'uncovered_connections')
    const partial = fieldOf(data, 'partial_connections')
    const totals = fieldOf(data, 'agent_totals')

    return {
      sessions: rowsOf(data),
      ...(errors ? { errors } : {}),
      ...(Array.isArray(uncovered) ? { uncovered_connections: uncovered } : {}),
      ...(partial ? { partial_connections: partial } : {}),
      ...(totals ? { agent_totals: totals } : {})
    }
  }

  const explicit = fieldOf(recents, 'profiles_truncated')
  // An explicit map — `{}` included — is the answer's own statement about its profiles;
  // deriving from post-splice totals would leak another connection's counts (HADESK-1174).
  const truncated =
    explicit && typeof explicit === 'object' && !Array.isArray(explicit)
      ? recordOf(explicit)
      : deriveProfilesTruncated(rowsOf(recents), recordOf(fieldOf(recents, 'profile_totals')))
  const usage = recordOf(fieldOf(recents, 'profiles_usage'))
  const failed = recordOf(fieldOf(recents, 'profiles_failed'))
  const storage = {
    ...recordOf(fieldOf(recents, 'storage')),
    ...recordOf(fieldOf(cron, 'storage')),
    ...recordOf(fieldOf(messaging, 'storage'))
  }

  return {
    recents: {
      ...slice(recents),
      total: Number(fieldOf(recents, 'total')) || 0,
      profile_totals: recordOf(fieldOf(recents, 'profile_totals')),
      profiles_truncated: truncated,
      ...(Object.keys(usage).length ? { profiles_usage: usage } : {}),
      ...(Object.keys(failed).length ? { profiles_failed: failed } : {})
    },
    cron: slice(cron),
    messaging: {
      ...slice(messaging),
      profile_totals: recordOf(fieldOf(messaging, 'profile_totals')),
      total: Number(fieldOf(messaging, 'total')) || rowsOf(messaging).length
    },
    ...(Object.keys(storage).length ? { storage } : {}),
    errors: []
  }
}
