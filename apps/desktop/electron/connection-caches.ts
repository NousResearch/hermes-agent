/**
 * Main-process caches keyed by connection id.
 *
 * Every entry here answers "what is at connection <id>", so it is only valid while that id keeps
 * pointing at the same machine. Two lifecycle events break that: removing a connection (ids are
 * recycled label slugs — `connectionIdForLabel` suffixes only against CURRENTLY taken ids, so
 * re-adding "Mac mini" gets `mac-mini` back) and editing its dial material (same id, new host).
 * Neither used to evict, and `shouldRetrySshInventory` never retries a cached success, so the old
 * machine's profile list stayed authoritative for the rest of the app session.
 *
 * They live in one module so that invariant has somewhere to be stated — and tested — instead of
 * being three loose `Map`s in main.ts.
 */

/** Last known profile list per ssh connection (reused so switching back to local doesn't empty Bot Mode). */
export const sshRosterCache = new Map<string, string[]>()

/** When the ssh inventory probe last ran, for the retry backoff. */
export const sshInventoryAttemptedAt = new Map<string, number>()

/**
 * Stable backend identity per connection (the `install_id` its /api/status reports; absent on
 * older backends). TTL-cached because enumeration runs on the ~5s Bot Mode roster poll.
 */
export const connectionInstallIds = new Map<string, { id?: string; ts: number }>()

/** The newest ssh read per connection. Forgotten with the other caches when the id names another machine. */
const sshReads = new Map<string, symbol>()

/** Start an ssh read, before the machine is dialled. The answer tells whether its result still counts: the
 *  connection was neither pointed elsewhere nor read again since. */
export function startSshRead(connectionId: string): () => boolean {
  const token = Symbol(connectionId)
  sshReads.set(connectionId, token)

  return () => sshReads.get(connectionId) === token
}

/**
 * Read an ssh machine's agents over an open session, and `announce` when they are new or different: a roster
 * asked for while this read ran was answered with the placeholder agent, and nothing else would ask again.
 */
export async function readSshInventory(
  connectionId: string,
  read: {
    isCurrent: () => boolean
    profiles: () => Promise<string[]>
    installId: () => Promise<string | undefined>
    announce: () => void
  }
): Promise<void> {
  const profiles = await read.profiles()

  if (!read.isCurrent()) {
    return
  }

  const known = sshRosterCache.get(connectionId)

  // An empty answer is not an inventory: the next probe retries.
  if (profiles.length > 0) {
    sshRosterCache.set(connectionId, profiles)
  }

  try {
    // Backend identity, on the session we already have open: without it an ssh connection has no
    // install id at all, so two addresses for one machine never collapse into one roster row
    // (#88828 wired this for remote/local only, through /api/status).
    const id = await read.installId()

    if (read.isCurrent()) {
      connectionInstallIds.set(connectionId, { id, ts: Date.now() })
    }
  } finally {
    // Last, so the roster asked for next has both.
    if (read.isCurrent() && profiles.length > 0 && known?.join('\n') !== profiles.join('\n')) {
      read.announce()
    }
  }
}

/** Last logged roster failure per connection, so repeat polls do not spam the log. */
export const rosterSourceErrors = new Map<string, string>()

/** Overload backoff state per remote connection, cleared when the connection is edited or removed. */
export interface RosterSourceCooldown {
  coolUntil: number
  error: string
  failCount: number
}

export const rosterSourceCooldowns = new Map<string, RosterSourceCooldown>()

const CONNECTION_SCOPED_CACHES: Map<string, unknown>[] = [
  sshRosterCache,
  sshInventoryAttemptedAt,
  connectionInstallIds,
  rosterSourceErrors,
  rosterSourceCooldowns,
  sshReads
]

/**
 * Forget everything cached about a connection id. Call whenever that id stops naming the machine
 * it named — it is removed, or its dial material changes — so the next probe re-learns from the
 * live target instead of serving the previous one.
 */
export function evictConnectionCaches(connectionId: string): void {
  const id = String(connectionId || '')

  if (!id) {
    return
  }

  for (const cache of CONNECTION_SCOPED_CACHES) {
    cache.delete(id)
  }

  for (const listener of evictionListeners) {
    listener(id)
  }
}

const evictionListeners = new Set<(connectionId: string) => void>()

/** State kept outside this module that is also about "the machine at <id>" (a user's per-agent settings). */
export function onConnectionEvicted(listener: (connectionId: string) => void): () => void {
  evictionListeners.add(listener)

  return () => evictionListeners.delete(listener)
}
