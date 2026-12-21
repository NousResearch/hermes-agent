import { type ResolvedOwner, setTtsLease } from '@/hermes'

// The desktop's speech-output toggles — "Read replies aloud" and voice
// conversation mode — are the user telling us TTS is about to be needed (or no
// longer is). The backend turns that into engine lifecycle: acquiring a lease
// pre-loads the configured provider (a local piper/kittentts model, a lazily
// installed SDK) so the first spoken reply starts hot instead of paying the load
// as dead air; releasing the last lease unloads resident local models.
//
// This module is the renderer's single choke point for that signal. It dedupes
// (several composers/tiles observe the same toggle), serializes per lease so a
// fast on→off→on can't be reordered on the wire, and never surfaces failures —
// warm-up is an optimization; the toggle itself must not depend on it.

// Per-renderer id so two windows in conversation mode hold DISTINCT leases —
// window A ending its conversation must not release the engine window B is
// still speaking through. Read-aloud mirrors one config key shared by every
// window, so it deliberately uses one shared lease name.
const RENDERER_ID = Math.random().toString(36).slice(2, 10)

export const READ_ALOUD_LEASE = 'desktop:read-aloud'
export const CONVERSATION_LEASE = `desktop:conversation:${RENDERER_ID}`

interface LeaseIntent {
  active: boolean
  /** The agent the lease is for (omitted: the active route). */
  owner?: ResolvedOwner
}

// What the renderer last asked for per lease, and the agent the backend actually holds it on (set
// only once an acquire went out): a release, or an owner change, goes to that holder.
const requested = new Map<string, LeaseIntent>()
const holders = new Map<string, { owner?: ResolvedOwner }>()
const inFlight = new Map<string, Promise<void>>()

const ownerKey = (owner?: ResolvedOwner) => (owner ? JSON.stringify([owner.connectionId, owner.profile]) : null)

const sameIntent = (a: LeaseIntent | undefined, active: boolean, owner?: ResolvedOwner) =>
  a?.active === active && (!active || ownerKey(a.owner) === ownerKey(owner))

/** True while any speech-output lease is held (read-aloud or a conversation). */
export function anyTtsLeaseActive(): boolean {
  for (const intent of requested.values()) {
    if (intent.active) {
      return true
    }
  }

  return false
}

/**
 * Bring the backend's view of `lease` in line with `active`, for `owner` (the agent an acquire
 * warms; omitted: the active route). Idempotent: a repeat of the last requested state AND owner
 * is a no-op. A `false` with nothing held is skipped — releasing a lease we never held would only
 * churn the backend. A release goes to the agent that holds the lease; a new owner while held is a
 * release to the old one, then an acquire for the new one.
 */
export function syncTtsLease(lease: string, active: boolean, owner?: ResolvedOwner): Promise<void> {
  const last = requested.get(lease)

  if (last ? sameIntent(last, active, owner) : !active && !holders.has(lease)) {
    return inFlight.get(lease) ?? Promise.resolve()
  }

  requested.set(lease, { active, owner })

  const previous = inFlight.get(lease) ?? Promise.resolve()

  const next = previous
    .then(async () => {
      // Latest intent wins: if the toggle flipped (or moved agent) again while we were queued, the
      // newer call sends its own state and this one has nothing to say.
      if (!sameIntent(requested.get(lease), active, owner)) {
        return
      }

      const held = holders.get(lease)

      if (held && (!active || ownerKey(held.owner) !== ownerKey(owner))) {
        await setTtsLease(lease, false, held.owner)
        holders.delete(lease)
      }

      if (active && !holders.has(lease)) {
        await setTtsLease(lease, true, owner)
        holders.set(lease, { owner })
      }
    })
    .catch(() => {
      // Backend not up yet / older backend without the endpoint / warm-up
      // failure: forget what we asked for so the next flip retries honestly.
      if (sameIntent(requested.get(lease), active, owner)) {
        requested.delete(lease)
      }
    })
    .finally(() => {
      if (inFlight.get(lease) === next) {
        inFlight.delete(lease)
      }
    })

  inFlight.set(lease, next)

  return next
}

/** Test seam — forget every sent state. */
export function resetTtsLeasesForTests() {
  requested.clear()
  holders.clear()
  inFlight.clear()
}
