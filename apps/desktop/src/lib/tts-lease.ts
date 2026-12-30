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

// One rule keeps the queue honest: every call takes the next revision, and its queued step acts
// only while that revision is still the latest, re-checked after every await. The only shared
// state is the agent the backend holds each lease on, changed only by a request that succeeded:
// a release, or a newer owner, goes to that holder.
const holders = new Map<string, { owner?: ResolvedOwner }>()
const latest = new Map<string, number>()
// Each lease's latest requested state, for anyTtsLeaseActive only: a holder kept after a failed
// release (for the next call to retry) is not speech output the renderer still wants.
const requested = new Map<string, boolean>()
const inFlight = new Map<string, Promise<void>>()
let revision = 0

const ownerKey = (owner?: ResolvedOwner) => (owner ? JSON.stringify([owner.connectionId, owner.profile]) : null)

/** True while any speech-output lease's latest request is on (read-aloud or a conversation). */
export function anyTtsLeaseActive(): boolean {
  for (const active of requested.values()) {
    if (active) {
      return true
    }
  }

  return false
}

/**
 * Bring the backend's view of `lease` in line with `active`, for `owner` (the agent an acquire
 * warms; omitted: the active route). Only the latest call's state reaches the wire: a lease that
 * already matches is left alone (so repeats are free), a `false` with nothing held sends nothing,
 * and a new owner while held is a release to the holder, then an acquire for the new owner.
 * Failures send nothing more; the next call retries from the holder.
 */
export function syncTtsLease(lease: string, active: boolean, owner?: ResolvedOwner): Promise<void> {
  const mine = ++revision
  latest.set(lease, mine)
  requested.set(lease, active)
  const current = () => latest.get(lease) === mine

  const step = async () => {
    const held = holders.get(lease)

    if (held && (!active || ownerKey(held.owner) !== ownerKey(owner))) {
      await setTtsLease(lease, false, held.owner)
      holders.delete(lease)

      if (!current()) {
        return
      }
    }

    if (active && !holders.has(lease)) {
      await setTtsLease(lease, true, owner)
      holders.set(lease, { owner })
    }
  }

  const previous = inFlight.get(lease) ?? Promise.resolve()

  const next = previous
    .then(() => (current() ? step() : undefined))
    // Backend not up yet / older backend without the endpoint / warm-up failure: the holder is
    // unchanged, so the next call (or a newer one already queued) retries from it. The latest
    // request is forgotten (as main did), so a failed acquire does not read as speech output.
    .catch(() => {
      if (current()) {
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

/** Test seam — forget every lease. */
export function resetTtsLeasesForTests() {
  holders.clear()
  latest.clear()
  requested.clear()
  inFlight.clear()
}
