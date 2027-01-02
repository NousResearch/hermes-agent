// Multiplex-only, Desktop half: ONE `hermes serve` per HOST serves every
// profile, so a local profile never gets a backend process of its own.
//
// The PRIMARY attaches to the host's running gateway through
// `hermes gateway ensure` (local-gateway.ts). This module removes the other
// producer of local backend children: the per-profile backend pool.
// Every local profile now resolves onto the same host backend and carries its
// own `profile` on the wire — the server binds a SESSION to a profile home
// (`session.create {profile}` -> `profile_home`) and a sessionless RPC to the
// explicit `profile` argument (`tui_gateway/server.py::@_profile_scoped`), so
// one process genuinely serves N homes.
//
// Two things are deliberately NOT collapsed:
//   * `HERMES_DESKTOP_ISOLATED_BACKEND=1` — the escape hatch that gives this
//     app a private backend instead of the host's.
//   * Remote / SSH / Cloud backends — a DIFFERENT host. Its ownership proof
//     (`remote-lifecycle.ts` isolated_count === 1) is about that machine's
//     process, not ours, and stays pooled.
//
// Pure and dependency-injected so the decision tests without Electron.

/** Everything the collapse decision needs about one profile's routing. */
export interface HostBackendCollapseOptions {
  /** `HERMES_DESKTOP_ISOLATED_BACKEND=1`: this app wants its own backend. */
  isolated?: boolean
  /** This profile points at its own remote host (connection.json / SSH). */
  profileRemoteOverride?: boolean
  /** The primary profile's backend is itself a remote host. */
  primaryRemoteActive?: boolean
  /**
   * This request MUTATES state the server cannot profile-scope
   * (`connection-config.ts::unscopableMutatingRequest`). The pooled backend's
   * own `HERMES_HOME` is then the only scope there is, so the collapse must
   * not swallow it — and the spawn guard below must not refuse it.
   */
  unscopableRequest?: boolean
}

/**
 * True when a LOCAL profile shares the one host backend instead of spawning
 * its own. False keeps the legacy pooled descriptor — which, for a remote
 * route, never meant a local child in the first place.
 */
export function sharesHostBackend(opts: HostBackendCollapseOptions = {}): boolean {
  if (opts.isolated || opts.unscopableRequest) {
    return false
  }

  return !opts.profileRemoteOverride && !opts.primaryRemoteActive
}

/** Raised when something still tries to start a second local backend. */
export class SecondLocalBackendError extends Error {
  readonly poolKey: string

  constructor(poolKey: string) {
    super(
      `Refusing to start a second local Hermes backend for "${poolKey}": one backend serves every profile on this host. ` +
        'Set HERMES_DESKTOP_ISOLATED_BACKEND=1 for a private backend.'
    )
    this.name = 'SecondLocalBackendError'
    this.poolKey = poolKey
  }
}

/**
 * The single enforcement point for "never spawn a second backend".
 *
 * Routing is what normally prevents a pooled local spawn; this guard sits at
 * the one place a local `hermes serve` child is actually started, so a future
 * caller that reaches it through a path routing does not cover fails loudly
 * instead of quietly reintroducing a process per profile.
 */
export function assertNoSecondLocalBackend(poolKey: string, opts: HostBackendCollapseOptions = {}): void {
  if (sharesHostBackend(opts)) {
    throw new SecondLocalBackendError(poolKey)
  }
}

/**
 * A passive read (background tile reconcile, #103375) may only be served by a
 * backend that already exists: it never cold-starts a child and never
 * refreshes `lastActiveAt`, so an open-but-unviewed tile cannot keep the pool
 * saturated. Callers treat the rejection as "nothing to refresh yet".
 */
export function assertNotPassiveSpawn(passive: boolean, poolKey: string): void {
  if (passive) {
    throw new Error(`Passive read: no warm backend for "${poolKey}"`)
  }
}

interface WarmPoolEntry {
  connectionPromise: null | Promise<unknown>
}

const STILL_DIALING = Symbol('still dialing')

/**
 * The descriptor a passive read of one agent on a saved machine may use, or the refusal above.
 *
 * The pool is keyed by machine AND agent (`conn:studio::research`), so a machine that is up and
 * warm for `default` would refuse a passive read of every other agent. A URL or Cloud machine is
 * one gateway that serves all its agents, scoped per request by `?profile=` (`sharedRemote`): any
 * warm connection of that machine answers for the agent asked. Nothing is dialed: a machine with
 * nothing warm is still refused. An SSH connection owns one tunnel per agent and is not shared here.
 *
 * A pool entry exists from the moment its dial starts. One still dialing is not warm: it is skipped,
 * never awaited, so a slow dial to one agent cannot hold a lookup. The race below tells the two apart:
 * a settled promise wins it, a pending one loses to the marker. No `.catch()` on the promise before
 * the race; the extra tick would let the marker win against a warm connection too.
 */
export async function passiveSiblingOrRefuse<T extends { sharedRemote?: boolean }>(
  pool: ReadonlyMap<string, WarmPoolEntry>,
  machinePrefix: string,
  profile: string,
  poolKey: string
): Promise<T & { profile: string }> {
  for (const [key, entry] of pool) {
    if (!key.startsWith(machinePrefix) || !entry.connectionPromise) {
      continue
    }

    let warm: null | T | typeof STILL_DIALING

    try {
      warm = (await Promise.race([entry.connectionPromise, Promise.resolve(STILL_DIALING)])) as typeof warm
    } catch {
      continue
    }

    if (warm !== STILL_DIALING && warm?.sharedRemote) {
      return { ...warm, profile }
    }
  }

  return assertNotPassiveSpawn(true, poolKey) as never
}
