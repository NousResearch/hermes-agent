import { createHash } from 'node:crypto'

import { isMissingHealthEndpointError } from './backend-health'

export const REMOTE_LIVENESS_TIMEOUT_MS = 10_000
// Dispatch is synchronous user intent: a cached descriptor must prove its
// forwarded endpoint is alive before it can be returned. Probe cheap
// /api/health — not /api/status, whose cold payload (gateway probe, topology,
// state.db session count) on a fresh SSH forward routinely runs seconds — and
// reuse the background liveness budget so a quiet-box cold-start (~6-8s) can
// finish instead of failing the probe and kicking off a reconnect storm.
export const POOLED_REMOTE_DISPATCH_PROBE_TIMEOUT_MS = REMOTE_LIVENESS_TIMEOUT_MS
// Pause before the one confirmation probe a failed dispatch probe gets. Short
// enough that a genuinely dead descriptor still fails fast; long enough for a
// stalled pooled socket or a busy backend to stop being the answer.
export const POOLED_DISPATCH_PROBE_RETRY_DELAY_MS = 1_500
// Wall-clock cap on the whole gate (probe + pause + confirmation). The
// renderer bounds the IPC that waits on it (a WebSocket URL mint) at 20s
// (RECONNECT_ATTEMPT_TIMEOUT_MS in src/lib/with-timeout.ts), so a confirmation
// that answers must land inside that window, with room left for the mint.
// It is timed from the resolved descriptor (an SSH bring-up before that is
// not the gate's), and the confirmation never gets less than a real liveness
// window: a short caller deadline must not read as a dead backend.
export const POOLED_REMOTE_DISPATCH_BUDGET_MS = 17_000
export const POOLED_DISPATCH_CONFIRM_MIN_TIMEOUT_MS = 5_000
export const REMOTE_LIVENESS_FAILURE_LIMIT = 3
// Even at the capped retry path, consecutive liveness observations are at most
// about 48s apart (ticket mint + socket open + backoff + the next status probe).
// One minute keeps a continuous outage together without carrying old failures.
export const REMOTE_LIVENESS_FAILURE_WINDOW_MS = 60_000
// Pooled remote backends are probed from the renderer's reconnect IPC, which
// fires on a minutes-long cadence once the primary connection is healthy — far
// beyond REMOTE_LIVENESS_FAILURE_WINDOW_MS. With the primary's 60s window a
// dead pooled descriptor's failure streak resets on every tick, the drop path
// is never reached, and the pool serves the dead descriptor until app restart
// (every call fails with ECONNRESET). A successful probe still clears the
// streak via recordSuccess(), so a wide window cannot produce false drops.
export const REMOTE_POOLED_LIVENESS_FAILURE_WINDOW_MS = 15 * 60_000

export interface RemoteLivenessFailure {
  failures: number
  shouldReset: boolean
}

interface RemoteConnectionDescriptor {
  baseUrl?: null | string
  mode?: null | string
}

export interface RemoteRevalidateOptions {
  connectionId?: null | string
  force?: boolean
  primary?: boolean
}

export interface RevalidateRemoteConnectionOptions<TConnection extends RemoteConnectionDescriptor> {
  connectionPromise: Promise<TConnection>
  currentConnectionPromise: () => null | Promise<TConnection>
  /** Explicit auth-failure recovery: drop the cached remote descriptor without trusting public /api/status. */
  force?: boolean
  /** With `force`: false when the cached primary belongs to a different machine than the one being recovered. */
  matchesForcedTarget?: (connection: TConnection) => boolean
  log: (message: string) => void
  probe: (connection: TConnection, path: string, options: { timeoutMs: number }) => Promise<unknown>
  resetConnection: () => void
  tracker: RemoteLivenessTracker
}

export interface RemoteRevalidationResult {
  ok: true
  rebuilt: boolean
}

/**
 * Coalesces revalidation work for one cached connection promise.
 *
 * Every Desktop BrowserWindow owns a renderer gateway loop. When several
 * windows observe the same disconnect they can all ask the Electron main
 * process to revalidate the shared primary connection at once. Those calls
 * must count as one probe, not several consecutive failures.
 */
export class RemoteRevalidationCoordinator {
  readonly #inflightByConnection = new WeakMap<object, Promise<unknown>>()

  run<T>(connection: object, task: () => Promise<T>): Promise<T> {
    const existing = this.#inflightByConnection.get(connection) as Promise<T> | undefined

    if (existing) {
      return existing
    }

    const pending = Promise.resolve().then(task)

    const clear = () => {
      if (this.#inflightByConnection.get(connection) === pending) {
        this.#inflightByConnection.delete(connection)
      }
    }

    this.#inflightByConnection.set(connection, pending)
    // Clean up on both outcomes without creating an unhandled rejected branch.
    void pending.then(clear, clear)

    return pending
  }
}

interface EnsureHealthyPooledRemoteBackendForDispatchOptions<TConnection extends RemoteConnectionDescriptor> {
  connectionPromise: Promise<TConnection>
  /** Pause before the confirmation probe; injectable so tests need not sleep. */
  confirmDelay?: () => Promise<void>
  currentConnectionPromise: () => null | Promise<TConnection>
  /** Receives the "first probe missed, confirmation answered" line. */
  log?: (message: string) => void
  now?: () => number
  probe: (
    connection: TConnection,
    path: string,
    options: { timeoutMs: number; freshSocket?: boolean }
  ) => Promise<unknown>
  reconnect: () => Promise<TConnection>
  retire: (error: unknown) => Promise<void> | void
}

/**
 * One line for a probe failure: the message plus the `cause` and errno Node
 * wraps underneath, so desktop.log tells a stalled socket ("socket hang up;
 * errno ECONNRESET") from a timeout or a refused forward.
 */
export function describeProbeFailure(error: unknown): string {
  if (!(error instanceof Error)) {
    return String(error)
  }

  const parts = new Set([error.message])
  const { cause, code } = error as Error & { cause?: unknown; code?: unknown }

  if (cause instanceof Error && cause.message) {
    parts.add(`cause: ${cause.message}`)
  }

  if (typeof code === 'string' && code) {
    parts.add(`errno ${code}`)
  }

  return [...parts].join('; ')
}

// Nothing listens on the forward's local port any more: the tunnel is gone,
// so there is no live stream to protect and no point confirming. Only the
// transport can say so (the socket error's errno, or a wrapper's cause): an
// HTTP response came through a live forward, whatever its body quotes.
function isConnectionRefused(error: unknown): boolean {
  const { cause, code } = (error ?? {}) as { cause?: { code?: unknown }; code?: unknown }

  return code === 'ECONNREFUSED' || cause?.code === 'ECONNREFUSED'
}

/**
 * The dispatch gate could not decide: the confirmation ran into a deadline the
 * gate's budget cut short of a full liveness window. That is the budget, not
 * the backend, so the descriptor (and every turn streaming over its forward)
 * is kept; only this dispatch fails, and the caller's next attempt probes again.
 */
export class InconclusiveDispatchProbeError extends Error {}

async function probeDescriptorHealth<TConnection extends RemoteConnectionDescriptor>(
  probe: EnsureHealthyPooledRemoteBackendForDispatchOptions<TConnection>['probe'],
  connection: TConnection,
  options: { timeoutMs: number; freshSocket?: boolean }
): Promise<void> {
  try {
    await probe(connection, '/api/health', options)
  } catch (healthError) {
    // A remote that predates /api/health would otherwise 404 every dispatch,
    // retire the tunnel and reconnect forever; the boot probe falls back the
    // same way (backend-health.ts).
    if (!isMissingHealthEndpointError(healthError)) {
      throw healthError
    }

    await probe(connection, '/api/status', options)
  }
}

const sleepBeforeConfirm = () => new Promise<void>(resolve => setTimeout(resolve, POOLED_DISPATCH_PROBE_RETRY_DELAY_MS))

// One full-window verdict in flight per cached descriptor, however many
// dispatches come back inconclusive while it runs.
const outOfBudgetConfirmations = new WeakMap<object, Promise<void>>()
// Dispatch probes a descriptor answered. A detached confirmation that fails
// after a newer probe answered is stale (its own socket stalled), not a verdict.
const dispatchAnswers = new WeakMap<object, number>()

const answeredCount = (connectionPromise: object) => dispatchAnswers.get(connectionPromise) ?? 0

/**
 * Finish the verdict an inconclusive dispatch could not: one fresh-socket
 * probe with the full liveness window, detached from the caller's deadline.
 * It answering keeps the descriptor; it failing too retires it (identity
 * checked, so a replacement is never torn down), and the next dispatch
 * rebuilds. Without this a forward that never answers stays cached while
 * every dispatch fails inconclusive against it.
 */
function confirmOutsideDispatchBudget<TConnection extends RemoteConnectionDescriptor>({
  connection,
  connectionPromise,
  currentConnectionPromise,
  detail,
  log,
  probe,
  retire
}: Pick<
  EnsureHealthyPooledRemoteBackendForDispatchOptions<TConnection>,
  'connectionPromise' | 'currentConnectionPromise' | 'log' | 'probe' | 'retire'
> & { connection: TConnection; detail: string }): void {
  if (outOfBudgetConfirmations.has(connectionPromise)) {
    return
  }

  const answeredBefore = answeredCount(connectionPromise)

  const verdict = probeDescriptorHealth(probe, connection, {
    timeoutMs: POOLED_REMOTE_DISPATCH_PROBE_TIMEOUT_MS,
    freshSocket: true
  })
    .then(
      () =>
        log?.(
          `Pooled remote dispatch probe inconclusive (${detail}) but a full-window confirmation answered; keeping descriptor.`
        ),
      async (error: unknown) => {
        if (answeredCount(connectionPromise) !== answeredBefore) {
          log?.(
            `Pooled remote full-window confirmation failed (${describeProbeFailure(error)}) after a newer dispatch probe answered; keeping descriptor.`
          )

          return
        }

        if (currentConnectionPromise() === connectionPromise) {
          await retire(
            new Error(`${detail}; full-window confirmation: ${describeProbeFailure(error)}`, { cause: error })
          )
        }
      }
    )
    .catch((error: unknown) =>
      log?.(
        `Pooled remote descriptor could not be retired after a failed full-window confirmation (${describeProbeFailure(error)}).`
      )
    )
    .finally(() => outOfBudgetConfirmations.delete(connectionPromise))

  outOfBudgetConfirmations.set(connectionPromise, verdict)
}

/**
 * Gate dispatch through a cheap health probe of the exact cached descriptor.
 *
 * Retiring a descriptor tears down its SSH forward, which also carries every
 * running turn's WebSocket, so one missed probe must not be the verdict: the
 * first probe rides the shared keep-alive pool, where a stalled reused socket
 * or a busy backend reads as "socket hang up" / a timeout while the forward is
 * healthy (#131765). A miss gets ONE confirmation probe on a fresh socket
 * after a short pause; only a second failure (or a refused forward) retires.
 * A confirmation that only ran out a budget-shortened deadline is
 * inconclusive: the dispatch fails, the descriptor stays, and one full-window
 * confirmation outside the budget decides whether to retire it.
 * Dispatch still never receives a descriptor that did not answer.
 *
 * Identity checks prevent a late probe from tearing down a replacement
 * installed by another caller. The caller should single-flight this function
 * per cached promise so concurrent dispatches share one retire/reconnect.
 */
export async function ensureHealthyPooledRemoteBackendForDispatch<TConnection extends RemoteConnectionDescriptor>({
  confirmDelay = sleepBeforeConfirm,
  connectionPromise,
  currentConnectionPromise,
  log,
  now = Date.now,
  probe,
  reconnect,
  retire
}: EnsureHealthyPooledRemoteBackendForDispatchOptions<TConnection>): Promise<TConnection> {
  let connection: TConnection

  try {
    connection = await connectionPromise
    const startedAt = now()

    if (currentConnectionPromise() !== connectionPromise) {
      return reconnect()
    }

    try {
      await probeDescriptorHealth(probe, connection, { timeoutMs: POOLED_REMOTE_DISPATCH_PROBE_TIMEOUT_MS })
    } catch (firstError) {
      if (isConnectionRefused(firstError) || currentConnectionPromise() !== connectionPromise) {
        throw firstError
      }

      await confirmDelay()

      if (currentConnectionPromise() !== connectionPromise) {
        return reconnect()
      }

      const remainingMs = POOLED_REMOTE_DISPATCH_BUDGET_MS - (now() - startedAt)

      const timeoutMs = Math.min(
        POOLED_REMOTE_DISPATCH_PROBE_TIMEOUT_MS,
        Math.max(POOLED_DISPATCH_CONFIRM_MIN_TIMEOUT_MS, remainingMs)
      )

      const confirmStartedAt = now()

      try {
        await probeDescriptorHealth(probe, connection, { timeoutMs, freshSocket: true })
      } catch (confirmError) {
        const detail = `${describeProbeFailure(firstError)}; confirmation on a fresh socket: ${describeProbeFailure(confirmError)}`
        const budgetCut = timeoutMs < POOLED_REMOTE_DISPATCH_PROBE_TIMEOUT_MS

        if (budgetCut && !isConnectionRefused(confirmError) && now() - confirmStartedAt >= timeoutMs) {
          confirmOutsideDispatchBudget({
            connection,
            connectionPromise,
            currentConnectionPromise,
            detail,
            log,
            probe,
            retire
          })

          throw new InconclusiveDispatchProbeError(
            `${detail}; the dispatch budget cut the confirmation to ${timeoutMs}ms, keeping descriptor while a full-window confirmation runs.`,
            { cause: confirmError }
          )
        }

        throw new Error(detail, { cause: confirmError })
      }

      log?.(
        `Pooled remote dispatch probe missed (${describeProbeFailure(firstError)}) but a fresh-socket confirmation answered; keeping descriptor.`
      )
    }

    dispatchAnswers.set(connectionPromise, answeredCount(connectionPromise) + 1)
  } catch (error) {
    if (error instanceof InconclusiveDispatchProbeError) {
      log?.(`Pooled remote dispatch probe inconclusive (${error.message})`)

      throw error
    }

    if (currentConnectionPromise() === connectionPromise) {
      await retire(error)
    }

    return reconnect()
  }

  if (currentConnectionPromise() !== connectionPromise) {
    return reconnect()
  }

  return connection
}

/**
 * Tracks consecutive remote liveness failures independently per gateway.
 * A successful probe clears the streak, and reaching the limit consumes it so
 * a rebuilt connection starts from a clean state.
 */
export class RemoteLivenessTracker {
  readonly #failureLimit: number
  readonly #failureWindowMs: number
  readonly #failuresByBaseUrl = new Map<string, { failures: number; lastFailureAt: number }>()
  readonly #now: () => number

  constructor(
    failureLimit = REMOTE_LIVENESS_FAILURE_LIMIT,
    failureWindowMs = REMOTE_LIVENESS_FAILURE_WINDOW_MS,
    now: () => number = Date.now
  ) {
    if (!Number.isInteger(failureLimit) || failureLimit < 1) {
      throw new Error('Remote liveness failure limit must be a positive integer.')
    }

    if (!Number.isFinite(failureWindowMs) || failureWindowMs < 1) {
      throw new Error('Remote liveness failure window must be positive.')
    }

    this.#failureLimit = failureLimit
    this.#failureWindowMs = failureWindowMs
    this.#now = now
  }

  recordSuccess(baseUrl: string): void {
    this.#failuresByBaseUrl.delete(baseUrl)
  }

  recordFailure(baseUrl: string): RemoteLivenessFailure {
    const now = this.#now()
    const previous = this.#failuresByBaseUrl.get(baseUrl)
    const withinFailureWindow = previous && now - previous.lastFailureAt <= this.#failureWindowMs
    const failures = (withinFailureWindow ? previous.failures : 0) + 1
    const shouldReset = failures >= this.#failureLimit

    if (shouldReset) {
      this.#failuresByBaseUrl.delete(baseUrl)
    } else {
      this.#failuresByBaseUrl.set(baseUrl, { failures, lastFailureAt: now })
    }

    return { failures, shouldReset }
  }

  clear(): void {
    this.#failuresByBaseUrl.clear()
  }
}

export interface PooledRemoteEntry<TConnection extends RemoteConnectionDescriptor = RemoteConnectionDescriptor> {
  connectionPromise?: null | Promise<TConnection>
  process?: unknown
  remoteBaseUrl?: null | string
  /** Set by the producer only for multiple profiles sharing one authenticated host. */
  sharedProbeKey?: null | string
}

/** Called only by the URL/cloud registry producer, never by an independent SSH dial. */
export function registrySharedProbeKey(source: {
  id: string
  authMode?: unknown
  token?: unknown
  headers?: unknown
}): string {
  return createHash('sha256')
    .update(JSON.stringify([source.id, source.authMode, source.token, source.headers]))
    .digest('hex')
}

function pooledRemoteFailureKey(poolKey: string, entry: PooledRemoteEntry, share = true): string {
  const baseUrl = String(entry.remoteBaseUrl).replace(/\/+$/, '')
  const explicit = share && entry.sharedProbeKey

  return JSON.stringify(explicit ? ['shared', explicit, baseUrl] : ['pool', poolKey, baseUrl])
}

export interface RevalidatePooledRemoteBackendsOptions<TConnection extends RemoteConnectionDescriptor> {
  entries: Iterable<[string, PooledRemoteEntry<TConnection>]>
  /** Compare the captured entry with the live pool immediately before using a probe result. */
  isCurrentEntry?: (poolKey: string, entry: PooledRemoteEntry<TConnection>) => boolean
  /** Explicit auth-failure recovery: drop matching remote pooled descriptors without trusting public /api/status. */
  force?: boolean
  log: (message: string) => void
  /** Optional filter limiting which pooled keys are targeted when `force` is true. */
  matchKey?: (poolKey: string) => boolean
  probe: (connection: TConnection, path: string, options: { timeoutMs: number }) => Promise<unknown>
  stopBackend: (profile: string) => Promise<void> | void
  tracker: RemoteLivenessTracker
}

/**
 * Probe pooled REMOTE descriptors and drop the dead ones.
 *
 * A pooled entry is a cached descriptor with no child process, so nothing
 * signals its host's death. Without this the pool serves a descriptor for an
 * unreachable host indefinitely.
 *
 * One authenticated producer-owned host gets one observation per sweep.
 * Independent descriptors must not consume or clear each other's streaks
 * just because their base URLs happen to match.
 */
export async function revalidatePooledRemoteBackends<TConnection extends RemoteConnectionDescriptor>({
  entries,
  force = false,
  isCurrentEntry = () => true,
  log,
  matchKey,
  probe,
  stopBackend,
  tracker
}: RevalidatePooledRemoteBackendsOptions<TConnection>): Promise<{ dropped: string[] }> {
  const remotes = [...entries].filter(
    ([profile, entry]) => !entry.process && entry.remoteBaseUrl && (!force || !matchKey || matchKey(profile))
  )
  const dropped: string[] = []

  // Forced recovery is always per matching descriptor; never let a healthy
  // public status response or a grouped sibling override that selection.
  if (force) {
    await Promise.all(
      remotes.map(async ([poolKey, entry]) => {
        if (!isCurrentEntry(poolKey, entry)) {
          return
        }
        log(`Forced revalidation for pooled remote backend "${poolKey}"; dropping cached descriptor.`)
        tracker.recordSuccess(pooledRemoteFailureKey(poolKey, entry))
        tracker.recordSuccess(pooledRemoteFailureKey(poolKey, entry, false))
        await stopBackend(poolKey)
        dropped.push(poolKey)
      })
    )

    return { dropped }
  }

  const failed = async (failureKey: string, members: typeof remotes) => {
    const currentMembers = members.filter(([poolKey, entry]) => isCurrentEntry(poolKey, entry))

    if (!currentMembers.length) {
      return
    }

    const failure = tracker.recordFailure(failureKey)
    const representative = currentMembers[0][0]

    if (!failure.shouldReset) {
      log(
        `Pooled remote backend for profile "${representative}" failed liveness probe (${failure.failures}/${REMOTE_LIVENESS_FAILURE_LIMIT}); keeping descriptor for retry.`
      )
      return
    }

    log(`Pooled remote backend for profile "${representative}" failed liveness probe; dropping stale descriptor.`)
    const stopped = await Promise.all(
      currentMembers.map(async ([poolKey, entry]) => {
        // The stop callback deletes synchronously before its first await.
        if (!isCurrentEntry(poolKey, entry)) {
          return false
        }
        await stopBackend(poolKey)
        return true
      })
    )
    dropped.push(...currentMembers.filter((_, index) => stopped[index]).map(([poolKey]) => poolKey))
  }

  const groups = new Map<string, typeof remotes>()
  for (const [poolKey, entry] of remotes) {
    const key = pooledRemoteFailureKey(poolKey, entry)
    const group = groups.get(key) ?? []
    group.push([poolKey, entry])
    groups.set(key, group)
  }

  await Promise.all(
    [...groups].map(async ([failureKey, members]) => {
      // A missing/rejected promise is its own failure, not a representative
      // of other profiles. Independent hosts do not wait for this group.
      const resolved = await Promise.all(
        members.map(async ([poolKey, entry]) => {
          try {
            if (!entry.connectionPromise) {
              throw new Error('Remote backend descriptor is unavailable.')
            }

            const connection = await entry.connectionPromise

            if (!isCurrentEntry(poolKey, entry)) {
              return null
            }

            if (entry.sharedProbeKey) {
              tracker.recordSuccess(pooledRemoteFailureKey(poolKey, entry, false))
            }

            return { poolKey, entry, connection }
          } catch {
            await failed(pooledRemoteFailureKey(poolKey, entry, false), [[poolKey, entry]])
            return null
          }
        })
      )
      const available = resolved.filter(member => member !== null).filter(member => isCurrentEntry(member.poolKey, member.entry))
      const representative = available[0]

      if (!representative) {
        return
      }

      try {
        await probe(representative.connection, '/api/status', { timeoutMs: REMOTE_LIVENESS_TIMEOUT_MS })
        if (available.some(member => isCurrentEntry(member.poolKey, member.entry))) {
          tracker.recordSuccess(failureKey)
        }
      } catch {
        await failed(
          failureKey,
          available.map(member => [member.poolKey, member.entry])
        )
      }
    })
  )

  return { dropped }
}

export interface RevalidateSuspectPooledRemoteBackendsOptions<TConnection extends RemoteConnectionDescriptor> {
  entries: Iterable<[string, PooledRemoteEntry<TConnection>]>
  isCurrentEntry?: (poolKey: string, entry: PooledRemoteEntry<TConnection>) => boolean
  log: (message: string) => void
  probe: (connection: TConnection, path: string, options: { timeoutMs: number }) => Promise<unknown>
  /** Re-dial a retired pool key so the tunnel is rebuilt eagerly, not on the next click. */
  rebuild: (poolKey: string) => Promise<unknown>
  /** Tear down the dead descriptor (pool entry + SSH tunnel/master) for this key. */
  retire: (poolKey: string) => Promise<void> | void
  tracker: RemoteLivenessTracker
}

/**
 * Post-resume sweep of pooled REMOTE descriptors (#93910).
 *
 * After a sleep/wake or network restore every pooled SSH tunnel is suspect:
 * the SSH master died with the network, but the local forward's descriptor is
 * still cached. Unlike
 * the background policy in revalidatePooledRemoteBackends — which tolerates a
 * failure streak because transient blips are common in steady state — a
 * suspect descriptor that fails ONE bounded probe after resume is dead: retire
 * it immediately and rebuild, instead of serving "Gateway offline" through two
 * more failure rounds.
 *
 * Bounded by construction: one probe per remote entry per invocation, retire
 * and rebuild each awaited once; the caller coalesces invocations and applies
 * the resume holdoff, so there is no polling loop here. A failed retire skips
 * the rebuild (never dial on top of a descriptor that is still installed) and
 * a failed rebuild is logged and left for the renderer's normal reconnect
 * path — fail closed, never throw out of the sweep.
 */
export async function revalidateSuspectPooledRemoteBackends<TConnection extends RemoteConnectionDescriptor>({
  entries,
  isCurrentEntry = () => true,
  log,
  probe,
  rebuild,
  retire,
  tracker
}: RevalidateSuspectPooledRemoteBackendsOptions<TConnection>): Promise<{ rebuilt: string[]; retired: string[] }> {
  const remotes = [...entries].filter(([, entry]) => !entry.process && entry.remoteBaseUrl)
  const rebuilt: string[] = []
  const retired: string[] = []

  await Promise.all(
    remotes.map(async ([poolKey, entry]) => {
      const failureKey = pooledRemoteFailureKey(poolKey, entry)

      try {
        if (!entry.connectionPromise) {
          throw new Error('Remote backend descriptor is unavailable.')
        }

        const connection = await entry.connectionPromise
        if (!isCurrentEntry(poolKey, entry)) {
          return
        }

        await probe(connection, '/api/status', { timeoutMs: REMOTE_LIVENESS_TIMEOUT_MS })

        if (!isCurrentEntry(poolKey, entry)) {
          return
        }

        tracker.recordSuccess(failureKey)
        tracker.recordSuccess(pooledRemoteFailureKey(poolKey, entry, false))

        return
      } catch (probeError) {
        log(
          `Pooled remote backend "${poolKey}" failed its post-resume probe (${probeError instanceof Error ? probeError.message : String(probeError)}); rebuilding tunnel.`
        )
      }

      if (!isCurrentEntry(poolKey, entry)) {
        return
      }

      try {
        await retire(poolKey)
      } catch (retireError) {
        // The dead entry may still be installed; rebuilding on top of it could
        // double-dial one scope. Leave it — the dispatch-time probe retires it
        // on the next use.
        log(
          `Pooled remote backend "${poolKey}" could not be retired after resume (${retireError instanceof Error ? retireError.message : String(retireError)}); leaving descriptor for dispatch-time recovery.`
        )

        return
      }

      retired.push(poolKey)
      // The rebuilt tunnel must start from a clean failure state; stale
      // pre-sleep failures should not count against the fresh descriptor.
      tracker.recordSuccess(failureKey)
      tracker.recordSuccess(pooledRemoteFailureKey(poolKey, entry, false))

      try {
        await rebuild(poolKey)
        rebuilt.push(poolKey)
      } catch (rebuildError) {
        log(
          `Pooled remote backend "${poolKey}" could not be rebuilt after resume (${rebuildError instanceof Error ? rebuildError.message : String(rebuildError)}); renderer reconnect will retry.`
        )
      }
    })
  )

  return { rebuilt, retired }
}

/**
 * Post-resume verification of cached SSH mux transports (#178393). Evicts half-open masters while keeping healthy ones.
 * An eviction holds the scope's bootstrap drain: releasing the dead transport sends waiting requests straight to a
 * redial, which would otherwise pick up the connection still being closed and fail with "SSH connection is closed".
 */
export async function evictDeadSshConnectionsAfterResume<
  TState extends { ownershipId?: null | string; ssh?: { isAlive: (opts?: { verifyMux?: boolean }) => Promise<boolean> } },
  TPrimary extends RemoteConnectionDescriptor & { remoteIdentity?: null | string; remoteKind?: null | string }
>({
  bootstraps, connections, currentConnection, currentPrimaryPromise, discard, log, resetPrimary
}: {
  bootstraps: { cancelAndWait: (scope: string, work: () => Promise<void>) => Promise<void>; pending: { has: (scope: string) => boolean } }
  connections: Iterable<[string, TState]>
  currentConnection: (scope: string) => TState | undefined
  currentPrimaryPromise: () => null | Promise<TPrimary>
  discard: (scope: string, state: TState) => Promise<void>
  log: (message: string) => void
  resetPrimary: () => void
}): Promise<{ evicted: string[]; resetPrimary: boolean }> {
  const evicted: string[] = []
  const evictedOwnershipIds = new Set<string>()
  const primaryPromise = currentPrimaryPromise()

  await Promise.all(
    [...connections].filter(([scope, state]) => Boolean(state?.ssh) && !bootstraps.pending.has(scope)).map(async ([scope, state]) => {
      if (
        (await state.ssh!.isAlive({ verifyMux: true }).catch(() => false)) ||
        currentConnection(scope) !== state ||
        bootstraps.pending.has(scope)
      ) {
        return
      }
      log(`[ssh] cached control master for "${scope || 'primary'}" failed post-resume verification; evicting stale transport.`)
      try {
        await bootstraps.cancelAndWait(scope, () => discard(scope, state))
      } catch (error) {
        log(`[ssh] could not discard stale transport for "${scope || 'primary'}" after resume (${error instanceof Error ? error.message : String(error)}).`)
        return
      }
      evicted.push(scope)
      if (state.ownershipId) {
        evictedOwnershipIds.add(state.ownershipId)
      }
    })
  )

  let didResetPrimary = false
  if (evictedOwnershipIds.size > 0 && primaryPromise && currentPrimaryPromise() === primaryPromise) {
    const primary = await primaryPromise.catch(() => null)
    if (
      primary?.mode === 'remote' && primary.remoteKind === 'ssh' &&
      primary.remoteIdentity && evictedOwnershipIds.has(primary.remoteIdentity) &&
      currentPrimaryPromise() === primaryPromise
    ) {
      log('Primary SSH transport failed post-resume verification; resetting cached remote connection.')
      resetPrimary()
      didResetPrimary = true
    }
  }

  return { evicted, resetPrimary: didResetPrimary }
}

// macOS fires 'resume' and 'unlock-screen' near-simultaneously on wake, and a
// flapping Wi-Fi association can restore the network several times in a few
// seconds. One sweep per window is enough: the sweep itself probes every
// remote entry, and the renderer's revalidate IPC covers anything that dies
// later. Keep this comfortably above the dispatch probe timeout so overlapping
// signals can never queue back-to-back sweeps into a hot loop.
export const POWER_RESUME_REVALIDATION_HOLDOFF_MS = 15_000

export interface AttachPowerResumeRemoteRevalidationOptions {
  log: (message: string) => void
  now?: () => number
  // Method syntax (bivariant) so Electron's overloaded PowerMonitor.on
  // satisfies this structural seam while tests can pass a tiny fake.
  powerMonitor: { on(event: 'resume' | 'unlock-screen', listener: () => void): unknown }
  revalidate: () => Promise<unknown>
}

/**
 * Wire the suspect-pool sweep to the Electron powerMonitor seam (#93910).
 *
 * Returns the trigger so tests (and the network-restore nudge, if main ever
 * wants one) can drive the exact code path the events run. The trigger is a
 * plain function: holdoff first (one sweep per wake window, never a hot
 * loop), then a fire-and-forget revalidation whose rejection is logged and
 * swallowed — a broken sweep must never take down the resume handler or wedge
 * future wakes.
 */
export function attachPowerResumeRemoteRevalidation({
  log,
  now = Date.now,
  powerMonitor,
  revalidate
}: AttachPowerResumeRemoteRevalidationOptions): () => Promise<void> {
  let lastKickAt: null | number = null

  const trigger = async (): Promise<void> => {
    const at = now()

    if (lastKickAt !== null && at - lastKickAt < POWER_RESUME_REVALIDATION_HOLDOFF_MS) {
      return
    }

    lastKickAt = at

    try {
      await revalidate()
    } catch (error) {
      log(
        `Post-resume remote revalidation failed (${error instanceof Error ? error.message : String(error)}); will retry on the next wake or renderer reconnect.`
      )
    }
  }

  powerMonitor.on('resume', () => void trigger())
  powerMonitor.on('unlock-screen', () => void trigger())

  return trigger
}

/**
 * Probe the cached primary remote connection and apply the failure policy.
 * The caller owns single-flight coordination; identity checks here ensure an
 * old async result cannot mutate or reset a replacement connection.
 */
export async function revalidateRemoteConnection<TConnection extends RemoteConnectionDescriptor>({
  connectionPromise,
  currentConnectionPromise,
  force = false,
  matchesForcedTarget,
  log,
  probe,
  resetConnection,
  tracker
}: RevalidateRemoteConnectionOptions<TConnection>): Promise<RemoteRevalidationResult> {
  let connection: TConnection

  try {
    connection = await connectionPromise
  } catch {
    // The cached boot already rejected; its own recovery path will clear it.
    return { ok: true, rebuilt: false }
  }

  if (currentConnectionPromise() !== connectionPromise) {
    return { ok: true, rebuilt: false }
  }

  if (connection.mode !== 'remote' || !connection.baseUrl) {
    return { ok: true, rebuilt: false }
  }

  const baseUrl = connection.baseUrl.replace(/\/+$/, '')

  if (force) {
    if (matchesForcedTarget && !matchesForcedTarget(connection)) {
      return { ok: true, rebuilt: false }
    }

    log('Forced remote Hermes backend revalidation; dropping cached connection.')
    tracker.recordSuccess(baseUrl)
    resetConnection()

    return { ok: true, rebuilt: true }
  }

  try {
    await probe(connection, '/api/status', { timeoutMs: REMOTE_LIVENESS_TIMEOUT_MS })

    if (currentConnectionPromise() !== connectionPromise) {
      return { ok: true, rebuilt: false }
    }

    tracker.recordSuccess(baseUrl)

    return { ok: true, rebuilt: false }
  } catch {
    if (currentConnectionPromise() !== connectionPromise) {
      return { ok: true, rebuilt: false }
    }

    const failure = tracker.recordFailure(baseUrl)

    if (!failure.shouldReset) {
      log(
        `Cached remote Hermes backend failed liveness probe (${failure.failures}/${REMOTE_LIVENESS_FAILURE_LIMIT}); keeping connection for retry.`
      )

      return { ok: true, rebuilt: false }
    }

    log('Cached remote Hermes backend failed liveness probe; dropping stale connection.')
    resetConnection()

    return { ok: true, rebuilt: true }
  }
}
