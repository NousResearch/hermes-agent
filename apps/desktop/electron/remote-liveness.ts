import { isMissingHealthEndpointError } from './backend-health'
import {
  createDispatchProbeOwner,
  type CurrentDispatchRequest,
  type DispatchProbeOwner,
  lastDispatchAnswer,
  recordDispatchAnswer,
  shareDispatchProbe
} from './pooled-dispatch-policy'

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
  connectionId?: null | string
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

export interface RemoteRevalidationRunOptions {
  /** Return false once the in-flight task belongs to a stale route/descriptor. */
  isCurrent?: () => boolean
}

interface RemoteRevalidationFlight {
  isCurrent?: () => boolean
  pending: Promise<unknown>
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
  readonly #inflightByConnection = new WeakMap<object, RemoteRevalidationFlight>()

  run<T>(connection: object, task: () => Promise<T>, options?: RemoteRevalidationRunOptions): Promise<T> {
    const existing = this.#inflightByConnection.get(connection)

    if (existing && (!existing.isCurrent || existing.isCurrent())) {
      return existing.pending as Promise<T>
    }

    const pending = Promise.resolve().then(task)
    const flight: RemoteRevalidationFlight = { isCurrent: options?.isCurrent, pending }

    const clear = () => {
      if (this.#inflightByConnection.get(connection) === flight) {
        this.#inflightByConnection.delete(connection)
      }
    }

    this.#inflightByConnection.set(connection, flight)
    // Clean up on both outcomes without creating an unhandled rejected branch.
    void pending.then(clear, clear)

    return pending
  }

  invalidate(connection: object, expected?: Promise<unknown>): void {
    const existing = this.#inflightByConnection.get(connection)

    if (existing && (!expected || existing.pending === expected)) {
      this.#inflightByConnection.delete(connection)
    }
  }
}

interface EnsureHealthyPooledRemoteBackendForDispatchOptions<TConnection extends RemoteConnectionDescriptor> {
  connectionPromise: Promise<TConnection>
  /** Pause before the confirmation probe; injectable so tests need not sleep. */
  confirmDelay?: () => Promise<void>
  /** Coalesces concurrent same-descriptor dispatches for shareable routes. */
  coordinator?: RemoteRevalidationCoordinator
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
export class InconclusiveDispatchProbeError extends Error {
  constructor(readonly detail: string, timeoutMs: number, cause: unknown) {
    super(
      `${detail}; the dispatch budget cut the confirmation to ${timeoutMs}ms, keeping descriptor while a full-window confirmation runs.`,
      { cause }
    )
  }
}

async function probeDescriptorHealth(
  currentRequest: CurrentDispatchRequest,
  options: { timeoutMs: number; freshSocket?: boolean }
): Promise<void> {
  const request = (path: string) => {
    const probe = currentRequest()

    if (!probe) {
      throw new Error('Remote backend descriptor is no longer current.')
    }

    return probe(path, options)
  }

  try {
    await request('/api/health')
  } catch (healthError) {
    // A remote that predates /api/health would otherwise 404 every dispatch,
    // retire the tunnel and reconnect forever; the boot probe falls back the
    // same way (backend-health.ts).
    if (!isMissingHealthEndpointError(healthError)) {
      throw healthError
    }

    await request('/api/status')
  }
}

const sleepBeforeConfirm = () => new Promise<void>(resolve => setTimeout(resolve, POOLED_DISPATCH_PROBE_RETRY_DELAY_MS))

// One full-window verdict per cached descriptor until another probe answers.
const outOfBudgetConfirmations = new WeakMap<
  object,
  { answeredBefore: number; owner: DispatchProbeOwner; verdict: Promise<void> }
>()

/**
 * Finish the verdict an inconclusive dispatch could not: one fresh-socket
 * probe with the full liveness window, detached from the caller's deadline.
 * It answering keeps the descriptor; it failing too retires it (identity
 * checked, so a replacement is never torn down), and the next dispatch
 * rebuilds. Without this a forward that never answers stays cached while
 * every dispatch fails inconclusive against it.
 */
function confirmOutsideDispatchBudget<TConnection extends RemoteConnectionDescriptor>({
  connectionPromise,
  detail,
  log,
  owner,
  retire
}: Pick<
  EnsureHealthyPooledRemoteBackendForDispatchOptions<TConnection>,
  'connectionPromise' | 'log' | 'retire'
> & { owner: DispatchProbeOwner; detail: string }): void {
  const existing = outOfBudgetConfirmations.get(connectionPromise)
  const answeredBefore = lastDispatchAnswer(connectionPromise)

  if (owner.key && existing?.answeredBefore === answeredBefore && existing.owner.isCurrent()) {
    return
  }

  const verdict = shareDispatchProbe(
    'fullWindow',
    owner,
    currentRequest =>
      probeDescriptorHealth(currentRequest, { timeoutMs: POOLED_REMOTE_DISPATCH_PROBE_TIMEOUT_MS, freshSocket: true }),
    answeredBefore
  )
    .then(
      () => {
        if (owner.isCurrent()) {
          recordDispatchAnswer(connectionPromise, owner)
        }
        log?.(
          `Pooled remote dispatch probe inconclusive (${detail}) but a full-window confirmation answered; keeping descriptor.`
        )
      },
      async (error: unknown) => {
        if (lastDispatchAnswer(connectionPromise) > owner.generation) {
          log?.(
            `Pooled remote full-window confirmation failed (${describeProbeFailure(error)}) after a newer dispatch probe answered; keeping descriptor.`
          )

          return
        }

        if (owner.isCurrent()) {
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
    .finally(() => {
      if (outOfBudgetConfirmations.get(connectionPromise)?.verdict === verdict) {
        outOfBudgetConfirmations.delete(connectionPromise)
      }
    })

  if (owner.key) {
    outOfBudgetConfirmations.set(connectionPromise, { answeredBefore, owner, verdict })
  }
}

async function probeForDispatch<TConnection extends RemoteConnectionDescriptor>(
  currentRequest: CurrentDispatchRequest,
  options: EnsureHealthyPooledRemoteBackendForDispatchOptions<TConnection>
): Promise<void> {
  const { confirmDelay = sleepBeforeConfirm, log, now = Date.now } = options
  const startedAt = now()

  try {
    await probeDescriptorHealth(currentRequest, { timeoutMs: POOLED_REMOTE_DISPATCH_PROBE_TIMEOUT_MS })
  } catch (firstError) {
    if (isConnectionRefused(firstError) || !currentRequest()) {
      throw firstError
    }

    await confirmDelay()

    const remainingMs = POOLED_REMOTE_DISPATCH_BUDGET_MS - (now() - startedAt)

    const timeoutMs = Math.min(
      POOLED_REMOTE_DISPATCH_PROBE_TIMEOUT_MS,
      Math.max(POOLED_DISPATCH_CONFIRM_MIN_TIMEOUT_MS, remainingMs)
    )

    const confirmStartedAt = now()

    try {
      await probeDescriptorHealth(currentRequest, { timeoutMs, freshSocket: true })
    } catch (confirmError) {
      const detail = `${describeProbeFailure(firstError)}; confirmation on a fresh socket: ${describeProbeFailure(confirmError)}`
      const budgetCut = timeoutMs < POOLED_REMOTE_DISPATCH_PROBE_TIMEOUT_MS

      if (budgetCut && !isConnectionRefused(confirmError) && now() - confirmStartedAt >= timeoutMs) {
        throw new InconclusiveDispatchProbeError(detail, timeoutMs, confirmError)
      }

      throw new Error(detail, { cause: confirmError })
    }

    log?.(
      `Pooled remote dispatch probe missed (${describeProbeFailure(firstError)}) but a fresh-socket confirmation answered; keeping descriptor.`
    )
  }
}

/**
 * Share only the health check for an equivalent authenticated route. Each caller still
 * owns the verdict for its exact cached descriptor, including late failures.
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
 * installed by another caller. Pass `coordinator` to single-flight concurrent
 * dispatches for shareable routes (static token / SSH) while keeping OAuth and
 * local native descriptors uncoalesced and invalidating stale flights before
 * re-entering `reconnect()` after an in-place route change.
 */
export async function ensureHealthyPooledRemoteBackendForDispatch<TConnection extends RemoteConnectionDescriptor>(
  options: EnsureHealthyPooledRemoteBackendForDispatchOptions<TConnection>
): Promise<TConnection> {
  const { connectionPromise, coordinator, currentConnectionPromise, log, reconnect, retire } = options
  const isCached = () => currentConnectionPromise() === connectionPromise

  const coordinate = (
    isFlightCurrent: () => boolean,
    run: (release?: () => void) => Promise<TConnection>
  ): Promise<TConnection> => {
    if (!coordinator) {
      return run()
    }

    let active = true
    let flightPromise: Promise<TConnection> | undefined

    const release = () => {
      active = false

      if (flightPromise) {
        coordinator.invalidate(connectionPromise, flightPromise)
      }
    }

    flightPromise = coordinator.run(connectionPromise, () => run(release), {
      isCurrent: () => active && isFlightCurrent()
    })

    return flightPromise
  }

  const retireAndReconnect = (error: unknown): Promise<TConnection> => {
    if (!isCached()) {
      return reconnect()
    }

    return coordinate(isCached, async release => {
      if (!isCached()) {
        release?.()

        return reconnect()
      }

      await retire(error)
      release?.()

      return reconnect()
    })
  }

  let connection: TConnection

  try {
    connection = await connectionPromise
  } catch (error) {
    return retireAndReconnect(error)
  }

  if (!isCached()) {
    return reconnect()
  }

  if (!connection) {
    return retireAndReconnect(new Error('Remote backend descriptor is unavailable.'))
  }

  const owner = createDispatchProbeOwner(connection, isCached, options.probe)

  const validate = async (release?: () => void): Promise<TConnection> => {
    const answeredBefore = lastDispatchAnswer(connectionPromise)

    try {
      await shareDispatchProbe('dispatch', owner, currentRequest => probeForDispatch(currentRequest, options), answeredBefore)
    } catch (error) {
      if (!owner.isCurrent()) {
        release?.()

        return reconnect()
      }

      // A concurrent OAuth session proved liveness, not this caller's authorization.
      if (lastDispatchAnswer(connectionPromise) > owner.generation) {
        throw error
      }

      if (error instanceof InconclusiveDispatchProbeError) {
        confirmOutsideDispatchBudget({ connectionPromise, owner, log, retire, detail: error.detail })
        log?.(`Pooled remote dispatch probe inconclusive (${error.message})`)

        throw error
      }

      await retire(error)
      release?.()

      return reconnect()
    }

    if (!owner.isCurrent()) {
      release?.()

      return reconnect()
    }

    recordDispatchAnswer(connectionPromise, owner)

    return connection
  }

  // Only shareable routes (static token / SSH) coalesce per cached promise in the
  // coordinator. OAuth resolves cookies/bearer tokens at request time (login, logout,
  // or rotation can change auth without replacing connectionPromise), and local
  // native gateway grants stay excluded as well.
  if (!owner.key) {
    return validate()
  }

  return coordinate(owner.isCurrent, validate)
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
}

export interface RevalidatePooledRemoteBackendsOptions<TConnection extends RemoteConnectionDescriptor> {
  entries: Iterable<[string, PooledRemoteEntry<TConnection>]>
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
 * Entries share the primary's failure policy, keyed per base URL, so a profile
 * pointing at the same host as another does not burn the streak twice as fast.
 */
export async function revalidatePooledRemoteBackends<TConnection extends RemoteConnectionDescriptor>({
  entries,
  force = false,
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

  await Promise.all(
    remotes.map(async ([profile, entry]) => {
      const baseUrl = String(entry.remoteBaseUrl).replace(/\/+$/, '')

      if (force) {
        log(`Forced revalidation for pooled remote backend "${profile}"; dropping cached descriptor.`)
        tracker.recordSuccess(baseUrl)
        await stopBackend(profile)
        dropped.push(profile)

        return
      }

      try {
        if (!entry.connectionPromise) {
          throw new Error('Remote backend descriptor is unavailable.')
        }

        const connection = await entry.connectionPromise
        await probe(connection, '/api/status', { timeoutMs: REMOTE_LIVENESS_TIMEOUT_MS })
        tracker.recordSuccess(baseUrl)
      } catch {
        const failure = tracker.recordFailure(baseUrl)

        if (!failure.shouldReset) {
          log(
            `Pooled remote backend for profile "${profile}" failed liveness probe (${failure.failures}/${REMOTE_LIVENESS_FAILURE_LIMIT}); keeping descriptor for retry.`
          )

          return
        }

        log(`Pooled remote backend for profile "${profile}" failed liveness probe; dropping stale descriptor.`)
        await stopBackend(profile)
        dropped.push(profile)
      }
    })
  )

  return { dropped }
}

export interface RevalidateSuspectPooledRemoteBackendsOptions<TConnection extends RemoteConnectionDescriptor> {
  entries: Iterable<[string, PooledRemoteEntry<TConnection>]>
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
      const baseUrl = String(entry.remoteBaseUrl).replace(/\/+$/, '')

      try {
        if (!entry.connectionPromise) {
          throw new Error('Remote backend descriptor is unavailable.')
        }

        const connection = await entry.connectionPromise
        await probe(connection, '/api/status', { timeoutMs: REMOTE_LIVENESS_TIMEOUT_MS })
        tracker.recordSuccess(baseUrl)

        return
      } catch (probeError) {
        log(
          `Pooled remote backend "${poolKey}" failed its post-resume probe (${probeError instanceof Error ? probeError.message : String(probeError)}); rebuilding tunnel.`
        )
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
      tracker.recordSuccess(baseUrl)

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
