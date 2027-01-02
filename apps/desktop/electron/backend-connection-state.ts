export interface RemoteRoute {
  mode: 'remote'
  source?: string
}

export type BackendConnectionAttempt<TConnection> = {
  generation: number
  promise: Promise<TConnection> | null
  /** The remote this attempt is dialling, once its route is chosen. */
  remote?: RemoteRoute
  /** Record that remote. Call it before the dial, which can take a minute. */
  onRemote: (source: string) => void
  signal: AbortSignal
}

export type BackendProcessOwner<TProcess> = {
  generation: number
  process: TProcess
}

interface PendingBackendStop<TProcess> {
  process: TProcess
  completion: Promise<void>
  failed: boolean
}

export interface BackendConnectionState<TProcess, TConnection> {
  startAttempt(): BackendConnectionAttempt<TConnection>
  setPromise(attempt: BackendConnectionAttempt<TConnection>, promise: Promise<TConnection>): boolean
  isCurrentAttempt(attempt: BackendConnectionAttempt<TConnection>): boolean
  assertCurrentAttempt(attempt: BackendConnectionAttempt<TConnection>): void
  attachProcess(attempt: BackendConnectionAttempt<TConnection>, process: TProcess): BackendProcessOwner<TProcess> | null
  claimProcess(
    attempt: BackendConnectionAttempt<TConnection>,
    process: TProcess,
    claim: (current: TProcess) => Promise<unknown>
  ): Promise<BackendProcessOwner<TProcess> | null>
  clearForCurrentProcess(owner: BackendProcessOwner<TProcess>): boolean
  clearPromiseForAttempt(attempt: BackendConnectionAttempt<TConnection>): boolean
  getProcess(): TProcess | null
  getPromise(): Promise<TConnection> | null
  getPendingPromise(): Promise<TConnection> | null
  /** What the current promise settled to; null while it is pending, failed or gone. */
  getConnection(): TConnection | null
  /** The remote the pending attempt is dialling; null once it settled, failed or was replaced. */
  getPendingRemote(): null | RemoteRoute
  invalidate(): TProcess | null
  stopProcess(stop: (current: TProcess) => Promise<void>): Promise<void>
}

export function createBackendConnectionState<TProcess, TConnection>(): BackendConnectionState<TProcess, TConnection> {
  let generation = 0
  let lifetime = new AbortController()
  let process: TProcess | null = null
  let promise: Promise<TConnection> | null = null
  let pendingPromise: Promise<TConnection> | null = null
  let pendingAttempt: BackendConnectionAttempt<TConnection> | null = null
  let settled: { connection: TConnection; promise: Promise<TConnection> } | null = null
  let stopping: PendingBackendStop<TProcess> | null = null

  function invalidate(): TProcess | null {
    const currentProcess = process
    const previous = lifetime
    lifetime = new AbortController()
    generation += 1
    process = null
    promise = null
    pendingPromise = null
    previous.abort()

    return currentProcess
  }

  return {
    startAttempt(): BackendConnectionAttempt<TConnection> {
      if (stopping) {
        throw new Error('The previous backend has not stopped. Retry its shutdown before starting a replacement.')
      }

      const attempt: BackendConnectionAttempt<TConnection> = {
        generation,
        promise: null,
        signal: lifetime.signal,
        onRemote: source => void (attempt.remote = { mode: 'remote', source })
      }

      return attempt
    },

    setPromise(attempt: BackendConnectionAttempt<TConnection>, nextPromise: Promise<TConnection>): boolean {
      if (attempt.generation !== generation) {
        return false
      }

      attempt.promise = nextPromise
      promise = nextPromise
      pendingPromise = nextPromise
      pendingAttempt = attempt

      void nextPromise.then(
        connection => {
          if (attempt.generation === generation && promise === nextPromise) {
            pendingPromise = null
            settled = { connection, promise: nextPromise }
          }
        },
        () => {
          if (attempt.generation === generation && promise === nextPromise) {
            pendingPromise = null
          }
        }
      )

      return true
    },

    isCurrentAttempt(attempt: BackendConnectionAttempt<TConnection>): boolean {
      return attempt.generation === generation
    },

    assertCurrentAttempt(attempt: BackendConnectionAttempt<TConnection>): void {
      if (attempt.generation !== generation) {
        throw new Error('Hermes backend start was superseded by a newer connection attempt.')
      }
    },

    attachProcess(
      attempt: BackendConnectionAttempt<TConnection>,
      nextProcess: TProcess
    ): BackendProcessOwner<TProcess> | null {
      if (attempt.generation !== generation) {
        return null
      }

      process = nextProcess

      return { generation, process: nextProcess }
    },

    async claimProcess(
      attempt: BackendConnectionAttempt<TConnection>,
      nextProcess: TProcess,
      claim: (current: TProcess) => Promise<unknown>
    ): Promise<BackendProcessOwner<TProcess> | null> {
      const owner = this.attachProcess(attempt, nextProcess)

      if (!owner) {
        return null
      }

      await claim(nextProcess)

      return owner.generation === generation && process === nextProcess ? owner : null
    },

    clearForCurrentProcess(owner: BackendProcessOwner<TProcess>): boolean {
      if (owner.generation !== generation || owner.process !== process) {
        return false
      }

      process = null
      promise = null
      pendingPromise = null

      return true
    },

    clearPromiseForAttempt(attempt: BackendConnectionAttempt<TConnection>): boolean {
      if (attempt.generation !== generation || (promise !== null && attempt.promise !== promise)) {
        return false
      }

      promise = null
      pendingPromise = null

      return true
    },

    getProcess(): TProcess | null {
      return process
    },

    getPromise(): Promise<TConnection> | null {
      return promise
    },

    getPendingPromise(): Promise<TConnection> | null {
      return pendingPromise
    },

    getConnection(): TConnection | null {
      return promise && settled?.promise === promise ? settled.connection : null
    },

    getPendingRemote(): null | RemoteRoute {
      return (pendingPromise && pendingAttempt?.remote) || null
    },

    invalidate,

    stopProcess(stop: (current: TProcess) => Promise<void>): Promise<void> {
      if (stopping && !stopping.failed) {
        return stopping.completion
      }

      const current = stopping?.process ?? invalidate()

      if (current === null) {
        return Promise.resolve()
      }

      const completion = Promise.resolve()
        .then((): Promise<void> => stop(current))
        .then(
          (): void => {
            stopping = null
          },
          (error: unknown): never => {
            pending.failed = true
            throw error
          }
        )

      const pending: PendingBackendStop<TProcess> = { process: current, completion, failed: false }
      stopping = pending

      return completion
    }
  }
}
