import { SHARE_ENV, Worker } from 'node:worker_threads'

import type { GitHost, GitOperations } from './git-worker'

interface Pending {
  resolve: (result: unknown) => void
  reject: (error: Error) => void
}

// One worker per app, not one per poll. The Git capability checks (including
// a partial-clone probe) must keep their per-binary caches between requests.
export class GitWorker {
  private readonly worker: Worker
  private readonly exited = Promise.withResolvers<void>()
  private readonly stopping = new Int32Array(new SharedArrayBuffer(4))
  private readonly pending = new Map<number, Pending>()
  private nextId = 0

  constructor(source: string, host: GitHost, onExit: () => void) {
    this.worker = new Worker(source, {
      eval: true,
      // A copied worker env is case sensitive even on Windows (Path vs PATH).
      env: SHARE_ENV,
      workerData: { host, stopping: this.stopping }
    })
    this.worker.on('message', ({ id, result, error }) => {
      const request = this.pending.get(id)

      if (!request) {
        return
      }

      this.pending.delete(id)
      if (this.pending.size === 0) {
        this.worker.unref()
      }

      if (error) {
        request.reject(Object.assign(new Error(error.message), error))
      } else {
        request.resolve(result)
      }
    })
    const fail = (error: Error) => {
      onExit()
      for (const request of this.pending.values()) {
        request.reject(error)
      }
      this.pending.clear()
    }
    this.worker.once('error', fail)
    this.worker.once('exit', () => {
      this.exited.resolve()
      fail(new Error('Git worker exited before finishing the request'))
    })
    this.worker.unref()
  }

  run<K extends keyof GitOperations>(
    method: K,
    ...args: Parameters<GitOperations[K]>
  ): Promise<Awaited<ReturnType<GitOperations[K]>>> {
    if (Atomics.load(this.stopping, 0)) {
      return Promise.reject(new Error('Git worker is shutting down'))
    }
    const id = this.nextId++
    return new Promise((resolve, reject) => {
      this.worker.postMessage({ id, method, args })
      this.pending.set(id, { resolve: resolve as Pending['resolve'], reject })
      this.worker.ref()
    })
  }

  // Retire queued work immediately, but let an in-progress native launch
  // return to its owner. Waiting on the exit event leaves Electron responsive.
  stop(): Promise<void> {
    if (Atomics.compareExchange(this.stopping, 0, 0, 1) === 0) {
      this.worker.postMessage('quit')
    }

    return this.exited.promise
  }
}
