import fs from 'node:fs'
import { Worker } from 'node:worker_threads'

import { connectionFileStamp } from './connection-config-file'

type Sample = fs.Stats | undefined | { error: Error; code?: string }
type FileStats = [Sample, Sample]
type Stamps = [string | NodeJS.ErrnoException, string]

function stamp(sample: Sample) {
  if (sample && 'error' in sample) {
    return Object.assign(sample.error, { code: sample.code })
  }

  return sample ? connectionFileStamp(sample) : 'missing'
}

function stamps([config, registry]: FileStats): Stamps {
  const saved = stamp(registry)
  if (typeof saved !== 'string') {
    throw saved
  }

  return [stamp(config), saved]
}

async function metadata(file: string): Promise<Sample> {
  try {
    return await fs.promises.stat(file)
  } catch (error) {
    const code = (error as NodeJS.ErrnoException).code

    return code === 'ENOENT' ? undefined : { error: error as Error, code }
  }
}

// Asynchronous fs calls in a worker still share the same libuv pool. Only
// stat these two paths synchronously, off the main thread. Keep the script
// self-contained in the packaged Electron bundle and pass the paths as data.
const STAT_WORKER = `
  const { parentPort, workerData } = require('node:worker_threads')
  const fs = require('node:fs')
  function metadata(file) {
    try {
      return fs.statSync(file, { throwIfNoEntry: false })
    } catch (error) {
      // Structured cloning an Error drops the Node-specific error code.
      return { error, code: error.code }
    }
  }
  parentPort.on('message', () => parentPort.postMessage(workerData.map(metadata)))
`

export function createConnectionFileObserver(config: string, registry: string) {
  let sampling: Promise<Stamps> | undefined
  let worker: Worker | undefined
  let polling = false
  let pending: PromiseWithResolvers<FileStats> | undefined

  async function dedicated(): Promise<Stamps> {
    // A timed-out native stat can still be blocked. Never queue another
    // request on it or create additional workers while it is stuck.
    if (pending) {
      throw new Error('Connection files are still unavailable')
    }

    if (!worker) {
      worker = new Worker(STAT_WORKER, { eval: true, workerData: [config, registry] })
      worker.on('message', (result: FileStats) => {
        pending?.resolve(result)
        pending = undefined
      })
      worker.on('error', error => pending?.reject(error))
      worker.once('exit', () => {
        pending?.reject(new Error('Connection file worker stopped'))
        pending = undefined
        worker = undefined
      })
      worker.unref()
    }

    const request = Promise.withResolvers<FileStats>()
    worker.postMessage(null)
    pending = request
    // A stalled main thread may already have a reply waiting in the poll queue.
    const timer = setTimeout(
      () => setImmediate(() => request.reject(new Error('Connection file check timed out'))),
      2000
    )

    try {
      return stamps(await request.promise)
    } finally {
      clearTimeout(timer)
    }
  }

  async function sample(): Promise<Stamps> {
    // Never queue a second pair on a blocked pool. If the worker itself
    // timed out, let the pool take over as soon as both old stats settle.
    if (polling || (worker && !pending)) {
      return dedicated()
    }

    // A stalled checkout can occupy every libuv worker. Switch both
    // observations to one reusable thread instead of trusting old stamps.
    const deadline = Promise.withResolvers<null>()
    // If the worker itself is stuck, the pool is our only remaining path.
    const timer = setTimeout(() => deadline.resolve(null), pending ? 2000 : 100)
    try {
      polling = true
      const pair = Promise.all([metadata(config), metadata(registry)]).finally(() => {
        polling = false
      })
      const result = await Promise.race([pair, deadline.promise])

      return result ? stamps(result) : dedicated()
    } finally {
      clearTimeout(timer)
    }
  }

  // Share only an in-flight sample. The second observation must always be
  // newer than the first, even with concurrent requests from both sessions.
  return () =>
    (sampling ??= sample().finally(() => {
      sampling = undefined
    }))
}
