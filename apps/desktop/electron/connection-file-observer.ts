import fs from 'node:fs'
import { Worker } from 'node:worker_threads'

import { connectionFileStamp } from './connection-config-file'

type Stamps = [string, string]
type FileStats = [fs.Stats | undefined, fs.Stats | undefined]

async function metadata(file: string) {
  try {
    return connectionFileStamp(await fs.promises.stat(file))
  } catch (error) {
    // Local-only installations can have no connection.json.
    if ((error as NodeJS.ErrnoException).code === 'ENOENT') {
      return 'missing'
    }

    throw error
  }
}

// Asynchronous fs calls in a worker still share the same libuv pool. Only
// stat these two paths synchronously, off the main thread. Keep the script
// self-contained in the packaged Electron bundle and pass the paths as data.
const STAT_WORKER = `
  const { parentPort, workerData } = require('node:worker_threads')
  const fs = require('node:fs')
  parentPort.on('message', () => {
    try {
      parentPort.postMessage(workerData.map(file => fs.statSync(file, { throwIfNoEntry: false })))
    } catch (error) {
      // Structured cloning an Error drops the Node-specific error code.
      parentPort.postMessage({ error, code: error.code })
    }
  })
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
      worker.on('message', (result: { error: Error; code?: string } | FileStats) => {
        if ('error' in result) {
          pending?.reject(Object.assign(result.error, { code: result.code }))
        } else {
          pending?.resolve(result)
        }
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
    const timer = setTimeout(() => request.reject(new Error('Connection file check timed out')), 2000)

    try {
      const [first, second] = await request.promise

      return [first ? connectionFileStamp(first) : 'missing', second ? connectionFileStamp(second) : 'missing']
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
    const timer = setTimeout(() => deadline.resolve(null), 100)
    try {
      const stats = [metadata(config), metadata(registry)] as const
      polling = true
      void Promise.allSettled(stats).then(() => {
        polling = false
      })

      return (await Promise.race([Promise.all(stats), deadline.promise])) ?? dedicated()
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
