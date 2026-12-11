import crypto from 'node:crypto'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { Worker } from 'node:worker_threads'

const WORKER_URL = new URL('./react-compiler-worker.mjs', import.meta.url)

function defaultWorkerCount(env = process.env) {
  const cap = Number.parseInt(env.RAYON_NUM_THREADS ?? '', 10)
  // Each Babel worker adds ~200 MB RSS on top of Rolldown; cap workers on small-RAM hosts
  // so multi-vCPU VPSes with 2–4 GiB RAM don't swap-thrash.
  const memCap = Math.max(1, Math.floor((os.totalmem() / 1024 ** 3 - 2) / 0.5))
  const host = Math.max(1, Math.min(os.availableParallelism() - 1, memCap, 8))
  return Number.isFinite(cap) && cap > 0 ? Math.min(host, cap) : host
}

/**
 * Pool of worker threads running `@babel/core` + `babel-plugin-react-compiler`.
 * Workers spawn lazily on demand (0 workers on a warm cache hit) and shut down
 * on `dispose()`.
 *
 * @param {{ cwd: string, sourceMap?: boolean, maxWorkers?: number, env?: Record<string, string | undefined> }} options
 */
export function createReactCompilerPool({ cwd, sourceMap = false, maxWorkers, env = process.env }) {
  const limit = Math.max(1, maxWorkers ?? defaultWorkerCount(env))
  const workers = []
  const idle = []
  const queue = []
  let nextSeq = 1
  let disposed = false

  function spawnWorker() {
    const worker = new Worker(WORKER_URL, { workerData: { cwd, sourceMap }, execArgv: [] })
    const entry = { worker, active: null }
    workers.push(entry)

    worker.on('message', ({ seq, result, error }) => {
      const job = entry.active
      if (!job || job.seq !== seq) return
      entry.active = null
      if (error) {
        const err = new Error(`[BabelError] ${error.message}`)
        err.loc = error.loc
        err.pos = error.pos
        if (error.code || error.reasonCode) err.pluginCode = `${error.code}:${error.reasonCode}`
        job.reject(err)
      } else {
        job.resolve(result)
      }
      if (!disposed) {
        idle.push(entry)
        worker.unref()
        pump()
      }
    })

    const onCrash = err => {
      const idx = workers.indexOf(entry)
      if (idx !== -1) workers.splice(idx, 1)
      const idleIdx = idle.indexOf(entry)
      if (idleIdx !== -1) idle.splice(idleIdx, 1)
      const job = entry.active
      entry.active = null
      if (job) job.reject(err instanceof Error ? err : new Error(String(err)))
      if (!disposed) pump()
    }

    worker.on('error', onCrash)
    worker.on('exit', code => {
      if (entry.active) onCrash(new Error(`React compiler worker exited unexpectedly (code ${code})`))
      else {
        const idx = workers.indexOf(entry)
        if (idx !== -1) workers.splice(idx, 1)
        const idleIdx = idle.indexOf(entry)
        if (idleIdx !== -1) idle.splice(idleIdx, 1)
      }
    })
    return entry
  }

  function pump() {
    while (!disposed && queue.length > 0) {
      let entry = idle.pop()
      if (!entry) {
        if (workers.length >= limit) break
        entry = spawnWorker()
      }
      // Longest-Processing-Time-first: dispatch the largest queued file next so
      // 50–70 KB components never land as tail stragglers while other workers sit idle.
      let bestIdx = 0
      for (let i = 1; i < queue.length; i++) {
        if (queue[i].code.length > queue[bestIdx].code.length) bestIdx = i
      }
      const [job] = queue.splice(bestIdx, 1)
      entry.active = job
      entry.worker.ref()
      entry.worker.postMessage({ seq: job.seq, code: job.code, id: job.id })
    }
  }

  return {
    workerPath: fileURLToPath(WORKER_URL),
    compile(code, id) {
      if (disposed) return Promise.reject(new Error('React compiler pool has been disposed'))
      return new Promise((resolve, reject) => {
        queue.push({ seq: nextSeq++, code, id, resolve, reject })
        pump()
      })
    },
    async dispose() {
      disposed = true
      idle.length = 0
      const pending = queue.splice(0)
      for (const job of pending) job.reject(new Error('React compiler pool disposed before job ran'))
      const closing = workers.splice(0)
      await Promise.all(closing.map(({ worker }) => worker.terminate()))
    },
  }
}

/**
 * The React Compiler babel pass is ~85% of a production renderer build (≈13 s over ~770
 * files), and every source update rebuilt all of it for a one-file change. Its output is a
 * pure function of the module text, its id and the toolchain, so memoize it on disk by that
 * content key: an update that touched three components re-runs babel on three files. A
 * missing or corrupt entry is just a miss.
 *
 * Only production builds use it: the compiler emits HMR cache-reset code when NODE_ENV is
 * development, and a dev server would grow it one entry per save with no build to prune it.
 *
 * @param {any} plugin the babel plugin whose `transform.handler` is memoized
 * @param {{ command: string, cacheRoot: string, base: string, toolchain: string[], env?: Record<string, string | undefined>, compile?: (code: string, id: string, opts?: any) => Promise<any>, dispose?: () => Promise<void> | void }} options
 *   `toolchain` lists the files that pin everything the pass runs (the lockfile, the config
 *   holding the preset); `base` makes cache keys independent of the checkout location.
 */
export function withCompilerCache(plugin, { command, cacheRoot, base, toolchain, env = process.env, compile, dispose }) {
  if (command !== 'build') return plugin

  // The toolchain files (plus their pnpm virtual-store slot name, which encodes peer sets and
  // patch hashes without leaking checkout paths), this module, and NODE_ENV are together the
  // whole identity of the pass.
  const identity = crypto.createHash('sha256')
  for (const file of [...toolchain, fileURLToPath(import.meta.url)]) {
    const slotMatch = fs.realpathSync(file).replaceAll('\\', '/').match(/\/node_modules\/\.pnpm\/([^/]+)\//)
    if (slotMatch) identity.update(slotMatch[1]).update('\0')
    identity.update(fs.readFileSync(file)).update('\0')
  }
  const generation = identity.update(env.NODE_ENV ?? '').digest('hex').slice(0, 16)
  const dir = path.join(cacheRoot, generation)
  const used = new Set()
  const handler = plugin.transform.handler
  let dirEnsured = false
  let disposed = false
  let buildFailed = false
  let writeSeq = 1
  const runDispose = async () => {
    if (disposed || !dispose) return
    disposed = true
    await dispose()
  }
  const writeCacheEntry = async (targetFile, payload) => {
    const temp = `${targetFile}.${process.pid}.${writeSeq++}.tmp`
    try {
      await fs.promises.writeFile(temp, payload)
      await fs.promises.rename(temp, targetFile)
    } catch {
      // a read-only or full disk only costs the next build this file's compile
      await fs.promises.rm(temp, { force: true }).catch(() => {})
    }
  }

  plugin.transform.handler = async function (code, id, opts) {
    const key = crypto.createHash('sha256').update(`${path.relative(base, id)}\0${code}`).digest('hex')
    const jsFile = path.join(dir, `${key}.js`)
    const jsonFile = path.join(dir, `${key}.json`)
    try {
      const hitCode = fs.readFileSync(jsFile, 'utf8')
      used.add(jsFile)
      return { code: hitCode, map: null }
    } catch {
      // no raw JS cache entry; fall through to JSON entry (with sourcemap)
    }
    try {
      const hit = JSON.parse(fs.readFileSync(jsonFile, 'utf8'))
      used.add(jsonFile)
      // The stored map drops sourcesContent: it is the module text the key already hashed.
      if (hit.map) hit.map.sourcesContent = [code]
      return hit
    } catch {
      // miss (or a torn entry): compile and store below
    }
    const result = compile ? await compile(code, id, opts) : await handler.call(this, code, id, opts)
    if (result) {
      try {
        if (!dirEnsured) {
          fs.mkdirSync(dir, { recursive: true })
          dirEnsured = true
        }
        // When no sourcemap is emitted (production builds), store raw JS directly so warm builds
        // skip JSON.stringify/JSON.parse across ~1,200 modules. Writes run asynchronously so the
        // main thread stays free to feed workers and Rolldown during cold builds.
        if (result.map == null && typeof result.code === 'string') {
          used.add(jsFile)
          await writeCacheEntry(jsFile, result.code)
        } else {
          used.add(jsonFile)
          const map = result.map ? { ...result.map, sourcesContent: undefined } : result.map
          await writeCacheEntry(jsonFile, JSON.stringify({ code: result.code, map }))
        }
      } catch {
        // a read-only or full disk only costs the next build this file's compile
      }
    }
    return result
  }

  const buildEnd = plugin.buildEnd
  plugin.buildEnd = async function (error, ...args) {
    if (error) buildFailed = true
    try {
      return await buildEnd?.call(this, error, ...args)
    } finally {
      if (!this?.meta?.watchMode) await runDispose()
    }
  }

  // Keep exactly what this build used: entries for since-edited files and other toolchains would
  // otherwise accumulate one generation per update. Watch builds and failed builds never prune
  // (partial graph); watch builds also keep the pool alive for subsequent rebuilds.
  const closeBundle = plugin.closeBundle
  plugin.closeBundle = async function (...args) {
    if (!this?.meta?.watchMode) {
      await runDispose()
      if (!buildFailed) {
        try {
          for (const name of fs.readdirSync(cacheRoot)) {
            if (name !== generation) fs.rmSync(path.join(cacheRoot, name), { recursive: true, force: true })
          }
          for (const name of fs.readdirSync(dir)) {
            if (!used.has(path.join(dir, name))) fs.rmSync(path.join(dir, name), { force: true })
          }
        } catch {
          // nothing cached yet, or a read-only tree
        }
      }
    }
    return closeBundle?.apply(this, args)
  }
  return plugin
}
