import crypto from 'node:crypto'
import fs from 'node:fs'
import { createRequire } from 'node:module'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { Worker } from 'node:worker_threads'

const THIS_FILE = fileURLToPath(import.meta.url)
const WORKER_FILE = path.join(path.dirname(THIS_FILE), 'react-compiler-worker.mjs')
const CACHE_ROOT_PLUGIN_NAME = 'hermes:web-compiler-cache-root'
const TRUTHY = new Set(['1', 'true', 'yes', 'on'])
const MAX_WORKERS = 4
const WORKER_OLD_GEN_LIMIT_MB = 512
const TOOLCHAIN_PACKAGES = [
  '@babel/core',
  'babel-plugin-react-compiler',
  '@vitejs/plugin-react',
  '@rolldown/plugin-babel',
]

function availableCores() {
  return Math.max(1, os.availableParallelism?.() ?? (os.cpus().length || 1))
}

function readCgroupLimitMb() {
  for (const cgroupPath of ['/sys/fs/cgroup/memory.max', '/sys/fs/cgroup/memory/memory.limit_in_bytes']) {
    try {
      const raw = String(fs.readFileSync(cgroupPath, 'utf8')).trim()
      if (raw === 'max' || !/^\d+$/.test(raw)) continue
      const value = Number(raw)
      if (value <= 0 || value >= 2 ** 50) return null
      return Math.floor(value / (1024 * 1024))
    } catch { /* unconstrained or unsupported */ }
  }
  return null
}

function parsePositiveInt(value) {
  const parsed = Number.parseInt(String(value ?? '').trim(), 10)
  return Number.isFinite(parsed) && parsed > 0 ? parsed : null
}

/**
 * Compute how many Babel worker threads may run for React Compiler cache misses.
 * Respects HERMES_WEB_BUILD_LIGHT, RAYON_NUM_THREADS, HERMES_WEB_BUILD_THREADS,
 * counts workers inside the thread budget (leaving 1 slot for the main thread),
 * and caps worker count on 2-4 GiB VPS hosts. Returns 0 when compilation should
 * stay in-process.
 */
export function computeWorkerCount({
  env = process.env,
  cores = availableCores(),
  totalMemoryMb = Math.floor(os.totalmem() / (1024 * 1024)),
  cgroupLimitMb = readCgroupLimitMb(),
} = {}) {
  if (TRUTHY.has(String(env.HERMES_WEB_BUILD_LIGHT ?? '').trim().toLowerCase())) return 0
  const explicitThreads = parsePositiveInt(env.RAYON_NUM_THREADS)
    ?? parsePositiveInt(env.HERMES_WEB_BUILD_THREADS)
  const threadBudget = explicitThreads ?? Math.max(1, Math.ceil(cores / 2))
  // Workers run inside the same thread budget as the main thread; a single worker
  // adds startup/RSS overhead with no parallelism over compiling in-process.
  const workerBudget = threadBudget - 1
  if (workerBudget <= 1) return 0

  const effectiveMemoryMb = cgroupLimitMb ? Math.min(cgroupLimitMb, totalMemoryMb) : totalMemoryMb
  let memoryBudget
  if (effectiveMemoryMb <= 2048) memoryBudget = 1
  else if (effectiveMemoryMb <= 4096) memoryBudget = 2
  else memoryBudget = Math.min(MAX_WORKERS, Math.floor(effectiveMemoryMb / 1536))

  const workers = Math.min(MAX_WORKERS, workerBudget, memoryBudget)
  return workers <= 1 ? 0 : workers
}

function findOwningManifest(entryFile, pkgName) {
  let dir = path.dirname(entryFile)
  for (;;) {
    const candidate = path.join(dir, 'package.json')
    if (fs.existsSync(candidate)) {
      try {
        const parsed = JSON.parse(fs.readFileSync(candidate, 'utf8'))
        if (parsed?.name === pkgName) return candidate
      } catch {
        // Keep walking upward if an intermediate directory has an unrelated or invalid manifest.
      }
    }
    const parent = path.dirname(dir)
    if (parent === dir) return null
    dir = parent
  }
}

/**
 * Resolve each toolchain package's real entry path and owning package.json without
 * relying on `./package.json` being listed in the package's `exports` map.
 */
export function resolveToolchainPackages(cwd) {
  const requireFromWorkspace = createRequire(path.join(cwd, 'package.json'))
  const resolved = []
  for (const pkgName of TOOLCHAIN_PACKAGES) {
    let manifestPath = null
    let realEntry = null
    try {
      const entry = requireFromWorkspace.resolve(pkgName)
      realEntry = fs.realpathSync(entry)
      manifestPath = findOwningManifest(realEntry, pkgName)
    } catch {
      try {
        const directManifest = requireFromWorkspace.resolve(`${pkgName}/package.json`)
        manifestPath = fs.realpathSync(directManifest)
        realEntry = manifestPath
      } catch {
        // Recorded explicitly below so missing/broken resolution still affects the cache key.
      }
    }
    resolved.push({ name: pkgName, realEntry, manifestPath })
  }
  return resolved
}

function computeGeneration({ cwd, toolchain, env, sourceMap, compilerOptions }) {
  const identity = crypto.createHash('sha256')
  for (const pkg of resolveToolchainPackages(cwd)) {
    identity.update(`pkg:${pkg.name}\0`)
    if (pkg.manifestPath) {
      identity.update(pkg.realEntry ?? '').update('\0').update(fs.readFileSync(pkg.manifestPath)).update('\0')
    } else {
      identity.update('missing\0')
    }
  }
  for (const file of [...toolchain, THIS_FILE, WORKER_FILE]) {
    try {
      identity.update(path.basename(file)).update('\0').update(fs.readFileSync(file)).update('\0')
    } catch {
      identity.update(file).update('\0missing\0')
    }
  }
  identity.update(`node_env=${env.NODE_ENV ?? ''}\0sm=${sourceMap ? '1' : '0'}\0opts=${JSON.stringify(compilerOptions ?? {})}`)
  return identity.digest('hex').slice(0, 16)
}

function createLazyWorkerPool({ cwd, sourceMap, compilerOptions, maxWorkers }) {
  const workers = []
  const idle = []
  const queue = []
  const pending = new Map()
  let nextSeq = 1
  let closed = false

  function rejectSlotPending(slot, err) {
    for (const [seq, entry] of pending) {
      if (entry.slot === slot) {
        pending.delete(seq)
        entry.reject(err)
      }
    }
  }

  function spawnWorker() {
    const worker = new Worker(WORKER_FILE, {
      workerData: { cwd, sourceMap, compilerOptions },
      resourceLimits: { maxOldGenerationSizeMb: WORKER_OLD_GEN_LIMIT_MB },
    })
    worker.unref()
    const slot = { worker, busy: false }
    worker.on('message', ({ seq, result, error }) => {
      const entry = pending.get(seq)
      pending.delete(seq)
      slot.busy = false
      if (entry) {
        if (error) {
          const err = new Error(error.message)
          Object.assign(err, error, { isBabelError: true })
          entry.reject(err)
        } else {
          entry.resolve(result)
        }
      }
      if (!closed) {
        idle.push(slot)
        pump()
      }
    })
    worker.on('error', err => {
      slot.busy = false
      rejectSlotPending(slot, err)
    })
    worker.on('exit', code => {
      slot.busy = false
      const idx = workers.indexOf(slot)
      if (idx >= 0) workers.splice(idx, 1)
      const idleIdx = idle.indexOf(slot)
      if (idleIdx >= 0) idle.splice(idleIdx, 1)
      if (!closed) {
        rejectSlotPending(slot, new Error(`React Compiler worker exited unexpectedly (code ${code})`))
        pump()
      }
    })
    workers.push(slot)
    idle.push(slot)
    return slot
  }

  function pump() {
    while (!closed && queue.length > 0) {
      let slot = idle.pop()
      if (!slot) {
        if (workers.length < maxWorkers) {
          try {
            slot = spawnWorker()
          } catch (err) {
            while (queue.length > 0) queue.shift().reject(err)
            return
          }
        } else {
          return
        }
      }
      const task = queue.shift()
      slot.busy = true
      const seq = nextSeq++
      pending.set(seq, { resolve: task.resolve, reject: task.reject, slot })
      slot.worker.postMessage({ seq, code: task.code, id: task.id })
    }
  }

  return {
    run(code, id) {
      return new Promise((resolve, reject) => {
        if (closed) {
          reject(new Error('React Compiler worker pool is closed'))
          return
        }
        queue.push({ code, id, resolve, reject })
        pump()
      })
    },
    async close() {
      closed = true
      const closeErr = new Error('React Compiler worker pool closed')
      while (queue.length > 0) {
        queue.shift().reject(closeErr)
      }
      for (const [seq, entry] of pending) {
        pending.delete(seq)
        entry.reject(closeErr)
      }
      const toClose = workers.splice(0)
      idle.length = 0
      await Promise.allSettled(toClose.map(slot => slot.worker.terminate()))
    },
  }
}

/**
 * Wrap `@rolldown/plugin-babel` with:
 * 1. A content-addressed on-disk cache outside `node_modules` (e.g. `.cache/hermes-react-compiler-web`)
 *    keyed on Babel/React Compiler package manifests, config files, compiler options, NODE_ENV, and sourcemap mode.
 * 2. A lazy, memory-capped worker pool for parallel cold compiles that respects `RAYON_NUM_THREADS`,
 *    spawns zero workers on warm builds or single-file edits, and degrades to in-process compilation
 *    if a worker fails to start.
 *
 * Active only for production builds (`config.command === 'build'`). Dev server runs pass straight
 * through untouched so HMR and watch mode stay unaffected.
 */
export function withReactCompilerCache(plugin, {
  cwd,
  cacheRoot: defaultCacheRoot,
  base,
  toolchain = [],
  compilerOptions = {},
  env = process.env,
  useWorkerPool = true,
}) {
  const origConfigResolved = plugin.configResolved
  const origHandler = plugin.transform.handler
  const origBuildEnd = plugin.buildEnd
  const origCloseBundle = plugin.closeBundle

  let active = false
  let needSourceMap = false
  let cacheRoot = null
  let generation = ''
  let cacheDir = null
  let cacheDirCreated = false
  let used = new Set()
  let writeSeq = 0
  let pool = null
  let poolBroken = false
  let buildFailed = false
  let missesSeen = 0
  let resolvedMaxWorkers = 0

  async function closePool() {
    if (!pool) return
    const current = pool
    pool = null
    await current.close()
  }

  plugin.configResolved = function (config) {
    const res = origConfigResolved?.call(this, config)
    active = config.command === 'build'
    needSourceMap = Boolean(config.build?.sourcemap)
    used = new Set()
    cacheDirCreated = false
    buildFailed = false
    poolBroken = false
    missesSeen = 0
    resolvedMaxWorkers = active && useWorkerPool ? computeWorkerCount({ env }) : 0
    if (active) {
      const overridePlugin = config.plugins?.find(p => p?.name === CACHE_ROOT_PLUGIN_NAME)
      cacheRoot = overridePlugin ? (overridePlugin.api?.cacheRoot ?? null) : defaultCacheRoot
      if (cacheRoot) {
        generation = computeGeneration({ cwd, toolchain, env, sourceMap: needSourceMap, compilerOptions })
        cacheDir = path.join(cacheRoot, generation)
      } else {
        cacheDir = null
      }
    }
    return res
  }

  async function compileInProcess(ctx, code, id, opts) {
    const result = await origHandler.call(ctx, code, id, opts)
    if (!result) return result
    return needSourceMap ? result : { code: result.code, map: null }
  }

  async function compileMiss(ctx, code, id, opts) {
    missesSeen++
    // Keep a single-file incremental edit in-process (zero worker startup cost);
    // once a build has multiple misses, fan out across the lazy worker pool.
    if (resolvedMaxWorkers > 0 && !poolBroken && missesSeen >= 2) {
      if (!pool) {
        pool = createLazyWorkerPool({
          cwd,
          sourceMap: needSourceMap,
          compilerOptions,
          maxWorkers: resolvedMaxWorkers,
        })
      }
      try {
        return await pool.run(code, id)
      } catch (err) {
        if (err?.isBabelError) {
          if (ctx?.error) {
            ctx.error({
              message: `[BabelError] ${err.message}`,
              loc: err.loc,
              pos: err.pos,
              cause: err,
              pluginCode: err.code ? `${err.code}:${err.reasonCode}` : undefined,
            })
          }
          throw err
        }
        // Worker failed to start or crashed; fall back to compiling in-process.
        poolBroken = true
        await closePool()
      }
    }
    return compileInProcess(ctx, code, id, opts)
  }

  plugin.transform.handler = async function (code, id, opts) {
    if (!active) return origHandler.call(this, code, id, opts)

    let entryFile = null
    if (cacheDir) {
      const key = crypto.createHash('sha256').update(`${path.relative(base, id).replaceAll('\\', '/')}\0${code}`).digest('hex')
      entryFile = path.join(cacheDir, `${key}.json`)
      used.add(entryFile)
      try {
        const hit = JSON.parse(fs.readFileSync(entryFile, 'utf8'))
        if (hit.map) hit.map.sourcesContent = [code]
        return hit
      } catch {
        // Cache miss or torn entry; compile below.
      }
    }

    const result = await compileMiss(this, code, id, opts)
    if (result && entryFile) {
      try {
        if (!cacheDirCreated) {
          fs.mkdirSync(cacheDir, { recursive: true })
          cacheDirCreated = true
        }
        const temp = `${entryFile}.${process.pid}.${++writeSeq}.tmp`
        const map = needSourceMap && result.map ? { ...result.map, sourcesContent: undefined } : null
        fs.writeFileSync(temp, JSON.stringify({ code: result.code, map }))
        fs.renameSync(temp, entryFile)
      } catch {
        // Read-only or full disk degrades cleanly to uncached compilation.
      }
    }
    return result
  }

  plugin.buildEnd = async function (error, ...rest) {
    if (error) buildFailed = true
    await closePool()
    return origBuildEnd?.call(this, error, ...rest)
  }

  plugin.closeBundle = async function (...args) {
    await closePool()
    if (active && !buildFailed && cacheRoot && cacheDir && used.size > 0 && !this?.meta?.watchMode) {
      try {
        for (const name of fs.readdirSync(cacheRoot)) {
          if (name !== generation) fs.rmSync(path.join(cacheRoot, name), { recursive: true, force: true })
        }
        for (const name of fs.readdirSync(cacheDir)) {
          if (!used.has(path.join(cacheDir, name))) fs.rmSync(path.join(cacheDir, name), { force: true })
        }
      } catch {
        // Nothing cached yet or read-only filesystem.
      }
    }
    return origCloseBundle?.apply(this, args)
  }

  return plugin
}
