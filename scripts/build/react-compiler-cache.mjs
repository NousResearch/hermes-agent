import crypto from 'node:crypto'
import fs from 'node:fs'
import { createRequire } from 'node:module'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { Worker } from 'node:worker_threads'

const THIS_FILE = fileURLToPath(import.meta.url)
const WORKER_URL = new URL('./react-compiler-worker.mjs', import.meta.url)
const WORKER_FILE = fileURLToPath(WORKER_URL)

export const COMPILER_CACHE_ROOT_PLUGIN = 'hermes:compiler-cache-root'

const TRUTHY = new Set(['1', 'true', 'yes', 'on'])
const DEFAULT_MAX_WORKERS = 8
const WORKER_OLD_GEN_LIMIT_MB = 512
const DEFAULT_GENERATION_TTL_MS = 7 * 24 * 60 * 60 * 1000
const TMP_GRACE_MS = 10 * 60 * 1000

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
    } catch {
      // Unconstrained or unsupported platform.
    }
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
 * counts workers inside explicit thread budgets (leaving 1 slot for the main thread),
 * and caps worker count by host / cgroup memory so 2-4 GiB VPS hosts never swap-thrash.
 * Returns 0 when compilation should stay in-process.
 */
export function computeWorkerCount({
  env = process.env,
  cores = availableCores(),
  totalMemoryMb = Math.floor(os.totalmem() / (1024 * 1024)),
  cgroupLimitMb = readCgroupLimitMb(),
  maxWorkers = DEFAULT_MAX_WORKERS,
} = {}) {
  if (TRUTHY.has(String(env.HERMES_WEB_BUILD_LIGHT ?? '').trim().toLowerCase())) return 0
  const explicitThreads = parsePositiveInt(env.RAYON_NUM_THREADS)
    ?? parsePositiveInt(env.HERMES_WEB_BUILD_THREADS)
  const workerBudget = explicitThreads !== null ? explicitThreads - 1 : cores - 1
  // A single worker adds startup/RSS overhead with no parallelism over compiling in-process.
  if (workerBudget <= 1) return 0

  const effectiveMemoryMb = cgroupLimitMb ? Math.min(cgroupLimitMb, totalMemoryMb) : totalMemoryMb
  let memoryBudget
  if (effectiveMemoryMb <= 2048) memoryBudget = 1
  else if (effectiveMemoryMb <= 4096) memoryBudget = 2
  else memoryBudget = Math.min(maxWorkers, Math.floor(effectiveMemoryMb / 1536))

  const workers = Math.min(maxWorkers, workerBudget, memoryBudget)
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

function resolveOnePackage(req, pkgName) {
  let manifestPath = null
  let realEntry = null
  try {
    const entry = req.resolve(pkgName)
    realEntry = fs.realpathSync(entry)
    manifestPath = findOwningManifest(realEntry, pkgName)
  } catch {
    try {
      const directManifest = req.resolve(`${pkgName}/package.json`)
      manifestPath = fs.realpathSync(directManifest)
      realEntry = manifestPath
    } catch {
      // Recorded explicitly below so missing/broken resolution still affects the cache key.
    }
  }
  return { name: pkgName, realEntry, manifestPath }
}

/**
 * Resolve each toolchain package and its full runtime dependency closure
 * (`dependencies` and `peerDependencies`) via owning `package.json` manifests
 * without relying on `./package.json` being listed in any package's `exports` map.
 * Walking the closure ensures transitive packages resolved under a different major
 * (e.g. `babel-plugin-react-compiler`'s `@babel/types@7.x` alongside `@babel/core`'s
 * `@babel/types@8.x`) are all hashed into the cache generation.
 */
export function resolveToolchainPackages(cwd) {
  const requireFromWorkspace = createRequire(path.join(cwd, 'package.json'))
  const resolved = []
  const visitedManifests = new Set()
  const queue = []

  for (const pkgName of TOOLCHAIN_PACKAGES) {
    const entry = resolveOnePackage(requireFromWorkspace, pkgName)
    resolved.push(entry)
    if (entry.manifestPath && !visitedManifests.has(entry.manifestPath)) {
      visitedManifests.add(entry.manifestPath)
      queue.push(entry)
    }
  }

  while (queue.length > 0) {
    const current = queue.shift()
    let manifest
    try {
      manifest = JSON.parse(fs.readFileSync(current.manifestPath, 'utf8'))
    } catch {
      continue
    }
    const deps = Object.keys({ ...manifest.dependencies, ...manifest.peerDependencies }).sort()
    if (deps.length === 0) continue
    const reqFromPkg = createRequire(current.manifestPath)
    for (const depName of deps) {
      const dep = resolveOnePackage(reqFromPkg, depName)
      if (!dep.manifestPath || visitedManifests.has(dep.manifestPath)) continue
      visitedManifests.add(dep.manifestPath)
      resolved.push(dep)
      queue.push(dep)
    }
  }

  return resolved
}

function pnpmVirtualStoreSlot(realPath) {
  if (!realPath) return ''
  const match = realPath.replaceAll('\\', '/').match(/\/node_modules\/\.pnpm\/([^/]+)\//)
  return match ? match[1] : ''
}

function compareAscii(a, b) {
  return a < b ? -1 : a > b ? 1 : 0
}

function computeGeneration({ cwd, toolchain, env, sourceMap, compilerOptions }) {
  const identity = crypto.createHash('sha256')
  const packages = resolveToolchainPackages(cwd).map(pkg => ({
    ...pkg,
    slot: pnpmVirtualStoreSlot(pkg.realEntry),
  }))
  packages.sort((a, b) =>
    compareAscii(a.name, b.name)
    || compareAscii(a.slot, b.slot)
    || compareAscii(a.manifestPath ?? '', b.manifestPath ?? ''),
  )
  for (const pkg of packages) {
    identity.update(`pkg:${pkg.name}\0`)
    if (pkg.manifestPath) {
      // Hash the pnpm virtual-store slot (which encodes peer sets and patches without leaking
      // checkout paths so Desktop and .build/webapp-workspace share one generation) + manifest.
      if (pkg.slot) identity.update(pkg.slot).update('\0')
      identity.update(fs.readFileSync(pkg.manifestPath)).update('\0')
    } else {
      identity.update('missing\0')
    }
  }
  for (const file of [...toolchain, THIS_FILE, WORKER_FILE]) {
    try {
      const slot = pnpmVirtualStoreSlot(fs.realpathSync(file))
      if (slot) identity.update(slot).update('\0')
      identity.update(path.basename(file)).update('\0').update(fs.readFileSync(file)).update('\0')
    } catch {
      identity.update(file).update('\0missing\0')
    }
  }
  identity.update(`node_env=${env.NODE_ENV ?? ''}\0sm=${sourceMap ? '1' : '0'}\0opts=${JSON.stringify(compilerOptions ?? {})}`)
  return identity.digest('hex').slice(0, 16)
}

/**
 * Lazy pool of worker threads running `@babel/core` + `babel-plugin-react-compiler`
 * with Longest-Processing-Time-first (LPT) scheduling. Workers spawn on demand
 * (0 workers on a warm cache hit) and terminate cleanly on `dispose()`.
 */
export function createReactCompilerPool({
  cwd,
  sourceMap = false,
  compilerOptions = {},
  maxWorkers,
  env = process.env,
}) {
  const limit = Math.max(1, maxWorkers ?? Math.max(1, computeWorkerCount({ env })))
  const workers = []
  const idle = []
  const queue = []
  let nextSeq = 1
  let disposed = false

  function removeWorker(entry) {
    const idx = workers.indexOf(entry)
    if (idx !== -1) workers.splice(idx, 1)
    const idleIdx = idle.indexOf(entry)
    if (idleIdx !== -1) idle.splice(idleIdx, 1)
  }

  function spawnWorker() {
    const worker = new Worker(WORKER_URL, {
      workerData: { cwd, sourceMap, compilerOptions },
      execArgv: [],
      resourceLimits: { maxOldGenerationSizeMb: WORKER_OLD_GEN_LIMIT_MB },
    })
    const entry = { worker, active: null }
    workers.push(entry)

    worker.on('message', ({ seq, result, error }) => {
      const job = entry.active
      if (!job || job.seq !== seq) return
      entry.active = null
      if (error) {
        const err = new Error(`[BabelError] ${error.message}`)
        Object.assign(err, {
          loc: error.loc,
          pos: error.pos,
          code: error.code,
          reasonCode: error.reasonCode,
          isBabelError: true,
          ...(error.code || error.reasonCode ? { pluginCode: `${error.code}:${error.reasonCode}` } : {}),
        })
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
      removeWorker(entry)
      const job = entry.active
      entry.active = null
      if (job) job.reject(err instanceof Error ? err : new Error(String(err)))
      if (!disposed) pump()
    }

    worker.on('error', onCrash)
    worker.on('exit', code => {
      if (entry.active) onCrash(new Error(`React compiler worker exited unexpectedly (code ${code})`))
      else removeWorker(entry)
    })
    return entry
  }

  function pump() {
    while (!disposed && queue.length > 0) {
      let entry = idle.pop()
      if (!entry) {
        if (workers.length >= limit) break
        try {
          entry = spawnWorker()
        } catch (err) {
          for (const job of queue.splice(0)) job.reject(err)
          return
        }
      }
      // Longest-Processing-Time-first: dispatch the largest queued file next so
      // 50-70 KB components never land as tail stragglers while other workers sit idle.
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
    workerPath: WORKER_FILE,
    compile(code, id) {
      if (disposed) return Promise.reject(new Error('React compiler pool has been disposed'))
      return new Promise((resolve, reject) => {
        queue.push({ seq: nextSeq++, code, id, resolve, reject })
        pump()
      })
    },
    async dispose() {
      if (disposed) return
      disposed = true
      idle.length = 0
      const err = new Error('React compiler pool disposed before job ran')
      for (const job of queue.splice(0)) job.reject(err)
      const closing = workers.splice(0)
      for (const entry of closing) {
        const job = entry.active
        entry.active = null
        if (job) job.reject(err)
      }
      await Promise.allSettled(closing.map(({ worker }) => worker.terminate()))
    },
  }
}

/**
 * Wrap `@rolldown/plugin-babel` with:
 * 1. A content-addressed on-disk cache outside `node_modules` keyed on resolved Babel /
 *    React Compiler package manifests + pnpm virtual-store slots, config files, compiler
 *    options, `NODE_ENV`, and sourcemap mode. Sourcemap-less production entries are stored
 *    as raw `.js` (skipping JSON parse/stringify on warm builds) and written asynchronously.
 * 2. A lazy, memory-capped, LPT-scheduled worker pool for parallel cold compiles that
 *    respects `RAYON_NUM_THREADS` / `HERMES_WEB_BUILD_LIGHT` / cgroup limits, keeps
 *    single-file edits in-process, and degrades cleanly to in-process compilation if worker
 *    startup fails.
 *
 * Active only for production builds (`config.command === 'build'`). Builders whose output
 * lives outside `source` (Nix, release staging, isolated tests) pass `cacheRoot: null` via
 * the `hermes:compiler-cache-root` plugin API so read-only source trees are never mutated.
 */
export function withReactCompilerCache(plugin, {
  cwd,
  cacheRoot: defaultCacheRoot,
  base,
  toolchain = [],
  compilerOptions = {},
  env = process.env,
  useWorkerPool = true,
  maxWorkers = DEFAULT_MAX_WORKERS,
  generationTtlMs = DEFAULT_GENERATION_TTL_MS,
  compile,
  dispose,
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
  let customDisposed = false
  let buildFailed = false
  let missesSeen = 0
  let resolvedMaxWorkers = 0

  async function closeResources() {
    if (pool) {
      const current = pool
      pool = null
      await current.dispose()
    }
    if (dispose && !customDisposed) {
      customDisposed = true
      await dispose()
    }
  }

  async function writeCacheEntry(targetFile, payload) {
    const temp = `${targetFile}.${process.pid}.${++writeSeq}.tmp`
    try {
      await fs.promises.writeFile(temp, payload)
      await fs.promises.rename(temp, targetFile)
    } catch {
      // Read-only or full disk degrades cleanly to uncached compilation.
      await fs.promises.rm(temp, { force: true }).catch(() => {})
    }
  }

  plugin.configResolved = function (config) {
    const res = origConfigResolved?.call(this, config)
    active = config.command === 'build'
    needSourceMap = Boolean(config.build?.sourcemap)
    used = new Set()
    cacheDirCreated = false
    buildFailed = false
    poolBroken = false
    customDisposed = false
    missesSeen = 0
    resolvedMaxWorkers = active && useWorkerPool && !compile ? computeWorkerCount({ env, maxWorkers }) : 0
    if (active) {
      const overridePlugin = config.plugins?.find(p => p?.name === COMPILER_CACHE_ROOT_PLUGIN)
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
    if (compile) return compile(code, id, opts)
    missesSeen++
    // Keep a single-file incremental edit in-process (zero worker startup cost);
    // once a build has multiple misses, fan out across the lazy worker pool.
    if (resolvedMaxWorkers > 0 && !poolBroken && missesSeen >= 2) {
      if (!pool) {
        pool = createReactCompilerPool({
          cwd,
          sourceMap: needSourceMap,
          compilerOptions,
          maxWorkers: resolvedMaxWorkers,
          env,
        })
      }
      try {
        return await pool.compile(code, id)
      } catch (err) {
        if (err?.isBabelError) {
          if (ctx?.error) {
            ctx.error({
              message: err.message,
              loc: err.loc,
              pos: err.pos,
              cause: err,
              pluginCode: err.pluginCode,
            })
          }
          throw err
        }
        // Worker failed to start or crashed; fall back to compiling in-process.
        poolBroken = true
        await closeResources()
      }
    }
    return compileInProcess(ctx, code, id, opts)
  }

  plugin.transform.handler = async function (code, id, opts) {
    if (!active) return origHandler.call(this, code, id, opts)

    let jsFile = null
    let jsonFile = null
    if (cacheDir) {
      const key = crypto.createHash('sha256')
        .update(`${path.relative(base, id).replaceAll('\\', '/')}\0${code}`)
        .digest('hex')
      jsFile = path.join(cacheDir, `${key}.js`)
      jsonFile = path.join(cacheDir, `${key}.json`)
      if (!needSourceMap) {
        try {
          const hitCode = fs.readFileSync(jsFile, 'utf8')
          used.add(jsFile)
          return { code: hitCode, map: null }
        } catch {
          // No raw JS entry; fall through to JSON entry or compile.
        }
      }
      try {
        const hit = JSON.parse(fs.readFileSync(jsonFile, 'utf8'))
        used.add(jsonFile)
        // The stored map drops sourcesContent: it is the module text the key already hashed.
        if (hit.map) hit.map.sourcesContent = [code]
        return hit
      } catch {
        // Cache miss or torn entry; compile below.
      }
    }

    const result = await compileMiss(this, code, id, opts)
    if (result && cacheDir) {
      try {
        if (!cacheDirCreated) {
          fs.mkdirSync(cacheDir, { recursive: true })
          cacheDirCreated = true
        }
        if (!needSourceMap && result.map == null && typeof result.code === 'string') {
          used.add(jsFile)
          await writeCacheEntry(jsFile, result.code)
        } else {
          used.add(jsonFile)
          const map = needSourceMap && result.map ? { ...result.map, sourcesContent: undefined } : null
          await writeCacheEntry(jsonFile, JSON.stringify({ code: result.code, map }))
        }
      } catch {
        // Read-only or full disk degrades cleanly to uncached compilation.
      }
    }
    return result
  }

  plugin.buildEnd = async function (error, ...args) {
    if (error) buildFailed = true
    try {
      return await origBuildEnd?.call(this, error, ...args)
    } finally {
      if (!this?.meta?.watchMode) await closeResources()
    }
  }

  // Keep current entries fresh while avoiding cross-build clobbering:
  // - Other generations (e.g. a sibling sourcemap or NODE_ENV build sharing the same root)
  //   are pruned only once unused for `generationTtlMs`.
  // - In-flight `.tmp` files written by an overlapping build are skipped while recent.
  // - Watch builds and failed builds never prune (partial graph).
  plugin.closeBundle = async function (...args) {
    if (!this?.meta?.watchMode) {
      await closeResources()
      if (active && !buildFailed && cacheRoot && cacheDir && used.size > 0) {
        try {
          const now = Date.now()
          // Touch this generation directory so sibling builds know it was just used.
          try {
            const nowSec = now / 1000
            fs.utimesSync(cacheDir, nowSec, nowSec)
          } catch {
            // Non-fatal on read-only or unsupported filesystems.
          }
          for (const name of fs.readdirSync(cacheRoot)) {
            if (name === generation) continue
            const sibling = path.join(cacheRoot, name)
            try {
              const ageMs = now - fs.statSync(sibling).mtimeMs
              if (generationTtlMs <= 0 || ageMs >= generationTtlMs) {
                fs.rmSync(sibling, { recursive: true, force: true })
              }
            } catch {
              // Already removed or unreadable.
            }
          }
          for (const name of fs.readdirSync(cacheDir)) {
            const file = path.join(cacheDir, name)
            if (used.has(file)) continue
            if (name.endsWith('.tmp')) {
              try {
                if (now - fs.statSync(file).mtimeMs < TMP_GRACE_MS) continue
              } catch {
                continue
              }
            }
            fs.rmSync(file, { force: true })
          }
        } catch {
          // Nothing cached yet or read-only filesystem.
        }
      }
    }
    return origCloseBundle?.apply(this, args)
  }

  return plugin
}
