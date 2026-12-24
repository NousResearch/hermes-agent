import crypto from 'node:crypto'
import fs from 'node:fs'
import { createRequire } from 'node:module'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { Worker } from 'node:worker_threads'
import { createBabelCompiler } from './react-compiler-worker.mjs'

const THIS_FILE = fileURLToPath(import.meta.url)
const WORKER_URL = new URL('./react-compiler-worker.mjs', import.meta.url)
const WORKER_FILE = fileURLToPath(WORKER_URL)

export const COMPILER_CACHE_ROOT_PLUGIN = 'hermes:compiler-cache-root'

const TRUTHY = new Set(['1', 'true', 'yes', 'on'])
const DEFAULT_MAX_WORKERS = 6
const WORKER_OLD_GEN_LIMIT_MB = 512
const MAX_INFLIGHT_PER_WORKER = 2
const DEFAULT_POOL_MIN_MISSES = 6
const MAX_POOL_CRASHES = 2
const DEFAULT_GENERATION_TTL_MS = 7 * 24 * 60 * 60 * 1000
const ENTRY_TOUCH_INTERVAL_MS = 60 * 60 * 1000
const TMP_GRACE_MS = 10 * 60 * 1000

const DEFAULT_BABEL_INCLUDE = [/\.(?:[jt]sx?|[cm][jt]s)(?:$|\?)/]
const DEFAULT_BABEL_EXCLUDE = [/[/\\]node_modules[/\\]|^\0rolldown\/runtime\.js$/]

const TOOLCHAIN_PACKAGES = [
  '@babel/core',
  'babel-plugin-react-compiler',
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
 * defaults to physical-core count (`ceil(cores / 2)`, max 6) to avoid SMT/GC
 * oversubscription and excessive cold RSS, and caps worker count by host / cgroup
 * memory so 2-4 GiB VPS hosts never swap-thrash.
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
  const workerBudget = explicitThreads !== null ? explicitThreads - 1 : Math.ceil(cores / 2)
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

// A single generation must traverse and hash the same manifest bytes. Keep the
// snapshot local to this resolution so reinstalls are visible on the next build.
function readManifest(file, manifests) {
  if (!manifests.has(file)) {
    const bytes = fs.readFileSync(file)
    manifests.set(file, { bytes, data: JSON.parse(bytes) })
  }
  return manifests.get(file)
}

function findOwningManifest(entryFile, pkgName, manifests) {
  let dir = path.dirname(entryFile)
  for (;;) {
    const candidate = path.join(dir, 'package.json')
    if (fs.existsSync(candidate)) {
      try {
        const parsed = readManifest(candidate, manifests).data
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

function resolveOnePackage(req, pkgName, manifests) {
  let manifestPath = null
  let realEntry = null
  try {
    const entry = req.resolve(pkgName)
    realEntry = fs.realpathSync(entry)
    manifestPath = findOwningManifest(realEntry, pkgName, manifests)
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
 * Resolve each toolchain package and its transitive runtime `dependencies` closure
 * via owning `package.json` manifests (excluding `peerDependencies` so unrelated
 * `vite`/`rolldown`/`esbuild`/`postcss` bumps never invalidate cached Babel output).
 * Walking `dependencies` ensures packages resolved under distinct majors (e.g.
 * `babel-plugin-react-compiler`'s `@babel/types@7.x` alongside `@babel/core`'s
 * `@babel/types@8.x`) are all hashed into the cache generation.
 */
export function resolveToolchainPackages(cwd, manifests = new Map()) {
  const requireFromWorkspace = createRequire(path.join(cwd, 'package.json'))
  const resolved = TOOLCHAIN_PACKAGES.map(name => resolveOnePackage(requireFromWorkspace, name, manifests))
  const visitedManifests = new Set(resolved.map(pkg => pkg.manifestPath))

  // Appending newly discovered dependencies to this traversal also builds the result.
  for (const current of resolved) {
    if (!current.manifestPath) continue
    let manifest
    try {
      manifest = readManifest(current.manifestPath, manifests).data
    } catch {
      continue
    }
    const deps = Object.keys(manifest.dependencies ?? {}).sort()
    if (deps.length === 0) continue
    const reqFromPkg = createRequire(current.manifestPath)
    for (const depName of deps) {
      const dep = resolveOnePackage(reqFromPkg, depName, manifests)
      if (!dep.manifestPath || visitedManifests.has(dep.manifestPath)) continue
      visitedManifests.add(dep.manifestPath)
      resolved.push(dep)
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

function hashToolchainPackage(identity, pkg, manifests) {
  identity.update(`pkg:${pkg.name}\0`)
  if (!pkg.manifestPath) {
    identity.update('missing\0')
    return
  }
  // Hash the pnpm virtual-store slot (which encodes peer sets and patches without leaking
  // checkout paths so Desktop and .build/webapp-workspace share one generation) + manifest.
  if (pkg.slot) identity.update(pkg.slot).update('\0')
  identity.update(manifests.get(pkg.manifestPath)?.bytes ?? fs.readFileSync(pkg.manifestPath)).update('\0')
}

function computeGeneration({ cwd, toolchain, env, sourceMap, compilerOptions }) {
  const identity = crypto.createHash('sha256')
  const manifests = new Map()
  const packages = resolveToolchainPackages(cwd, manifests).map(pkg => ({
    ...pkg,
    slot: pnpmVirtualStoreSlot(pkg.realEntry),
  }))
  packages.sort((a, b) =>
    compareAscii(a.name, b.name)
    || compareAscii(a.slot, b.slot)
    || compareAscii(a.manifestPath ?? '', b.manifestPath ?? ''),
  )
  for (const pkg of packages) hashToolchainPackage(identity, pkg, manifests)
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

function createBabelErrorFromWorker(error) {
  const err = new Error(`[BabelError] ${error.message}`)
  Object.assign(err, {
    loc: error.loc,
    pos: error.pos,
    code: error.code,
    reasonCode: error.reasonCode,
    isBabelError: true,
    ...(error.code || error.reasonCode ? { pluginCode: `${error.code}:${error.reasonCode}` } : {}),
  })
  return err
}

/**
 * Lazy pool of worker threads running `@babel/core` + `babel-plugin-react-compiler`
 * with Longest-Processing-Time-first (LPT) scheduling and 2-deep pipelining per worker
 * so workers stay busy even while the main thread runs CSS or bundler hooks.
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
  const queue = []
  let nextSeq = 1
  let disposed = false

  function removeWorker(entry) {
    const idx = workers.indexOf(entry)
    if (idx !== -1) workers.splice(idx, 1)
  }

  function spawnWorker() {
    const worker = new Worker(WORKER_URL, {
      workerData: { reactCompilerWorker: true, cwd, sourceMap, compilerOptions },
      execArgv: [],
      resourceLimits: { maxOldGenerationSizeMb: WORKER_OLD_GEN_LIMIT_MB },
    })
    const entry = { worker, inflight: new Map() }
    workers.push(entry)

    worker.on('message', ({ seq, result, error }) => {
      const job = entry.inflight.get(seq)
      if (!job) return
      entry.inflight.delete(seq)
      if (error) job.reject(createBabelErrorFromWorker(error))
      else job.resolve(result)
      if (!disposed) {
        if (entry.inflight.size === 0) worker.unref()
        pump()
      }
    })

    const onCrash = err => {
      removeWorker(entry)
      const failure = err instanceof Error ? err : new Error(String(err))
      // Workers execute messages strictly FIFO: only the first in-flight job was running
      // when the worker died. Reject that job and re-queue any pipelined follow-up job so
      // a single crash never double-counts against MAX_POOL_CRASHES or stalls the pool.
      const [running, ...requeue] = entry.inflight.values()
      entry.inflight.clear()
      if (running) running.reject(failure)
      if (!disposed) {
        for (const job of requeue) queue.push(job)
        pump()
      } else {
        for (const job of requeue) job.reject(failure)
      }
    }

    worker.on('error', onCrash)
    worker.on('exit', code => {
      if (entry.inflight.size > 0) onCrash(new Error(`React compiler worker exited unexpectedly (code ${code})`))
      else removeWorker(entry)
    })
    return entry
  }

  function pickWorker() {
    const idleEntry = workers.find(entry => entry.inflight.size === 0)
    if (idleEntry) return idleEntry
    if (workers.length < limit) return spawnWorker()
    return workers.find(entry => entry.inflight.size < MAX_INFLIGHT_PER_WORKER) ?? null
  }

  function pump() {
    while (!disposed && queue.length > 0) {
      let entry
      try {
        entry = pickWorker()
      } catch (err) {
        for (const job of queue.splice(0)) job.reject(err)
        return
      }
      if (!entry) break
      // Longest-Processing-Time-first: dispatch the largest queued file next so
      // 50-70 KB components never land as tail stragglers while other workers sit idle.
      let bestIdx = 0
      for (let i = 1; i < queue.length; i++) {
        if (queue[i].code.length > queue[bestIdx].code.length) bestIdx = i
      }
      const [job] = queue.splice(bestIdx, 1)
      entry.inflight.set(job.seq, job)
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
      const err = new Error('React compiler pool disposed before job ran')
      for (const job of queue.splice(0)) job.reject(err)
      const closing = workers.splice(0)
      for (const entry of closing) {
        const pending = [...entry.inflight.values()]
        entry.inflight.clear()
        for (const job of pending) job.reject(err)
      }
      await Promise.allSettled(closing.map(({ worker }) => worker.terminate()))
    },
  }
}

function reportBabelError(ctx, err) {
  if (ctx?.error) {
    ctx.error({
      message: err.message,
      loc: err.loc,
      pos: err.pos,
      cause: err,
      pluginCode: err.pluginCode,
    })
  }
}

function pruneCache({ cacheRoot, cacheDir, generation, used, generationTtlMs }) {
  try {
    const now = Date.now()
    const nowSec = now / 1000
    // Touch this generation directory so sibling builds know it was just used.
    try {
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
      try {
        const ageMs = now - fs.statSync(file).mtimeMs
        if (used.has(file)) {
          // Refresh mtime lazily so active entries stay younger than generationTtlMs
          // without issuing utimes on every warm build.
          if (ageMs >= ENTRY_TOUCH_INTERVAL_MS) fs.utimesSync(file, nowSec, nowSec)
          continue
        }
        if (name.endsWith('.tmp')) {
          if (ageMs >= TMP_GRACE_MS) fs.rmSync(file, { force: true })
          continue
        }
        // Keep recently used entries across branch switches until generationTtlMs expires.
        if (generationTtlMs <= 0 || ageMs >= generationTtlMs) {
          fs.rmSync(file, { force: true })
        }
      } catch {
        // Already removed or unreadable.
      }
    }
  } catch {
    // Nothing cached yet or read-only filesystem.
  }
}

/**
 * Wrap `@rolldown/plugin-babel` (or a lazy build plugin) with:
 * 1. A content-addressed on-disk cache outside `node_modules` keyed on the resolved
 *    `@babel/core` + `babel-plugin-react-compiler` `dependencies` closure, config files,
 *    compiler options, `NODE_ENV`, and sourcemap mode. Sourcemap-less production entries
 *    are stored as raw `.js` and written asynchronously.
 * 2. A lazy, memory-capped, LPT-scheduled, 2-deep pipelined worker pool for parallel cold
 *    compiles that keeps small incremental edits in-process and recovers cleanly from
 *    individual worker crashes.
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
  poolMinMisses = DEFAULT_POOL_MIN_MISSES,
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
  let cacheDirExisted = false
  let used = new Set()
  let writeSeq = 0
  let pool = null
  let poolBroken = false
  let poolCrashes = 0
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
    poolCrashes = 0
    customDisposed = false
    missesSeen = 0
    resolvedMaxWorkers = active && useWorkerPool && !compile ? computeWorkerCount({ env, maxWorkers }) : 0
    if (active) {
      const overridePlugin = config.plugins?.find(p => p?.name === COMPILER_CACHE_ROOT_PLUGIN)
      cacheRoot = overridePlugin ? (overridePlugin.api?.cacheRoot ?? null) : defaultCacheRoot
      if (cacheRoot) {
        generation = computeGeneration({ cwd, toolchain, env, sourceMap: needSourceMap, compilerOptions })
        cacheDir = path.join(cacheRoot, generation)
        cacheDirExisted = fs.existsSync(cacheDir)
      } else {
        cacheDir = null
        cacheDirExisted = false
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
    // Keep small incremental edits on a warm cache in-process (zero worker startup cost),
    // but fan out immediately on miss #1 when the cache directory is cold so the main
    // thread never pays Babel load + sequential compiles before spawning workers.
    const effectiveMinMisses = cacheDirExisted ? poolMinMisses : 1
    if (resolvedMaxWorkers > 0 && !poolBroken && missesSeen >= effectiveMinMisses) {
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
          reportBabelError(ctx, err)
          throw err
        }
        // Retry this job in-process; only disable the whole pool after repeated worker failures.
        poolCrashes++
        if (poolCrashes >= MAX_POOL_CRASHES) {
          poolBroken = true
          await closeResources()
        }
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

  // Keep current entries fresh while avoiding cross-build or branch-switch clobbering:
  // - Sibling generations and unused entries in the active generation are pruned once
  //   unused for `generationTtlMs`.
  // - In-flight `.tmp` files written by an overlapping build are skipped while recent.
  // - Watch builds and failed builds never prune (partial graph).
  plugin.closeBundle = async function (...args) {
    if (!this?.meta?.watchMode) {
      await closeResources()
      if (active && !buildFailed && cacheRoot && cacheDir && used.size > 0) {
        pruneCache({ cacheRoot, cacheDir, generation, used, generationTtlMs })
      }
    }
    return origCloseBundle?.apply(this, args)
  }

  return plugin
}

/**
 * React Compiler Vite plugin that defers importing `@babel/core` and
 * `babel-plugin-react-compiler` until the first cache miss (or first dev transform),
 * avoiding ~60-85 ms of Babel startup on 100% cache-hit warm builds while matching
 * `@rolldown/plugin-babel` + `reactCompilerPreset`'s filter, `optimizeDeps`,
 * `applyToEnvironment`, and parser options.
 */
export function createReactCompilerBuildPlugin({
  cwd,
  codeFilter,
  compilerOptions = {},
  ...cacheOptions
}) {
  let needSourceMap = false
  let compileSource = null

  const getCompiler = () => {
    if (!compileSource) {
      compileSource = createBabelCompiler({ cwd, sourceMap: needSourceMap, compilerOptions })
    }
    return compileSource
  }

  const plugin = {
    name: 'hermes:react-compiler-cache',
    enforce: 'pre',
    config() {
      return { optimizeDeps: { include: ['react/compiler-runtime'] } }
    },
    applyToEnvironment(environment) {
      return environment?.config?.consumer === 'client'
    },
    configResolved(config) {
      needSourceMap = config.command !== 'build' || Boolean(config.build?.sourcemap)
      compileSource = null
    },
    transform: {
      filter: {
        id: { include: DEFAULT_BABEL_INCLUDE, exclude: DEFAULT_BABEL_EXCLUDE },
        code: Array.isArray(codeFilter) ? codeFilter : [codeFilter],
      },
      async handler(code, id) {
        try {
          return getCompiler()(code, id)
        } catch (err) {
          if (err?.isBabelError) reportBabelError(this, err)
          throw err
        }
      },
    },
  }

  return withReactCompilerCache(plugin, { cwd, compilerOptions, ...cacheOptions })
}
