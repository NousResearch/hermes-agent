#!/usr/bin/env node
/**
 * Workspace TypeScript typecheck launcher.
 *
 * Uses `tsrs` on every host tsrs publishes a native `@tsrs/*` package for (or
 * when `TSRS_BINARY` is set), and `tsc` on hosts it publishes none for (for
 * example Android ARM64 / Termux).
 *
 * A `--noEmit` check is incremental (`withIncremental`): the checker keeps its build info under
 * node_modules/.cache/hermes-tsbuildinfo and re-checks only what changed since the last run, so
 * a CI cache of that directory (js-tests.yml) carries the work across runs too.
 */

import { execFileSync, spawnSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { existsSync, lstatSync, mkdirSync, readFileSync, realpathSync } from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const REPO_FALLBACK = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..')

export function detectMusl() {
  try {
    return readFileSync('/usr/bin/ldd', 'utf8').includes('musl')
  } catch {
    // ldd is not always installed at /usr/bin/ldd.
  }

  if (typeof process.report?.getReport === 'function') {
    const excludeNetwork = process.report.excludeNetwork
    try {
      process.report.excludeNetwork = true
      const report = process.report.getReport()
      if (report?.header?.glibcVersionRuntime) {
        return false
      }
      if (report?.sharedObjects?.some(file => file.includes('libc.musl-') || file.includes('ld-musl-'))) {
        return true
      }
    } catch {
      // Fall through to ldd --version probe.
    } finally {
      process.report.excludeNetwork = excludeNetwork
    }
  }

  try {
    return execFileSync('ldd', ['--version'], {
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'pipe']
    }).includes('musl')
  } catch (error) {
    return `${error?.stdout ?? ''}${error?.stderr ?? ''}`.includes('musl')
  }
}

export function platformPackageName(platform = process.platform, arch = process.arch, musl = false) {
  const suffix = platform === 'linux' ? (musl ? '-musl' : '-gnu') : ''
  return `@tsrs/${platform}-${arch}${suffix}`
}

export function findPackageFile(startDir, ...segments) {
  return findPackageFileWithin(startDir, null, true, ...segments)
}

export function findPackageFileWithin(startDir, stopDir, allowRepoFallback, ...segments) {
  let dir = path.resolve(startDir)
  const boundary = stopDir ? path.resolve(stopDir) : null
  for (;;) {
    const candidate = path.join(dir, 'node_modules', ...segments)
    if (existsSync(candidate)) {
      return candidate
    }
    if (boundary && dir === boundary) {
      break
    }
    const parent = path.dirname(dir)
    if (parent === dir) {
      break
    }
    dir = parent
  }
  if (!allowRepoFallback) {
    return null
  }
  const fallback = path.join(REPO_FALLBACK, 'node_modules', ...segments)
  return existsSync(fallback) ? fallback : null
}

/**
 * Choose `tsrs`, or `tsc` on a host tsrs ships no native package for (for example Android
 * ARM64 / Termux). A host tsrs supports always gets tsrs: a missing native package there is a
 * broken install, and tsrs's own launcher reports it instead of silently checking with tsc.
 */
export function resolveTypechecker({
  cwd = process.cwd(),
  stopDir = null,
  allowRepoFallback = true,
  platform = process.platform,
  arch = process.arch,
  env = process.env,
  isMusl = detectMusl
} = {}) {
  const tsrsBin = findPackageFileWithin(cwd, stopDir, allowRepoFallback, 'tsrs', 'bin', 'tsrs')
  const tsrsPkgPath = findPackageFileWithin(cwd, stopDir, allowRepoFallback, 'tsrs', 'package.json')
  if (!tsrsBin || !tsrsPkgPath) {
    throw new Error(`tsrs is not installed under ${cwd}${allowRepoFallback ? ` or ${REPO_FALLBACK}` : ''}; run pnpm install`)
  }

  if (env.TSRS_BINARY) {
    return { tool: 'tsrs', bin: tsrsBin, reason: 'TSRS_BINARY' }
  }

  const supported = Object.keys(JSON.parse(readFileSync(tsrsPkgPath, 'utf8')).optionalDependencies ?? {})
  const pkgName = platformPackageName(platform, arch, platform === 'linux' && Boolean(isMusl()))
  const tscBin = findPackageFileWithin(cwd, stopDir, allowRepoFallback, 'typescript', 'bin', 'tsc')
  if (supported.includes(pkgName) || !tscBin) {
    return { tool: 'tsrs', bin: tsrsBin, reason: pkgName }
  }
  return { tool: 'tsc', bin: tscBin, reason: `unsupported host ${pkgName}` }
}

/**
 * `args` plus `--incremental --tsBuildInfoFile <file>` for a one-project `--noEmit` check, one
 * build-info file per checkout directory and argument list. The checker hashes every input file
 * into that file, so a stale or foreign one only costs a full check, never a wrong verdict.
 * Unchanged: a `--build` run (its tsconfig names its own), an explicit incremental setting,
 * `HERMES_TS_INCREMENTAL=0`, and a checkout whose node_modules is a link into another one (a
 * pre-push snapshot), which would write into the other checkout's cache.
 */
export function withIncremental(args, { cwd = process.cwd(), env = process.env, repo = REPO_FALLBACK } = {}) {
  const own = args.some(arg => ['-b', '--build', '--incremental', '--tsBuildInfoFile'].includes(arg))
  const modules = path.join(repo, 'node_modules')
  if (env.HERMES_TS_INCREMENTAL === '0' || own || !args.includes('--noEmit') || !existsSync(modules)) {
    return args
  }
  if (lstatSync(modules).isSymbolicLink()) {
    return args
  }
  const key = createHash('sha256').update([path.resolve(cwd), ...args].join('\0')).digest('hex').slice(0, 16)
  const file = path.join(modules, '.cache', 'hermes-tsbuildinfo', `${key}.tsbuildinfo`)
  return [...args, '--incremental', '--tsBuildInfoFile', file]
}

/**
 * Resolve a working workspace-local `tsrs` binary inside `source` (never escaping to the
 * repo fallback), verified with `--version` so hosts/sandboxes that cannot launch the
 * native binary fall back cleanly to JS `tsc`.
 */
export function resolveSourceTsrs(source, root) {
  let resolved
  try {
    resolved = resolveTypechecker({ cwd: root, stopDir: source, allowRepoFallback: false })
  } catch {
    return null
  }
  if (resolved.tool !== 'tsrs') return null
  const probe = spawnSync(process.execPath, [resolved.bin, '--version'], { stdio: 'ignore' })
  return !probe.error && probe.status === 0 ? resolved.bin : null
}

function stripJsoncComments(text) {
  let out = ''
  let inString = false
  for (let i = 0; i < text.length; i++) {
    const ch = text[i]
    if (inString) {
      out += ch
      if (ch === '\\' && i + 1 < text.length) out += text[++i]
      else if (ch === '"') inString = false
      continue
    }
    if (ch === '"') {
      inString = true
      out += ch
    } else if (ch === '/' && text[i + 1] === '/') {
      while (i < text.length && text[i] !== '\n') i++
      if (i < text.length) out += '\n'
    } else if (ch === '/' && text[i + 1] === '*') {
      i += 2
      while (i + 1 < text.length && !(text[i] === '*' && text[i + 1] === '/')) i++
      i++
    } else {
      out += ch
    }
  }
  return out
}

function stripTrailingCommas(text) {
  let out = ''
  let inString = false
  for (let i = 0; i < text.length; i++) {
    const ch = text[i]
    if (inString) {
      out += ch
      if (ch === '\\' && i + 1 < text.length) out += text[++i]
      else if (ch === '"') inString = false
      continue
    }
    if (ch === '"') {
      inString = true
      out += ch
    } else if (ch === ',') {
      let j = i + 1
      while (j < text.length && /\s/.test(text[j])) j++
      if (text[j] === '}' || text[j] === ']') continue
      out += ch
    } else {
      out += ch
    }
  }
  return out
}

function parseJsonc(text) {
  return JSON.parse(stripTrailingCommas(stripJsoncComments(text.replace(/^\uFEFF/, ''))))
}

function collectTsconfigProjects(configPath, projects, visited) {
  const resolved = path.resolve(configPath)
  if (visited.has(resolved)) return true
  if (!existsSync(resolved)) return false
  visited.add(resolved)
  let config
  try {
    config = parseJsonc(readFileSync(resolved, 'utf8'))
  } catch {
    return false
  }
  const hasReferences = Array.isArray(config.references) && config.references.length > 0
  if (hasReferences) {
    const dir = path.dirname(resolved)
    for (const ref of config.references) {
      if (!ref?.path) return false
      const refPath = path.resolve(dir, ref.path)
      const refConfig = refPath.endsWith('.json') ? refPath : path.join(refPath, 'tsconfig.json')
      if (!collectTsconfigProjects(refConfig, projects, visited)) return false
    }
  }
  const emptySolutionRoot = hasReferences
    && Array.isArray(config.files) && config.files.length === 0
    && config.include === undefined
  if (!emptySolutionRoot) projects.push(resolved)
  return true
}

/**
 * Typecheck `tsconfig.json` (and any nested solution `references`) using `tsrs`, storing
 * `.tsbuildinfo` files inside `buildInfoDir` keyed by project config path hash. Pass a
 * scratch directory for read-only out-of-tree builds, or `.cache/hermes-tsbuildinfo` for
 * in-tree builds to reuse incremental state across runs. Returns `false` if any config
 * cannot be parsed as JSONC (letting the caller fall back to JS `tsc`).
 */
export function typecheckWithTsrs(tsrsBin, root, buildInfoDir, tsconfigName = 'tsconfig.json') {
  const tsconfigPath = path.join(root, tsconfigName)
  if (!existsSync(tsconfigPath)) return false
  const projects = []
  if (!collectTsconfigProjects(tsconfigPath, projects, new Set())) return false
  mkdirSync(buildInfoDir, { recursive: true })
  for (const projectConfig of projects) {
    const key = createHash('sha256').update(projectConfig).digest('hex').slice(0, 16)
    const buildInfo = path.join(buildInfoDir, `ts-${key}.tsbuildinfo`)
    const res = spawnSync(
      process.execPath,
      [tsrsBin, '-p', projectConfig, '--noEmit', '--incremental', '--tsBuildInfoFile', buildInfo],
      { cwd: root, encoding: 'utf8', maxBuffer: Infinity, stdio: ['ignore', 'pipe', 'pipe'] },
    )
    if (res.error) throw res.error
    if (res.status !== 0) {
      const output = `${res.stdout ?? ''}${res.stderr ?? ''}`.trim()
      throw new Error(`TypeScript build failed (${res.status ?? 1})\n${output}`)
    }
  }
  return true
}

export function runTypecheck(args, options = {}) {
  const cwd = options.cwd ?? process.cwd()
  const resolved = resolveTypechecker({ ...options, cwd })
  if (resolved.tool === 'tsc') {
    process.stderr.write(`run-tsrs: tsrs has no native package for this host (${resolved.reason}); using tsc\n`)
  }
  const res = spawnSync(process.execPath, [resolved.bin, ...withIncremental(args, { cwd, env: options.env ?? process.env })], {
    cwd,
    env: options.env ?? process.env,
    stdio: 'inherit'
  })

  if (res.error) {
    process.stderr.write(`run-tsrs: failed to run ${resolved.tool}: ${res.error.message}\n`)
    return 1
  }
  if (res.signal) {
    process.kill(process.pid, res.signal)
    return 1
  }
  return res.status ?? 1
}

// Node runs the main module from its realpath, so compare realpaths: a symlinked argv[1] must
// not skip the check and exit 0.
const isEntrypoint =
  process.argv[1] && existsSync(process.argv[1]) && realpathSync(process.argv[1]) === fileURLToPath(import.meta.url)

if (isEntrypoint) {
  process.exitCode = runTypecheck(process.argv.slice(2))
}
