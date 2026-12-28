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
import { existsSync, lstatSync, readFileSync, realpathSync } from 'node:fs'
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
  let dir = path.resolve(startDir)
  for (;;) {
    const candidate = path.join(dir, 'node_modules', ...segments)
    if (existsSync(candidate)) {
      return candidate
    }
    const parent = path.dirname(dir)
    if (parent === dir) {
      break
    }
    dir = parent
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
  platform = process.platform,
  arch = process.arch,
  env = process.env,
  isMusl = detectMusl
} = {}) {
  const tsrsBin = findPackageFile(cwd, 'tsrs', 'bin', 'tsrs')
  const tsrsPkgPath = findPackageFile(cwd, 'tsrs', 'package.json')
  if (!tsrsBin || !tsrsPkgPath) {
    throw new Error(`tsrs is not installed under ${cwd} or ${REPO_FALLBACK}; run pnpm install`)
  }

  if (env.TSRS_BINARY) {
    return { tool: 'tsrs', bin: tsrsBin, reason: 'TSRS_BINARY' }
  }

  const supported = Object.keys(JSON.parse(readFileSync(tsrsPkgPath, 'utf8')).optionalDependencies ?? {})
  const pkgName = platformPackageName(platform, arch, platform === 'linux' && Boolean(isMusl()))
  const tscBin = findPackageFile(cwd, 'typescript', 'bin', 'tsc')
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
