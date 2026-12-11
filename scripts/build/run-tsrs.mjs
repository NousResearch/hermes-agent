#!/usr/bin/env node
/**
 * Workspace TypeScript typecheck launcher.
 *
 * Uses `tsrs` on every host tsrs publishes a native `@tsrs/*` package for (or
 * when `TSRS_BINARY` is set), and `tsc` on hosts it publishes none for (for
 * example Android ARM64 / Termux).
 */

import { execFileSync, spawnSync } from 'node:child_process'
import { existsSync, readFileSync, realpathSync } from 'node:fs'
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

export function runTypecheck(args, options = {}) {
  const cwd = options.cwd ?? process.cwd()
  const resolved = resolveTypechecker({ ...options, cwd })
  if (resolved.tool === 'tsc') {
    process.stderr.write(`run-tsrs: tsrs has no native package for this host (${resolved.reason}); using tsc\n`)
  }
  const res = spawnSync(process.execPath, [resolved.bin, ...args], {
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
