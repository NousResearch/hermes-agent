#!/usr/bin/env node
/**
 * Workspace TypeScript typecheck launcher.
 *
 * Uses `tsrs` on platforms with an installed `@tsrs/*` native binary (or when
 * `TSRS_BINARY` is explicitly set) and transparently falls back to `tsc` on
 * hosts without a native binary (for example Android ARM64 / Termux).
 */

import { execFileSync, spawnSync } from 'node:child_process'
import { existsSync, readFileSync, realpathSync } from 'node:fs'
import { createRequire } from 'node:module'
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
      if (
        report?.sharedObjects?.some(
          file => file.includes('libc.musl-') || file.includes('ld-musl-')
        )
      ) {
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

function defaultHasNativeBinary(tsrsPkgPath, pkgName, platform) {
  try {
    // Follow pnpm's node_modules symlink into the virtual store so sibling
    // `@tsrs/*` optional dependencies resolve beside `tsrs/package.json`.
    const realPkgPath = realpathSync(tsrsPkgPath)
    const req = createRequire(realPkgPath)
    const pkgJsonPath = req.resolve(`${pkgName}/package.json`)
    const exeName = platform === 'win32' ? 'tsrs.exe' : 'tsrs'
    return existsSync(path.join(path.dirname(pkgJsonPath), exeName))
  } catch {
    return false
  }
}

/**
 * Choose `tsrs` when the current host has a native binary (or `TSRS_BINARY` is
 * set), otherwise fall back to `tsc`.
 */
export function resolveTypechecker({
  cwd = process.cwd(),
  platform = process.platform,
  arch = process.arch,
  env = process.env,
  isMusl = detectMusl,
  hasNativeBinary
} = {}) {
  const tsrsBin = findPackageFile(cwd, 'tsrs', 'bin', 'tsrs')
  const tsrsPkgPath = findPackageFile(cwd, 'tsrs', 'package.json')
  const tscBin = findPackageFile(cwd, 'typescript', 'bin', 'tsc')

  if (env.TSRS_BINARY && tsrsBin) {
    return { tool: 'tsrs', bin: tsrsBin, reason: 'TSRS_BINARY' }
  }

  if (tsrsBin && tsrsPkgPath) {
    let supported = []
    try {
      const pkg = JSON.parse(readFileSync(tsrsPkgPath, 'utf8'))
      supported = Object.keys(pkg.optionalDependencies ?? {})
    } catch {
      supported = []
    }

    const musl = platform === 'linux' ? Boolean(isMusl()) : false
    const pkgName = platformPackageName(platform, arch, musl)
    const checkBinary =
      hasNativeBinary ?? (name => defaultHasNativeBinary(tsrsPkgPath, name, platform))

    if (supported.includes(pkgName) && checkBinary(pkgName)) {
      return { tool: 'tsrs', bin: tsrsBin, reason: pkgName }
    }

    if (tscBin) {
      const reason = supported.includes(pkgName)
        ? `missing optional package ${pkgName}`
        : `unsupported host ${pkgName}`
      return { tool: 'tsc', bin: tscBin, reason }
    }

    return { tool: 'tsrs', bin: tsrsBin, reason: 'tsc unavailable' }
  }

  if (tscBin) {
    return { tool: 'tsc', bin: tscBin, reason: 'tsrs unavailable' }
  }

  throw new Error('Could not locate node_modules/tsrs/bin/tsrs or node_modules/typescript/bin/tsc')
}

export function runTypecheck(args, options = {}) {
  const cwd = options.cwd ?? process.cwd()
  const resolved = resolveTypechecker({ ...options, cwd })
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

const isEntrypoint =
  process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)

if (isEntrypoint) {
  process.exitCode = runTypecheck(process.argv.slice(2))
}
