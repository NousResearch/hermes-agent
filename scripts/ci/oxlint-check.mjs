#!/usr/bin/env node
/**
 * Workspace Oxlint runner with full-tree error enforcement and diff-scoped
 * warning ratcheting.
 *
 * - Any error anywhere in the workspace fails immediately (exit 1).
 * - Warnings on lines added or modified in the current diff (or in untracked
 *   files) fail (exit 1), preventing new warnings without brittle global
 *   warning-count caps that break unrelated PRs when main drifts.
 * - Pre-existing warnings on untouched lines are summarized without failing.
 *
 * Usage:
 *   node scripts/ci/oxlint-check.mjs [--base <git-ref>] <targets...>
 */

import { execFileSync, spawnSync } from 'node:child_process'
import { existsSync, realpathSync } from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const REPO_FALLBACK = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..')

function toPosix(filePath) {
  return filePath.split(path.sep).join('/')
}

/**
 * Walk upward from `startDir` (then fall back to the repository root) to find
 * Oxlint's Node CLI entry point so invocation is cross-platform.
 */
export function findOxlintBin(startDir) {
  let dir = path.resolve(startDir)
  for (;;) {
    const candidate = path.join(dir, 'node_modules', 'oxlint', 'bin', 'oxlint')
    if (existsSync(candidate)) {
      return candidate
    }
    const parent = path.dirname(dir)
    if (parent === dir) {
      break
    }
    dir = parent
  }
  const fallback = path.join(REPO_FALLBACK, 'node_modules', 'oxlint', 'bin', 'oxlint')
  if (existsSync(fallback)) {
    return fallback
  }
  throw new Error('Could not locate node_modules/oxlint/bin/oxlint')
}

/**
 * Parse unified diff (`git diff -U0 --no-renames`) into inclusive 1-indexed
 * added/modified line ranges per repo-relative POSIX path.
 */
export function parseDiffAddedLines(diffText) {
  const rangesByFile = new Map()
  let currentFile = null

  for (const line of diffText.split('\n')) {
    if (line.startsWith('+++ b/')) {
      currentFile = line.slice(6).replace(/\r$/, '')
      if (!rangesByFile.has(currentFile)) {
        rangesByFile.set(currentFile, [])
      }
      continue
    }
    if (line.startsWith('+++ /dev/null')) {
      currentFile = null
      continue
    }
    if (!currentFile || !line.startsWith('@@ ')) {
      continue
    }
    const match = /\+(\d+)(?:,(\d+))?/.exec(line)
    if (!match) {
      continue
    }
    const start = Number(match[1])
    const count = match[2] === undefined ? 1 : Number(match[2])
    if (count > 0) {
      rangesByFile.get(currentFile).push([start, start + count - 1])
    }
  }
  return rangesByFile
}

function runGit(repoRoot, args) {
  return execFileSync('git', ['-c', 'core.quotepath=false', ...args], {
    cwd: repoRoot,
    encoding: 'utf8',
    maxBuffer: 64 * 1024 * 1024,
    stdio: ['ignore', 'pipe', 'pipe']
  })
}

function tryGit(repoRoot, args) {
  const res = spawnSync('git', ['-c', 'core.quotepath=false', ...args], {
    cwd: repoRoot,
    encoding: 'utf8',
    maxBuffer: 64 * 1024 * 1024,
    stdio: ['ignore', 'pipe', 'pipe']
  })
  return res.status === 0 ? res.stdout : null
}

function listUntrackedFiles(repoRoot, workspaceRel) {
  const out = tryGit(repoRoot, ['ls-files', '--others', '--exclude-standard', '--', workspaceRel])
  if (!out) {
    return new Set()
  }
  return new Set(
    out
      .split('\n')
      .map(s => s.replace(/\r$/, '').trim())
      .filter(Boolean)
  )
}

/**
 * Resolve the diff scope for warning checks in `cwd`.
 */
export function collectChangedScope({ cwd, base = null }) {
  const realCwd = realpathSync(cwd)
  const topOut = tryGit(realCwd, ['rev-parse', '--show-toplevel'])
  if (!topOut) {
    return {
      available: false,
      label: 'not a git repository',
      repoRoot: realCwd,
      rangesByFile: new Map(),
      untrackedFiles: new Set()
    }
  }
  const repoRoot = realpathSync(topOut.trim())
  const workspaceRel = toPosix(path.relative(repoRoot, realCwd)) || '.'

  if (base) {
    const diffText = runGit(repoRoot, ['diff', '-U0', '--no-renames', base, '--', workspaceRel])
    return {
      available: true,
      label: base,
      repoRoot,
      rangesByFile: parseDiffAddedLines(diffText),
      untrackedFiles: listUntrackedFiles(repoRoot, workspaceRel)
    }
  }

  const status = tryGit(repoRoot, ['status', '--porcelain=v1', '--', workspaceRel]) ?? ''
  if (status.trim().length > 0) {
    const hasHead = tryGit(repoRoot, ['rev-parse', '--verify', '--quiet', 'HEAD']) !== null
    const diffText = hasHead
      ? runGit(repoRoot, ['diff', '-U0', '--no-renames', 'HEAD', '--', workspaceRel])
      : ''
    const untrackedFiles = listUntrackedFiles(repoRoot, workspaceRel)
    if (!hasHead) {
      for (const line of status.split('\n')) {
        const entry = line.slice(3).replace(/\r$/, '').trim()
        if (entry) {
          untrackedFiles.add(entry)
        }
      }
    }
    return {
      available: true,
      label: hasHead ? 'working-tree vs HEAD' : 'unborn branch',
      repoRoot,
      rangesByFile: parseDiffAddedLines(diffText),
      untrackedFiles
    }
  }

  const hasParent = tryGit(repoRoot, ['rev-parse', '--verify', '--quiet', 'HEAD^1']) !== null
  if (!hasParent) {
    return {
      available: false,
      label: 'no HEAD^1 parent commit',
      repoRoot,
      rangesByFile: new Map(),
      untrackedFiles: new Set()
    }
  }

  const diffText = runGit(repoRoot, ['diff', '-U0', '--no-renames', 'HEAD^1', 'HEAD', '--', workspaceRel])
  return {
    available: true,
    label: 'HEAD^1..HEAD',
    repoRoot,
    rangesByFile: parseDiffAddedLines(diffText),
    untrackedFiles: new Set()
  }
}

function diagnosticLocation(diag) {
  const span = diag.labels?.[0]?.span
  return {
    line: typeof span?.line === 'number' ? span.line : null,
    column: typeof span?.column === 'number' ? span.column : null
  }
}

/**
 * Partition Oxlint JSON diagnostics into workspace-wide errors, diff-scoped
 * new warnings, and pre-existing warnings outside the diff.
 */
export function evaluateDiagnostics({ diagnostics, cwd, scope }) {
  const realCwd = realpathSync(cwd)
  const errors = []
  const newWarnings = []
  let preExistingWarnings = 0

  for (const diag of diagnostics) {
    if (diag.severity === 'error') {
      errors.push(diag)
      continue
    }
    if (diag.severity !== 'warning') {
      continue
    }
    if (!scope.available) {
      preExistingWarnings += 1
      continue
    }
    const repoRel = toPosix(path.relative(scope.repoRoot, path.resolve(realCwd, diag.filename)))
    if (scope.untrackedFiles.has(repoRel)) {
      newWarnings.push(diag)
      continue
    }
    const ranges = scope.rangesByFile.get(repoRel)
    if (!ranges || ranges.length === 0) {
      preExistingWarnings += 1
      continue
    }
    const { line } = diagnosticLocation(diag)
    const inDiff = line === null || ranges.some(([start, end]) => line >= start && line <= end)
    if (inDiff) {
      newWarnings.push(diag)
    } else {
      preExistingWarnings += 1
    }
  }

  return { errors, newWarnings, preExistingWarnings }
}

function formatDiagnostic(diag, kind) {
  const { line, column } = diagnosticLocation(diag)
  const loc = line !== null ? `:${line}${column !== null ? `:${column}` : ''}` : ''
  const code = diag.code ? ` [${diag.code}]` : ''
  return `${diag.filename}${loc} ${kind}${code} ${diag.message}`
}

function parseArgs(argv) {
  let base = process.env.OXLINT_WARN_BASE || null
  const targets = []
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i]
    if (arg === '--base') {
      base = argv[i + 1] ?? null
      i += 1
    } else if (arg.startsWith('--base=')) {
      base = arg.slice('--base='.length)
    } else if (arg === '--') {
      targets.push(...argv.slice(i + 1))
      break
    } else {
      targets.push(arg)
    }
  }
  return { base, targets }
}

export function runOxlintCheck(argv, { cwd = process.cwd() } = {}) {
  const { base, targets } = parseArgs(argv)
  const oxlintBin = findOxlintBin(cwd)
  const res = spawnSync(process.execPath, [oxlintBin, '--format', 'json', ...targets], {
    cwd,
    encoding: 'utf8',
    maxBuffer: 64 * 1024 * 1024,
    stdio: ['ignore', 'pipe', 'pipe']
  })

  if (res.error) {
    process.stderr.write(`oxlint-check: failed to run oxlint: ${res.error.message}\n`)
    return 1
  }

  let parsed
  try {
    parsed = JSON.parse(res.stdout)
  } catch {
    if (res.stdout) {
      process.stdout.write(res.stdout)
    }
    if (res.stderr) {
      process.stderr.write(res.stderr)
    }
    process.stderr.write(`oxlint-check: oxlint exited ${res.status ?? 1} without valid JSON output\n`)
    return res.status && res.status !== 0 ? res.status : 1
  }

  const diagnostics = Array.isArray(parsed?.diagnostics) ? parsed.diagnostics : []
  const scope = collectChangedScope({ cwd, base })
  const { errors, newWarnings, preExistingWarnings } = evaluateDiagnostics({
    diagnostics,
    cwd,
    scope
  })

  for (const diag of errors) {
    process.stderr.write(`${formatDiagnostic(diag, 'error')}\n`)
  }
  for (const diag of newWarnings) {
    process.stderr.write(`${formatDiagnostic(diag, 'warning (in diff)')}\n`)
  }

  const scopeNote = scope.available
    ? `${newWarnings.length} new warning(s) in diff (${scope.label}), ${preExistingWarnings} pre-existing outside diff`
    : `diff warning check skipped (${scope.label}), ${preExistingWarnings} warning(s)`
  process.stdout.write(`oxlint: ${errors.length} error(s), ${scopeNote}\n`)

  return errors.length > 0 || newWarnings.length > 0 ? 1 : 0
}

const isEntrypoint =
  process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)

if (isEntrypoint) {
  process.exitCode = runOxlintCheck(process.argv.slice(2))
}
