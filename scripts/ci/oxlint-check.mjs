#!/usr/bin/env node
/**
 * Workspace Oxlint runner with full-tree error enforcement and diff-scoped
 * warning ratcheting.
 *
 * - Any error anywhere in the workspace fails immediately (exit 1).
 * - Warnings introduced by the current diff fail (exit 1) — both warnings on
 *   added/modified lines (or new/untracked files) and warnings that appear on
 *   unchanged lines of a modified file (for example after a deletion-only edit
 *   removes an effect dependency or disable comment), detected by comparing
 *   base vs head diagnostics.
 * - Pre-existing warnings on untouched lines are summarized without failing.
 *
 * Known limits:
 * - The base comparison overlay reuses the checkout's current `node_modules` and
 *   workspace package types rather than reinstalling base dependencies.
 * - Warnings that a change induces in untouched files are outside the diff
 *   ratchet scope and remain summarized as pre-existing.
 *
 * Usage:
 *   node scripts/ci/oxlint-check.mjs [--base <git-ref>] <targets...>
 */

import { execFileSync, spawnSync } from 'node:child_process'
import {
  copyFileSync,
  existsSync,
  lstatSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  realpathSync,
  rmSync,
  symlinkSync,
  writeFileSync
} from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const REPO_FALLBACK = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..')
const ZERO_SHA_RE = /^0+$/

function toPosix(filePath) {
  return filePath.split(path.sep).join('/')
}

function normalizeBaseRef(base) {
  if (!base || typeof base !== 'string') {
    return null
  }
  const trimmed = base.trim()
  if (!trimmed || ZERO_SHA_RE.test(trimmed)) {
    return null
  }
  return trimmed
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
 * Parse unified diff (`git diff -U0 -M`) into per-file hunks, inclusive
 * added/modified line ranges, added files, deleted files, renames
 * (`newPath -> oldPath`), and all touched (non-deleted) files — including pure
 * renames and files with deletion-only hunks.
 */
export function parseDiff(diffText) {
  const rangesByFile = new Map()
  const hunksByFile = new Map()
  const renamedFromByFile = new Map()
  const touchedFiles = new Set()
  const addedFiles = new Set()
  const deletedFiles = new Set()
  let oldPath = null
  let currentFile = null
  let renameFrom = null

  const ensureFile = file => {
    touchedFiles.add(file)
    if (!rangesByFile.has(file)) {
      rangesByFile.set(file, [])
    }
    if (!hunksByFile.has(file)) {
      hunksByFile.set(file, [])
    }
  }

  for (const rawLine of diffText.split('\n')) {
    const line = rawLine.replace(/\r$/, '')
    if (line.startsWith('diff --git ')) {
      oldPath = null
      currentFile = null
      renameFrom = null
      continue
    }
    if (line.startsWith('rename from ')) {
      renameFrom = line.slice('rename from '.length)
      continue
    }
    if (line.startsWith('rename to ')) {
      const target = line.slice('rename to '.length)
      currentFile = target
      ensureFile(target)
      if (renameFrom !== null) {
        renamedFromByFile.set(target, renameFrom)
        deletedFiles.add(renameFrom)
        oldPath = renameFrom
      }
      continue
    }
    if (line.startsWith('--- a/')) {
      // Git appends a trailing TAB on diff header paths containing spaces.
      oldPath = line.slice(6).replace(/\t$/, '')
      continue
    }
    if (line.startsWith('--- /dev/null')) {
      oldPath = null
      continue
    }
    if (line.startsWith('+++ b/')) {
      currentFile = line.slice(6).replace(/\t$/, '')
      ensureFile(currentFile)
      if (oldPath === null && !renamedFromByFile.has(currentFile)) {
        addedFiles.add(currentFile)
      }
      continue
    }
    if (line.startsWith('+++ /dev/null')) {
      if (oldPath) {
        deletedFiles.add(oldPath)
      }
      currentFile = null
      continue
    }
    if (!currentFile || !line.startsWith('@@ ')) {
      continue
    }
    const match = /^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@/.exec(line)
    if (!match) {
      continue
    }
    const oldStart = Number(match[1])
    const oldCount = match[2] === undefined ? 1 : Number(match[2])
    const newStart = Number(match[3])
    const newCount = match[4] === undefined ? 1 : Number(match[4])
    hunksByFile.get(currentFile).push({ oldStart, oldCount, newStart, newCount })
    if (newCount > 0) {
      rangesByFile.get(currentFile).push([newStart, newStart + newCount - 1])
    }
  }

  return { addedFiles, deletedFiles, hunksByFile, rangesByFile, renamedFromByFile, touchedFiles }
}

/**
 * Parse unified diff (`git diff -U0 -M`) into inclusive 1-indexed
 * added/modified line ranges per repo-relative POSIX path.
 */
export function parseDiffAddedLines(diffText) {
  return parseDiff(diffText).rangesByFile
}

/**
 * Map a 1-indexed line in the head version of a modified file back to its
 * corresponding 1-indexed line in the base version, or `null` if the line lies
 * inside an added/modified hunk.
 */
export function mapHeadLineToBaseLine(headLine, hunks) {
  if (typeof headLine !== 'number' || !Array.isArray(hunks)) {
    return null
  }
  let delta = 0
  for (const hunk of hunks) {
    if (hunk.newCount > 0) {
      const hunkEnd = hunk.newStart + hunk.newCount - 1
      if (headLine >= hunk.newStart && headLine <= hunkEnd) {
        return null
      }
      if (hunkEnd < headLine) {
        delta += hunk.newCount - hunk.oldCount
      }
    } else if (hunk.newStart < headLine) {
      // Pure deletion hunk `@@ -oldStart,oldCount +newStart,0 @@`:
      // old lines were removed immediately after `newStart` (0 if top-of-file).
      delta -= hunk.oldCount
    }
  }
  return headLine - delta
}

function runGit(repoRoot, args, { encoding = 'utf8' } = {}) {
  return execFileSync('git', ['-c', 'core.quotepath=false', ...args], {
    cwd: repoRoot,
    encoding,
    maxBuffer: 64 * 1024 * 1024,
    stdio: ['ignore', 'pipe', 'pipe']
  })
}

function tryGit(repoRoot, args, { encoding = 'utf8' } = {}) {
  const res = spawnSync('git', ['-c', 'core.quotepath=false', ...args], {
    cwd: repoRoot,
    encoding,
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
  const normalizedBase = normalizeBaseRef(base)
  const realCwd = realpathSync(cwd)
  const topOut = tryGit(realCwd, ['rev-parse', '--show-toplevel'])
  if (!topOut) {
    return {
      addedFiles: new Set(),
      available: false,
      baseRef: null,
      deletedFiles: new Set(),
      hunksByFile: new Map(),
      label: 'not a git repository',
      rangesByFile: new Map(),
      renamedFromByFile: new Map(),
      repoRoot: realCwd,
      touchedFiles: new Set(),
      untrackedFiles: new Set(),
      workspaceRel: '.'
    }
  }
  const repoRoot = realpathSync(topOut.trim())
  const workspaceRel = toPosix(path.relative(repoRoot, realCwd)) || '.'

  if (normalizedBase) {
    const diffText = runGit(repoRoot, ['diff', '-U0', '-M', normalizedBase, '--', workspaceRel])
    const parsed = parseDiff(diffText)
    return {
      ...parsed,
      available: true,
      baseRef: normalizedBase,
      label: normalizedBase,
      repoRoot,
      untrackedFiles: listUntrackedFiles(repoRoot, workspaceRel),
      workspaceRel
    }
  }

  const status = tryGit(repoRoot, ['status', '--porcelain=v1', '--', workspaceRel]) ?? ''
  if (status.trim().length > 0) {
    const hasHead = tryGit(repoRoot, ['rev-parse', '--verify', '--quiet', 'HEAD']) !== null
    const diffText = hasHead
      ? runGit(repoRoot, ['diff', '-U0', '-M', 'HEAD', '--', workspaceRel])
      : ''
    const parsed = parseDiff(diffText)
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
      ...parsed,
      available: true,
      baseRef: hasHead ? 'HEAD' : null,
      label: hasHead ? 'working-tree vs HEAD' : 'unborn branch',
      repoRoot,
      untrackedFiles,
      workspaceRel
    }
  }

  const hasParent = tryGit(repoRoot, ['rev-parse', '--verify', '--quiet', 'HEAD^1']) !== null
  if (!hasParent) {
    return {
      addedFiles: new Set(),
      available: false,
      baseRef: null,
      deletedFiles: new Set(),
      hunksByFile: new Map(),
      label: 'no HEAD^1 parent commit',
      rangesByFile: new Map(),
      renamedFromByFile: new Map(),
      repoRoot,
      touchedFiles: new Set(),
      untrackedFiles: new Set(),
      workspaceRel
    }
  }

  const diffText = runGit(repoRoot, ['diff', '-U0', '-M', 'HEAD^1', 'HEAD', '--', workspaceRel])
  const parsed = parseDiff(diffText)
  return {
    ...parsed,
    available: true,
    baseRef: 'HEAD^1',
    label: 'HEAD^1..HEAD',
    repoRoot,
    untrackedFiles: new Set(),
    workspaceRel
  }
}

function diagnosticLocation(diag) {
  const span = diag.labels?.[0]?.span
  return {
    line: typeof span?.line === 'number' ? span.line : null,
    column: typeof span?.column === 'number' ? span.column : null
  }
}

function warningSignature(repoRel, line, diag) {
  return `${repoRel}\0${line ?? ''}\0${diag.code ?? ''}\0${diag.message ?? ''}`
}

const VALUE_FLAGS = new Set(['-c', '--config', '--ignore-path', '--tsconfig'])

function extractFlagArgs(targets) {
  const flags = []
  for (let i = 0; i < targets.length; i += 1) {
    const arg = targets[i]
    if (arg === '--') {
      break
    }
    if (VALUE_FLAGS.has(arg)) {
      flags.push(arg)
      if (i + 1 < targets.length) {
        flags.push(targets[i + 1])
        i += 1
      }
    } else if (arg.startsWith('-')) {
      flags.push(arg)
    }
  }
  return flags
}

function linkOrCopy(src, dest, isDir) {
  if (isDir) {
    symlinkSync(src, dest, process.platform === 'win32' ? 'junction' : 'dir')
    return
  }
  try {
    symlinkSync(src, dest, 'file')
  } catch {
    copyFileSync(src, dest)
  }
}

function shouldCopyConfigFile(name) {
  return (
    name === 'tsconfig.json' ||
    /^tsconfig\..+\.json$/.test(name) ||
    /^\.?oxlintrc(\..+)?$/.test(name) ||
    /^oxlint\.config\..+$/.test(name)
  )
}

function isLintConfigPath(repoRel) {
  const base = path.posix.basename(repoRel)
  return (
    /^\.?oxlintrc(\..+)?$/.test(base) ||
    /^oxlint\.config\..+$/.test(base) ||
    /(^|\/)oxlint-plugins\//.test(repoRel)
  )
}

/**
 * Materialize a lightweight symlink-overlay view of `baseRef` in a temp dir
 * (writing only modified/deleted source files from git and omitting
 * added/untracked source files while keeping the current Oxlint config and
 * plugins so base and head are evaluated under the same rule set), then run
 * Oxlint on `candidateFiles` to obtain base warning counts.
 */
function collectBaseWarningCounts({ oxlintBin, scope, candidateFiles, targets }) {
  if (!scope.baseRef || candidateFiles.length === 0) {
    return null
  }

  const tmpRoot = mkdtempSync(path.join(os.tmpdir(), 'oxlint-base-'))
  try {
    const baseFiles = new Set()
    const omitFiles = new Set(
      [...scope.addedFiles, ...scope.untrackedFiles].filter(file => !isLintConfigPath(file))
    )
    for (const file of scope.touchedFiles) {
      const oldRel = scope.renamedFromByFile?.get(file)
      if (oldRel) {
        if (!isLintConfigPath(oldRel)) {
          baseFiles.add(oldRel)
        }
        if (!isLintConfigPath(file)) {
          omitFiles.add(file)
        }
      } else if (!scope.addedFiles.has(file) && !isLintConfigPath(file)) {
        baseFiles.add(file)
      }
    }
    for (const file of scope.deletedFiles) {
      if (!isLintConfigPath(file)) {
        baseFiles.add(file)
      }
    }
    // If a file is both renamed-to and existed in base (e.g. a swap a <-> b), keep its base content.
    for (const file of baseFiles) {
      omitFiles.delete(file)
    }

    const expandDirs = new Set([''])
    const addAncestors = rel => {
      if (!rel || rel === '.') {
        return
      }
      let dir = path.posix.dirname(rel)
      while (dir && dir !== '.') {
        expandDirs.add(dir)
        dir = path.posix.dirname(dir)
      }
    }

    for (const rel of baseFiles) {
      addAncestors(rel)
    }
    for (const rel of omitFiles) {
      addAncestors(rel)
    }
    if (scope.workspaceRel !== '.') {
      expandDirs.add(scope.workspaceRel)
      addAncestors(scope.workspaceRel)
    }

    const sortedDirs = [...expandDirs].sort((a, b) => a.length - b.length)
    for (const relDir of sortedDirs) {
      const targetDir = relDir ? path.join(tmpRoot, ...relDir.split('/')) : tmpRoot
      mkdirSync(targetDir, { recursive: true })
      const sourceDir = relDir ? path.join(scope.repoRoot, ...relDir.split('/')) : scope.repoRoot
      if (!existsSync(sourceDir)) {
        continue
      }
      for (const entry of readdirSync(sourceDir)) {
        if (entry === '.git') {
          continue
        }
        const entryRel = relDir ? `${relDir}/${entry}` : entry
        if (expandDirs.has(entryRel) || baseFiles.has(entryRel) || omitFiles.has(entryRel)) {
          continue
        }
        const srcPath = path.join(sourceDir, entry)
        const destPath = path.join(targetDir, entry)
        const stat = lstatSync(srcPath)
        const isDir = stat.isDirectory()
        if (!isDir && relDir === (scope.workspaceRel === '.' ? '' : scope.workspaceRel) && shouldCopyConfigFile(entry)) {
          copyFileSync(srcPath, destPath)
        } else {
          linkOrCopy(srcPath, destPath, isDir)
        }
      }
    }

    for (const rel of baseFiles) {
      const content = tryGit(scope.repoRoot, ['show', `${scope.baseRef}:${rel}`], { encoding: null })
      if (content === null) {
        continue
      }
      const destPath = path.join(tmpRoot, ...rel.split('/'))
      mkdirSync(path.dirname(destPath), { recursive: true })
      writeFileSync(destPath, content)
    }

    const baseCwd =
      scope.workspaceRel === '.' ? tmpRoot : path.join(tmpRoot, ...scope.workspaceRel.split('/'))
    const workspacePrefix = scope.workspaceRel === '.' ? '' : `${scope.workspaceRel}/`
    const headRelByBaseRel = new Map()
    const fileArgs = []
    for (const headRel of candidateFiles) {
      const baseRel = scope.renamedFromByFile?.get(headRel) ?? headRel
      headRelByBaseRel.set(baseRel, headRel)
      if (!existsSync(path.join(tmpRoot, ...baseRel.split('/')))) {
        continue
      }
      const arg =
        workspacePrefix && baseRel.startsWith(workspacePrefix)
          ? baseRel.slice(workspacePrefix.length)
          : scope.workspaceRel === '.'
            ? baseRel
            : path.posix.relative(scope.workspaceRel, baseRel)
      fileArgs.push(arg)
    }
    if (fileArgs.length === 0) {
      return new Map()
    }
    const flagArgs = extractFlagArgs(targets)

    const res = spawnSync(process.execPath, [oxlintBin, '--format', 'json', '--no-error-on-unmatched-pattern', ...flagArgs, ...fileArgs], {
      cwd: baseCwd,
      encoding: 'utf8',
      maxBuffer: 64 * 1024 * 1024,
      stdio: ['ignore', 'pipe', 'pipe']
    })

    if (res.error) {
      return null
    }
    let parsed
    try {
      parsed = JSON.parse(res.stdout)
    } catch {
      return null
    }

    const counts = new Map()
    const baseDiagnostics = Array.isArray(parsed?.diagnostics) ? parsed.diagnostics : []
    const realBaseCwd = realpathSync(baseCwd)
    const realTmpRoot = realpathSync(tmpRoot)
    for (const diag of baseDiagnostics) {
      if (diag.severity !== 'warning') {
        continue
      }
      const resolvedFile = path.resolve(realBaseCwd, diag.filename)
      const baseRepoRel = toPosix(path.relative(realTmpRoot, resolvedFile))
      const repoRel = headRelByBaseRel.get(baseRepoRel) ?? baseRepoRel
      const { line } = diagnosticLocation(diag)
      const key = warningSignature(repoRel, line, diag)
      counts.set(key, (counts.get(key) ?? 0) + 1)
    }
    return counts
  } finally {
    rmSync(tmpRoot, { recursive: true, force: true })
  }
}

/**
 * Partition Oxlint JSON diagnostics into workspace-wide errors, diff-scoped
 * new warnings, and pre-existing warnings outside the diff.
 */
export function evaluateDiagnostics({ diagnostics, cwd, scope, resolveBaseWarningCounts = null }) {
  const realCwd = realpathSync(cwd)
  const errors = []
  const newWarnings = []
  const unchangedInTouched = []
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
    if (scope.untrackedFiles.has(repoRel) || scope.addedFiles?.has(repoRel)) {
      newWarnings.push(diag)
      continue
    }
    const touched = scope.touchedFiles ? scope.touchedFiles.has(repoRel) : scope.rangesByFile.has(repoRel)
    if (!touched) {
      preExistingWarnings += 1
      continue
    }
    const ranges = scope.rangesByFile.get(repoRel) ?? []
    const { line } = diagnosticLocation(diag)
    const inDiff = line === null || ranges.some(([start, end]) => line >= start && line <= end)
    if (inDiff) {
      newWarnings.push(diag)
    } else {
      unchangedInTouched.push({ diag, line, repoRel })
    }
  }

  if (unchangedInTouched.length > 0) {
    const candidateFiles = [...new Set(unchangedInTouched.map(item => item.repoRel))]
    const baseCounts = resolveBaseWarningCounts ? resolveBaseWarningCounts(candidateFiles) : null

    for (const { diag, line, repoRel } of unchangedInTouched) {
      if (!baseCounts) {
        // When base diagnostics are unavailable, keep pre-existing unchanged-line
        // warnings non-blocking only if there is no baseRef to compare against.
        if (scope.baseRef) {
          newWarnings.push(diag)
        } else {
          preExistingWarnings += 1
        }
        continue
      }
      const hunks = scope.hunksByFile?.get(repoRel) ?? []
      const baseLine = mapHeadLineToBaseLine(line, hunks)
      const key = warningSignature(repoRel, baseLine, diag)
      const remaining = baseCounts.get(key) ?? 0
      if (remaining > 0) {
        baseCounts.set(key, remaining - 1)
        preExistingWarnings += 1
      } else {
        newWarnings.push(diag)
      }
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
  let base = normalizeBaseRef(process.env.OXLINT_WARN_BASE)
  const targets = []
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i]
    if (arg === '--base') {
      base = normalizeBaseRef(argv[i + 1])
      i += 1
    } else if (arg.startsWith('--base=')) {
      base = normalizeBaseRef(arg.slice('--base='.length))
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
  // Targets that the workspace config ignores (e.g. generated files) lint zero files; treat that
  // as clean instead of oxlint's non-JSON "No files found to lint" exit 1.
  const res = spawnSync(process.execPath, [oxlintBin, '--format', 'json', '--no-error-on-unmatched-pattern', ...targets], {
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
    scope,
    resolveBaseWarningCounts: candidateFiles =>
      collectBaseWarningCounts({ oxlintBin, scope, candidateFiles, targets })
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
