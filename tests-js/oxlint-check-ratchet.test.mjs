// Warning-ratchet contracts for scripts/ci/oxlint-check.mjs, run against a stub
// Oxlint so each case controls exactly where a diagnostic lands and runs without
// the real Oxlint binary.
import { execFileSync, spawnSync } from 'node:child_process'
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

import { afterEach, describe, expect, test } from 'vitest'

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')
const CHECK_SCRIPT = path.join(REPO_ROOT, 'scripts', 'ci', 'oxlint-check.mjs')

// Each check spawns several git and node processes; the default 5 s flakes on a
// loaded CI runner where every workspace check runs at once.
const SPAWN_TIMEOUT_MS = 60_000

// Emits Oxlint-shaped JSON: a no-console warning per `console.` line and an
// unused-import warning on the import line of a name used nowhere else.
const STUB_OXLINT = `
const fs = require('node:fs')
const path = require('node:path')
const args = process.argv.slice(2)
const targets = []
for (let i = 0; i < args.length; i += 1) {
  if (args[i] === '--format' || args[i] === '-c' || args[i] === '--config') { i += 1; continue }
  targets.push(args[i])
}
const files = []
const walk = p => {
  const st = fs.statSync(p)
  if (st.isDirectory()) {
    for (const e of fs.readdirSync(p)) if (e !== 'node_modules' && !e.startsWith('.')) walk(path.join(p, e))
  } else if (p.endsWith('.js')) files.push(p)
}
for (const t of targets) if (fs.existsSync(t)) walk(t)
const diagnostics = []
const diag = (filename, line, code, message) =>
  diagnostics.push({ severity: 'warning', code, message, filename, labels: [{ span: { line, column: 1 } }] })
for (const file of files) {
  const src = fs.readFileSync(file, 'utf8')
  const lines = src.split('\\n')
  lines.forEach((text, i) => {
    if (text.includes('console.')) diag(file, i + 1, 'stub(no-console)', 'Unexpected console statement.')
    const m = /^import \\{ (\\w+) \\}/.exec(text)
    if (m && src.split(m[1]).length - 1 === 1) diag(file, i + 1, 'stub(no-unused-vars)', "'" + m[1] + "' is defined but never used.")
  })
}
process.stdout.write(JSON.stringify({ diagnostics }))
`

const tempDirs = []

afterEach(() => {
  while (tempDirs.length > 0) {
    rmSync(tempDirs.pop(), { recursive: true, force: true })
  }
})

const GIT_ENV = {
  GIT_AUTHOR_NAME: 'Test',
  GIT_AUTHOR_EMAIL: 'test@example.com',
  GIT_COMMITTER_NAME: 'Test',
  GIT_COMMITTER_EMAIL: 'test@example.com'
}

function git(cwd, ...args) {
  return execFileSync('git', args, { cwd, encoding: 'utf8', env: { ...process.env, ...GIT_ENV } }).trim()
}

function fixtureRepo(files) {
  const root = mkdtempSync(path.join(os.tmpdir(), 'oxlint-ratchet-'))
  tempDirs.push(root)
  const stubDir = path.join(root, 'node_modules', 'oxlint', 'bin')
  mkdirSync(stubDir, { recursive: true })
  writeFileSync(path.join(stubDir, 'oxlint'), STUB_OXLINT)
  const repo = path.join(root, 'repo')
  mkdirSync(repo)
  git(repo, 'init', '-q')
  commitFiles(repo, files, 'base')
  return repo
}

function commitFiles(repo, files, message) {
  for (const [name, text] of Object.entries(files)) {
    mkdirSync(path.dirname(path.join(repo, name)), { recursive: true })
    writeFileSync(path.join(repo, name), text)
  }
  git(repo, 'add', '.')
  git(repo, 'commit', '-q', '-m', message)
  return git(repo, 'rev-parse', 'HEAD')
}

function runCheck(cwd, { base = '', targets = ['.'] } = {}) {
  return spawnSync(process.execPath, [CHECK_SCRIPT, ...targets], {
    cwd,
    encoding: 'utf8',
    env: { ...process.env, OXLINT_WARN_BASE: base }
  })
}

describe('base/head warning comparison', () => {
  test('a deletion-only edit that leaves an unchanged line warning fails', () => {
    const repo = fixtureRepo({
      'sample.js': "import { helper } from './util.js'\nexport const a = 1\nhelper()\n",
      'util.js': 'export const helper = () => 1\n'
    })
    writeFileSync(path.join(repo, 'sample.js'), "import { helper } from './util.js'\nexport const a = 1\n")

    const dirty = runCheck(repo)
    expect(dirty.stderr).toContain('sample.js:1:')
    expect(dirty.stdout).toContain('1 new warning(s)')
    expect(dirty.status).toBe(1)

    git(repo, 'commit', '-q', '-am', 'drop the only use')
    const committed = runCheck(repo)
    expect(committed.stderr).toContain("'helper' is defined but never used.")
    expect(committed.status).toBe(1)
  }, SPAWN_TIMEOUT_MS)

  test('ignores a pre-existing warning that only moved and counts a repeated one', () => {
    const repo = fixtureRepo({ 'sample.js': 'console.log("x")\nexport const a = 1\n' })

    writeFileSync(path.join(repo, 'sample.js'), 'export const b = 0\n\nconsole.log("x")\nexport const a = 1\n')
    const moved = runCheck(repo)
    expect(moved.stdout).toContain('0 new warning(s)')
    expect(moved.stdout).toContain('1 pre-existing')
    expect(moved.status).toBe(0)

    writeFileSync(path.join(repo, 'sample.js'), 'console.log("x")\nconsole.log("x")\nexport const a = 1\n')
    const repeated = runCheck(repo)
    expect(repeated.stdout).toContain('1 new warning(s)')
    expect(repeated.status).toBe(1)
  }, SPAWN_TIMEOUT_MS)

  test('a subdirectory workspace maps a shifted pre-existing warning back to its base line', () => {
    const repo = fixtureRepo({ 'README': 'x\n', 'ws/src/a.js': 'console.log("x")\nexport const a = 1\n' })
    writeFileSync(path.join(repo, 'ws/src/a.js'), 'export const z = 0\nconsole.log("x")\nexport const a = 1\n')

    const res = runCheck(path.join(repo, 'ws'), { targets: ['src/'] })
    expect(res.stdout).toContain('0 new warning(s)')
    expect(res.stdout).toContain('1 pre-existing')
    expect(res.status).toBe(0)
  }, SPAWN_TIMEOUT_MS)
})

describe('push comparison base', () => {
  test('compares against the pre-push commit, not only the last pushed commit', () => {
    const repo = fixtureRepo({ 'sample.js': 'export const a = 1\n' })
    const before = git(repo, 'rev-parse', 'HEAD')
    commitFiles(repo, { 'sample.js': 'console.log("first")\nexport const a = 1\n' }, 'warn')
    commitFiles(repo, { 'other.js': 'export const b = 2\n' }, 'unrelated')

    expect(runCheck(repo).status).toBe(0)
    const res = runCheck(repo, { base: before })
    expect(res.stderr).toContain('sample.js:1:')
    expect(res.status).toBe(1)
  }, SPAWN_TIMEOUT_MS)

  test('a force push whose before is not an ancestor flags only the added warning', () => {
    const repo = fixtureRepo({ 'sample.js': 'console.log("x")\nexport const a = 1\n' })
    const root = git(repo, 'rev-parse', 'HEAD')
    const before = commitFiles(repo, { 'other.js': 'export const b = 2\n' }, 'old tip')
    git(repo, 'reset', '-q', '--hard', root)
    commitFiles(repo, { 'sample.js': 'console.log("x")\nconsole.log("y")\nexport const a = 1\n' }, 'new tip')

    const res = runCheck(repo, { base: before })
    expect(res.stdout).toContain('1 new warning(s)')
    expect(res.stdout).toContain('1 pre-existing')
    expect(res.status).toBe(1)
  }, SPAWN_TIMEOUT_MS)

  test('a shallow clone compares against a before commit fetched at depth 1', () => {
    const repo = fixtureRepo({ 'sample.js': 'export const a = 1\n' })
    const before = git(repo, 'rev-parse', 'HEAD')
    commitFiles(repo, { 'sample.js': 'console.log("first")\nexport const a = 1\n' }, 'warn')
    commitFiles(repo, { 'x.js': 'export const x = 1\n' }, 'c2')
    commitFiles(repo, { 'other.js': 'export const b = 2\n' }, 'unrelated')
    const clone = path.join(path.dirname(repo), 'clone')
    git(path.dirname(repo), 'clone', '-q', '--depth=2', `file://${repo}`, clone)
    git(clone, 'fetch', '-q', '--no-tags', '--depth=1', 'origin', before)

    const res = runCheck(clone, { base: before })
    expect(res.stderr).toContain('sample.js:1:')
    expect(res.status).toBe(1)
  }, SPAWN_TIMEOUT_MS)
})

describe('renames and paths with spaces', () => {
  test('pure git mv and rename+edit preserve pre-existing warnings while catching new ones', () => {
    const repo = fixtureRepo({
      'old.js': 'console.log("pre-existing")\nexport const a = 1\nexport const b = 2\nexport const c = 3\n'
    })

    // Staged pure rename (no content change): pre-existing warning must stay non-blocking.
    git(repo, 'mv', 'old.js', 'renamed.js')
    const stagedRename = runCheck(repo)
    expect(stagedRename.status).toBe(0)
    expect(stagedRename.stdout).toContain('0 new warning(s)')
    expect(stagedRename.stdout).toContain('1 pre-existing')

    // Committed pure rename (HEAD^1..HEAD): must also pass.
    git(repo, 'commit', '-q', '-m', 'pure rename')
    const committedRename = runCheck(repo)
    expect(committedRename.status).toBe(0)
    expect(committedRename.stdout).toContain('0 new warning(s)')
    expect(committedRename.stdout).toContain('1 pre-existing')

    // Rename + unrelated edit that shifts the pre-existing warning: must pass.
    git(repo, 'mv', 'renamed.js', 'moved.js')
    writeFileSync(
      path.join(repo, 'moved.js'),
      'export const header = 0\nconsole.log("pre-existing")\nexport const a = 1\nexport const b = 2\nexport const c = 3\n'
    )
    const renameAndShift = runCheck(repo)
    expect(renameAndShift.status).toBe(0)
    expect(renameAndShift.stdout).toContain('0 new warning(s)')
    expect(renameAndShift.stdout).toContain('1 pre-existing')

    // Rename + introducing a new warning: must fail with 1 new and 1 pre-existing.
    writeFileSync(
      path.join(repo, 'moved.js'),
      'export const header = 0\nconsole.log("pre-existing")\nconsole.log("added")\nexport const a = 1\nexport const b = 2\nexport const c = 3\n'
    )
    const renameAndAdd = runCheck(repo)
    expect(renameAndAdd.status).toBe(1)
    expect(renameAndAdd.stdout).toContain('1 new warning(s)')
    expect(renameAndAdd.stdout).toContain('1 pre-existing')
  }, SPAWN_TIMEOUT_MS)

  test('diff headers for paths containing spaces match new warnings and keep pre-existing ones', () => {
    const repo = fixtureRepo({
      'has space.js': 'console.log("pre-existing")\nexport const a = 1\n'
    })

    // Unrelated edit on a file whose name contains a space: pre-existing warning stays non-blocking.
    writeFileSync(path.join(repo, 'has space.js'), 'console.log("pre-existing")\nexport const a = 2\n')
    const clean = runCheck(repo)
    expect(clean.status).toBe(0)
    expect(clean.stdout).toContain('0 new warning(s)')
    expect(clean.stdout).toContain('1 pre-existing')

    // New warning on a file whose name contains a space: must fail (trailing TAB stripped).
    writeFileSync(
      path.join(repo, 'has space.js'),
      'console.log("pre-existing")\nconsole.log("new")\nexport const a = 2\n'
    )
    const dirty = runCheck(repo)
    expect(dirty.status).toBe(1)
    expect(dirty.stderr).toContain('has space.js:2:')
    expect(dirty.stdout).toContain('1 new warning(s)')
  }, SPAWN_TIMEOUT_MS)
})
