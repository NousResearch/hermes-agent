import { execFileSync, spawnSync } from 'node:child_process'
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

import { afterEach, describe, expect, test } from 'vitest'

import { findOxlintBin, mapHeadLineToBaseLine, parseDiff, parseDiffAddedLines } from '../scripts/ci/oxlint-check.mjs'

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')
const CHECK_SCRIPT = path.join(REPO_ROOT, 'scripts', 'ci', 'oxlint-check.mjs')
const OXLINT_BIN = findOxlintBin(REPO_ROOT)

// Each integration test spawns git + real Oxlint processes; vitest's 5 s default
// flakes when every workspace check runs concurrently on CI.
const SPAWN_TIMEOUT_MS = 60_000

const tempDirs = []

function makeTempDir(prefix) {
  const dir = mkdtempSync(path.join(os.tmpdir(), prefix))
  tempDirs.push(dir)
  return dir
}

function git(cwd, ...args) {
  return execFileSync('git', args, {
    cwd,
    encoding: 'utf8',
    env: {
      ...process.env,
      GIT_AUTHOR_NAME: 'Test',
      GIT_AUTHOR_EMAIL: 'test@example.com',
      GIT_COMMITTER_NAME: 'Test',
      GIT_COMMITTER_EMAIL: 'test@example.com'
    }
  })
}

afterEach(() => {
  while (tempDirs.length > 0) {
    rmSync(tempDirs.pop(), { recursive: true, force: true })
  }
})

describe('parseDiffAddedLines', () => {
  test('extracts inclusive line ranges and skips pure deletions and deleted files', () => {
    const diff = [
      'diff --git a/web/src/a.ts b/web/src/a.ts',
      '--- a/web/src/a.ts',
      '+++ b/web/src/a.ts',
      '@@ -1,0 +2 @@',
      '+const x = 1',
      '@@ -10,3 +11,0 @@',
      '-removed',
      '@@ -20,1 +25,4 @@',
      '+line25',
      'diff --git a/web/src/deleted.ts b/web/src/deleted.ts',
      '--- a/web/src/deleted.ts',
      '+++ /dev/null',
      '@@ -1,2 +0,0 @@',
      '-gone'
    ].join('\n')

    const parsed = parseDiffAddedLines(diff)
    expect(parsed.get('web/src/a.ts')).toEqual([
      [2, 2],
      [25, 28]
    ])
    expect(parsed.has('web/src/deleted.ts')).toBe(false)

    const full = parseDiff(diff)
    expect(full.touchedFiles.has('web/src/a.ts')).toBe(true)
    expect(full.deletedFiles.has('web/src/deleted.ts')).toBe(true)
    // Pure deletion hunk at @@ -10,3 +11,0 @@ shifts line 12 back to base line 14.
    const hunks = full.hunksByFile.get('web/src/a.ts')
    expect(mapHeadLineToBaseLine(1, hunks)).toBe(1)
    expect(mapHeadLineToBaseLine(2, hunks)).toBeNull()
    expect(mapHeadLineToBaseLine(11, hunks)).toBe(10)
    expect(mapHeadLineToBaseLine(12, hunks)).toBe(14)
  })
})

describe('oxlint-check.mjs diff-scoped warning ratchet', () => {
  function initFixtureRepo(initialSource) {
    const dir = makeTempDir('oxlint-check-')
    git(dir, 'init', '-q')
    writeFileSync(
      path.join(dir, '.oxlintrc.json'),
      JSON.stringify({
        categories: { correctness: 'off' },
        rules: {
          'no-debugger': 'error',
          'no-console': 'warn'
        }
      })
    )
    writeFileSync(path.join(dir, 'sample.js'), initialSource)
    git(dir, 'add', '.')
    git(dir, 'commit', '-q', '-m', 'base')
    return dir
  }

  function runCheck(cwd, ...extraArgs) {
    return spawnSync(process.execPath, [CHECK_SCRIPT, ...extraArgs, '.'], {
      cwd,
      encoding: 'utf8',
      env: { ...process.env, OXLINT_WARN_BASE: '' }
    })
  }

  test('passes when warnings exist only on untouched lines and fails when a warning is introduced in the diff', () => {
    const dir = initFixtureRepo('console.log("pre-existing")\nexport const a = 1\n')

    // Touch an unrelated line without adding a warning: must pass.
    writeFileSync(path.join(dir, 'sample.js'), 'console.log("pre-existing")\nexport const a = 2\n')
    const cleanRes = runCheck(dir)
    expect(cleanRes.status).toBe(0)
    expect(cleanRes.stdout).toContain('0 new warning(s) in diff')
    expect(cleanRes.stdout).toContain('1 pre-existing outside diff')

    // Introduce a warning on a changed line: must fail.
    writeFileSync(
      path.join(dir, 'sample.js'),
      'console.log("pre-existing")\nconsole.log("introduced")\nexport const a = 2\n'
    )
    const dirtyRes = runCheck(dir)
    expect(dirtyRes.status).toBe(1)
    expect(dirtyRes.stderr).toContain('warning (in diff)')
    expect(dirtyRes.stderr).toContain('sample.js:2:')

    // Commit the warning and run on a clean tree (HEAD^1..HEAD): must still fail.
    git(dir, 'add', 'sample.js')
    git(dir, 'commit', '-q', '-m', 'introduce warning')
    const committedRes = runCheck(dir)
    expect(committedRes.status).toBe(1)
    expect(committedRes.stderr).toContain('warning (in diff)')
  }, SPAWN_TIMEOUT_MS)

  test('fails on warnings in newly added untracked files and on errors anywhere in the workspace', () => {
    const dir = initFixtureRepo('export const a = 1\n')

    // Untracked file with a warning: must fail.
    writeFileSync(path.join(dir, 'added.js'), 'console.log("new file")\n')
    const untrackedRes = runCheck(dir)
    expect(untrackedRes.status).toBe(1)
    expect(untrackedRes.stderr).toContain('added.js:1:')
    rmSync(path.join(dir, 'added.js'))

    // Error on an untouched line (committed in base): must always fail.
    writeFileSync(path.join(dir, 'sample.js'), 'debugger\nexport const a = 1\n')
    git(dir, 'add', 'sample.js')
    git(dir, 'commit', '-q', '-m', 'add error')
    writeFileSync(path.join(dir, 'other.js'), 'export const b = 2\n')
    git(dir, 'add', 'other.js')
    git(dir, 'commit', '-q', '-m', 'unrelated change')

    const errRes = runCheck(dir)
    expect(errRes.status).toBe(1)
    expect(errRes.stderr).toContain('sample.js:1:')
    expect(errRes.stderr).toContain('error')
  }, SPAWN_TIMEOUT_MS)

  test('passes when every target is ignored by the workspace config but still fails on real errors', () => {
    const dir = initFixtureRepo('export const a = 1\n')
    writeFileSync(
      path.join(dir, '.oxlintrc.json'),
      JSON.stringify({
        categories: { correctness: 'off' },
        ignorePatterns: ['*.generated.js'],
        rules: { 'no-debugger': 'error' }
      })
    )
    writeFileSync(path.join(dir, 'contract.generated.js'), 'debugger\n')
    git(dir, 'add', '.')
    git(dir, 'commit', '-q', '-m', 'regenerate ignored contract')

    // Only an ignored file changed: oxlint lints zero files, which must not block the push.
    const ignoredRes = spawnSync(process.execPath, [CHECK_SCRIPT, 'contract.generated.js'], {
      cwd: dir,
      encoding: 'utf8',
      env: { ...process.env, OXLINT_WARN_BASE: '' }
    })
    expect(ignoredRes.status).toBe(0)
    expect(ignoredRes.stdout).toContain('oxlint: 0 error(s)')

    // A real error in a linted file alongside the ignored one still fails.
    writeFileSync(path.join(dir, 'sample.js'), 'debugger\nexport const a = 1\n')
    const errRes = spawnSync(process.execPath, [CHECK_SCRIPT, 'contract.generated.js', 'sample.js'], {
      cwd: dir,
      encoding: 'utf8',
      env: { ...process.env, OXLINT_WARN_BASE: '' }
    })
    expect(errRes.status).toBe(1)
    expect(errRes.stderr).toContain('sample.js:1:')
  }, SPAWN_TIMEOUT_MS)

  test('catches warnings introduced on an unchanged line by a deletion-only edit while keeping shifted pre-existing warnings non-blocking', () => {
    const dir = makeTempDir('oxlint-deletion-only-')
    git(dir, 'init', '-q')
    writeFileSync(
      path.join(dir, '.oxlintrc.json'),
      JSON.stringify({
        plugins: ['react'],
        categories: { correctness: 'off' },
        rules: {
          'no-console': 'warn',
          'react-hooks/exhaustive-deps': 'warn'
        }
      })
    )
    writeFileSync(
      path.join(dir, 'component.jsx'),
      [
        'import { useEffect } from "react"',
        'export function Demo({ value }) {',
        '  useEffect(() => {',
        '    value()',
        '  }, [',
        '    value',
        '  ])',
        '  console.log("pre-existing")',
        '  return null',
        '}'
      ].join('\n')
    )
    git(dir, 'add', '.')
    git(dir, 'commit', '-q', '-m', 'base')

    // Deletion-only edit: remove the sole entry from the multiline effect dep array.
    // The new exhaustive-deps warning lands on the unchanged opener line (`  }, [`),
    // while the pre-existing console.log warning shifts up by one line.
    writeFileSync(
      path.join(dir, 'component.jsx'),
      [
        'import { useEffect } from "react"',
        'export function Demo({ value }) {',
        '  useEffect(() => {',
        '    value()',
        '  }, [',
        '  ])',
        '  console.log("pre-existing")',
        '  return null',
        '}'
      ].join('\n')
    )

    const res = runCheck(dir)
    expect(res.status).toBe(1)
    expect(res.stdout).toContain('1 new warning(s) in diff')
    expect(res.stdout).toContain('1 pre-existing outside diff')
    expect(res.stderr).toContain('exhaustive-deps')

    // Restoring `value` and deleting only a harmless blank line keeps the shifted
    // pre-existing console.log warning non-blocking (0 new warnings).
    writeFileSync(
      path.join(dir, 'component.jsx'),
      [
        'import { useEffect } from "react"',
        'export function Demo({ value }) {',
        '  useEffect(() => {',
        '    value()',
        '  }, [',
        '    value',
        '  ])',
        '  console.log("pre-existing")',
        '  return null',
        '}'
      ].join('\n')
    )
    git(dir, 'add', 'component.jsx')
    git(dir, 'commit', '-q', '-m', 'restore dep', '--allow-empty')
    writeFileSync(
      path.join(dir, 'component.jsx'),
      [
        'import { useEffect } from "react"',
        'export function Demo({ value }) {',
        '  useEffect(() => { value() }, [value])',
        '  console.log("pre-existing")',
        '  return null',
        '}'
      ].join('\n')
    )
    const cleanRes = runCheck(dir)
    expect(cleanRes.status).toBe(0)
    expect(cleanRes.stdout).toContain('0 new warning(s) in diff')
    expect(cleanRes.stdout).toContain('1 pre-existing outside diff')
  }, SPAWN_TIMEOUT_MS)

  test('catches warnings across multi-commit pushes via explicit base SHA while retaining HEAD^1 for synthetic merge commits', () => {
    const dir = initFixtureRepo('export const a = 1\n')
    const beforeSha = git(dir, 'rev-parse', 'HEAD').trim()

    // Commit 1 introduces a warning; Commit 2 touches an unrelated file cleanly.
    writeFileSync(path.join(dir, 'first.js'), 'console.log("from commit 1")\n')
    git(dir, 'add', 'first.js')
    git(dir, 'commit', '-q', '-m', 'commit 1 with warning')

    writeFileSync(path.join(dir, 'second.js'), 'export const b = 2\n')
    git(dir, 'add', 'second.js')
    git(dir, 'commit', '-q', '-m', 'commit 2 clean')

    // With OXLINT_WARN_BASE set to the push event's `before` SHA, commit 1's warning is caught.
    const pushRes = spawnSync(process.execPath, [CHECK_SCRIPT, '.'], {
      cwd: dir,
      encoding: 'utf8',
      env: { ...process.env, OXLINT_WARN_BASE: beforeSha }
    })
    expect(pushRes.status).toBe(1)
    expect(pushRes.stderr).toContain('first.js:1:')

    // All-zero base SHA (initial branch push) falls back gracefully instead of failing git.
    const zeroBaseRes = spawnSync(process.execPath, [CHECK_SCRIPT, '.'], {
      cwd: dir,
      encoding: 'utf8',
      env: { ...process.env, OXLINT_WARN_BASE: '0000000000000000000000000000000000000000' }
    })
    expect(zeroBaseRes.status).toBe(0)

    // Synthetic PR merge commit: HEAD^1 is `beforeSha`, so default HEAD^1..HEAD catches commit 1 too.
    const branchHead = git(dir, 'rev-parse', 'HEAD').trim()
    git(dir, 'checkout', '-q', beforeSha)
    git(dir, 'merge', '--no-ff', '-q', '-m', 'synthetic PR merge', branchHead)
    const prMergeRes = runCheck(dir)
    expect(prMergeRes.status).toBe(1)
    expect(prMergeRes.stderr).toContain('first.js:1:')
  }, SPAWN_TIMEOUT_MS)

  test('keeps newly added lint config active when comparing base files so pre-existing warnings do not block unrelated edits', () => {
    const dir = makeTempDir('oxlint-added-config-')
    git(dir, 'init', '-q')
    writeFileSync(path.join(dir, 'sample.js'), 'console.log("pre-existing")\nexport const a = 1\n')
    git(dir, 'add', '.')
    git(dir, 'commit', '-q', '-m', 'base without lint config')

    // Head introduces the lint config and edits only an unrelated line in sample.js.
    writeFileSync(
      path.join(dir, '.oxlintrc.json'),
      JSON.stringify({
        categories: { correctness: 'off' },
        rules: { 'no-console': 'warn' }
      })
    )
    writeFileSync(path.join(dir, 'sample.js'), 'console.log("pre-existing")\nexport const a = 2\n')

    const res = runCheck(dir)
    expect(res.status).toBe(0)
    expect(res.stdout).toContain('0 new warning(s) in diff')
    expect(res.stdout).toContain('1 pre-existing outside diff')
  }, SPAWN_TIMEOUT_MS)

  test('lints renamed base files at their old path so moving into a stricter override or out of an ignored path fails', () => {
    const dir = makeTempDir('oxlint-rename-rules-')
    git(dir, 'init', '-q')
    writeFileSync(
      path.join(dir, '.oxlintrc.json'),
      JSON.stringify({
        categories: { correctness: 'off' },
        ignorePatterns: ['ignored/**'],
        rules: { 'no-console': 'warn' },
        overrides: [
          {
            files: ['**/*.test.js'],
            rules: { 'no-restricted-globals': ['warn', 'document'] }
          }
        ]
      })
    )
    mkdirSync(path.join(dir, 'ignored'), { recursive: true })
    mkdirSync(path.join(dir, 'src'), { recursive: true })
    writeFileSync(path.join(dir, 'src', 'plain.js'), 'export const read = () => document.title\n')
    writeFileSync(path.join(dir, 'ignored', 'legacy.js'), 'console.log("was ignored")\nexport const v = 1\n')
    git(dir, 'add', '.')
    git(dir, 'commit', '-q', '-m', 'base')

    // Rename into a warn-level override glob: old path had no warning, new path does -> must fail.
    git(dir, 'mv', 'src/plain.js', 'src/plain.test.js')
    const intoOverride = runCheck(dir)
    expect(intoOverride.status).toBe(1)
    expect(intoOverride.stderr).toContain('src/plain.test.js:1:')
    git(dir, 'mv', 'src/plain.test.js', 'src/plain.js')

    // Rename out of an ignored directory: old path was ignored (0 base warnings), new path warns -> must fail.
    git(dir, 'mv', 'ignored/legacy.js', 'src/legacy.js')
    const outOfIgnored = runCheck(dir)
    expect(outOfIgnored.status).toBe(1)
    expect(outOfIgnored.stderr).toContain('src/legacy.js:1:')
  }, SPAWN_TIMEOUT_MS)
})

describe('web React Hooks error rules', () => {
  test('blocks react-hooks/immutability and react-hooks/set-state-in-render as errors', () => {
    const dir = makeTempDir('web-react-hooks-')
    const webConfig = path.join(REPO_ROOT, 'web', 'oxlint.config.ts')
    writeFileSync(
      path.join(dir, 'tsconfig.json'),
      JSON.stringify({
        compilerOptions: {
          target: 'ES2022',
          module: 'ESNext',
          jsx: 'react-jsx',
          strict: true,
          noEmit: true,
          skipLibCheck: true
        },
        include: ['probe.tsx']
      })
    )
    writeFileSync(
      path.join(dir, 'probe.tsx'),
      [
        'declare function useState<T>(init: T): [T, (next: T) => void]',
        'export function Probe({ items }: { items: { value: number } }) {',
        '  const [count, setCount] = useState(0)',
        '  items.value = 1',
        '  setCount(count + 1)',
        '  return <div>{count}</div>',
        '}'
      ].join('\n')
    )
    const res = spawnSync(
      process.execPath,
      [OXLINT_BIN, '--config', webConfig, '--format', 'json', 'probe.tsx'],
      { cwd: dir, encoding: 'utf8' }
    )
    const parsed = JSON.parse(res.stdout)
    const errorCodes = parsed.diagnostics
      .filter(d => d.severity === 'error')
      .map(d => d.code)
    expect(errorCodes).toContain('react(immutability)')
    expect(errorCodes).toContain('react(set-state-in-render)')
  }, SPAWN_TIMEOUT_MS)
})

describe('apps/desktop custom Oxlint plugin rules', () => {
  test('fires all three hermes-desktop custom rules on invalid fixtures', () => {
    const dir = makeTempDir('desktop-rules-')
    const pluginPath = path.join(
      REPO_ROOT,
      'apps',
      'desktop',
      'oxlint-plugins',
      'desktop-rules.mjs'
    )
    writeFileSync(
      path.join(dir, 'oxlint.config.json'),
      JSON.stringify({
        categories: { correctness: 'off' },
        jsPlugins: [pluginPath],
        rules: {
          'hermes-desktop/no-portal-arbitrary': 'error',
          'hermes-desktop/no-atom-mirrored-ref': 'error',
          'hermes-desktop/no-inline-render': 'error'
        }
      })
    )
    writeFileSync(
      path.join(dir, 'bad.tsx'),
      [
        "import { useStore } from '@nanostores/react'",
        "import { useEffect, useRef } from 'react'",
        'declare const $x: unknown',
        'declare const widget: { render: () => unknown }',
        'export function Bad() {',
        '  const val = useStore($x)',
        '  const ref = useRef(val)',
        '  useEffect(() => {',
        '    ref.current = val',
        '  }, [val])',
        '  return <div className="text-[13px]">{widget.render()}</div>',
        '}'
      ].join('\n')
    )
    const res = spawnSync(
      process.execPath,
      [OXLINT_BIN, '--config', 'oxlint.config.json', '--format', 'json', 'bad.tsx'],
      { cwd: dir, encoding: 'utf8' }
    )
    const parsed = JSON.parse(res.stdout)
    const errorCodes = parsed.diagnostics
      .filter(d => d.severity === 'error')
      .map(d => d.code)
    expect(errorCodes).toContain('hermes-desktop(no-portal-arbitrary)')
    expect(errorCodes).toContain('hermes-desktop(no-atom-mirrored-ref)')
    expect(errorCodes).toContain('hermes-desktop(no-inline-render)')
  }, SPAWN_TIMEOUT_MS)
})
