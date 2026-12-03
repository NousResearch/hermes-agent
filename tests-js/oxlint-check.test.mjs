import { execFileSync, spawnSync } from 'node:child_process'
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

import { afterEach, describe, expect, test } from 'vitest'

import { findOxlintBin, parseDiffAddedLines } from '../scripts/ci/oxlint-check.mjs'

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')
const CHECK_SCRIPT = path.join(REPO_ROOT, 'scripts', 'ci', 'oxlint-check.mjs')
const OXLINT_BIN = findOxlintBin(REPO_ROOT)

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
  })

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
  })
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
  })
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
  })
})
