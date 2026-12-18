import { spawnSync } from 'node:child_process'
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { afterAll, expect, test } from 'vitest'

const repo = resolve(dirname(fileURLToPath(import.meta.url)), '..')
const script = join(repo, '.github/scripts/run-workspace-checks.mjs')
const scratch = mkdtempSync(join(tmpdir(), 'workspace checks-'))
afterAll(() => rmSync(scratch, { recursive: true, force: true }))

// Each call spawns node and `pnpm ls`: seconds, not milliseconds, on a runner busy with every other check.
// The kill timeout stays under the tests' 60 s: a sync spawn blocks the worker, so vitest's own timeout cannot fire.
function checks(cwd, ...args) {
  const env = Object.fromEntries(Object.entries(process.env).filter(([name]) => name !== 'GITHUB_ACTIONS'))
  return spawnSync(process.execPath, [script, ...args], { cwd, encoding: 'utf8', env, timeout: 50_000 })
}

function listed(cwd, ...args) {
  const run = checks(cwd, '--list', ...args)
  expect(run.status, run.stderr).toBe(0)
  return run.stdout.trim().split('\n')
}

// A workspace whose desktop UI unit prints the args it got, next to units the cost table does not know.
function workspace(name, scripts) {
  const root = join(scratch, name)
  const write = (path, data) => {
    mkdirSync(dirname(join(root, path)), { recursive: true })
    writeFileSync(join(root, path), typeof data === 'string' ? data : JSON.stringify(data))
  }
  write('pnpm-workspace.yaml', 'packages:\n  - apps/*\n  - extra/*\n')
  write('package.json', { name: 'root', private: true })
  write('print-args.mjs', "console.log(`ui args: ${process.argv.slice(2).join(' ')}`)\n")
  write('apps/desktop/package.json', { name: 'desktop', scripts: { 'check:test:ui': 'node ../../print-args.mjs' } })
  for (const [pkg, check] of Object.entries(scripts)) write(`extra/${pkg}/package.json`, { name: pkg, scripts: { check } })
  return root
}

test.each([1, 2, 3])('the %i shards of the real workspace run every check, the desktop UI suite split across all', (total) => {
  const all = listed(repo)
  expect(all).toContain('apps/desktop :: check:test:ui')
  const shards = Array.from({ length: total }, (_, i) => listed(repo, '--shard', `${i + 1}/${total}`))
  for (const [i, shard] of shards.entries()) expect(shard).toContain(`apps/desktop :: check:test:ui --shard=${i + 1}/${total}`)
  const whole = shards.flat().filter(unit => !unit.includes(' --shard='))
  expect(whole.toSorted()).toEqual(all.filter(unit => unit !== 'apps/desktop :: check:test:ui').toSorted())
}, 60_000)

test('a split unit gets its shard, and a failing unit fails its shard after the rest ran', () => {
  const root = workspace('split', { fails: 'node -e "process.exit(3)"', passes: 'node -e 0', also: 'node -e 0' })
  const runs = [1, 2].map(i => checks(root, '--shard', `${i}/2`))
  for (const [i, run] of runs.entries()) expect(run.stdout).toContain(`ui args: --shard=${i + 1}/2`)
  const failing = runs.find(run => run.stdout.includes('FAIL extra/fails :: check'))
  expect(failing.status).toBe(1)
  expect(failing.stderr).toContain('extra/fails :: check failed')
  expect(runs.filter(run => run !== failing).map(run => run.status)).toEqual([0])
  const ran = runs.flatMap(run => run.stdout.match(/^ {2}(?:pass|FAIL) .*$/gm))
  expect(ran.map(line => line.replace(/^.*s {2}/, '')).toSorted()).toEqual([
    'apps/desktop :: check:test:ui --shard=1/2', 'apps/desktop :: check:test:ui --shard=2/2',
    'extra/also :: check', 'extra/fails :: check', 'extra/passes :: check',
  ])
}, 60_000)

test('CI requests JSON only from the desktop UI check and keeps its shard and console reporter', () => {
  const root = workspace('ui-report', { other: 'node ../../print-args.mjs' })
  const run = spawnSync(process.execPath, [script, '--shard=1/1'], {
    cwd: root, encoding: 'utf8', timeout: 50_000,
    env: { ...process.env, GITHUB_ACTIONS: 'true', RUNNER_TEMP: scratch },
  })
  expect(run.status, run.stderr).toBe(0)
  expect(run.stdout).toContain(
    `ui args: --shard=1/1 --reporter=default --reporter=json --outputFile=${join(scratch, 'desktop-ui.json')}`,
  )
  expect(run.stdout.match(/^ui args: .*--reporter=json/gm)).toHaveLength(1)
}, 60_000)

test('a shard with no check to run fails instead of reporting green', () => {
  // Units without a measured cost are placed largest-first: two shards, one unit -> one empty shard.
  const root = join(scratch, 'single')
  mkdirSync(join(root, 'only'), { recursive: true })
  writeFileSync(join(root, 'pnpm-workspace.yaml'), 'packages:\n  - only\n')
  writeFileSync(join(root, 'package.json'), JSON.stringify({ name: 'root', private: true }))
  writeFileSync(join(root, 'only/package.json'), JSON.stringify({ name: 'only', scripts: { check: 'node -e 0' } }))
  const shards = [1, 2].map(i => checks(root, '--shard', `${i}/2`))
  expect(shards.map(run => run.status).toSorted()).toEqual([0, 1])
  expect(shards.find(run => run.status === 1).stderr).toContain('has no checks')
}, 60_000)

test('--shard=i/n selects the same shard as --shard i/n', () => {
  const root = workspace('equals', { passes: 'node -e 0', also: 'node -e 0' })
  const all = listed(root)
  for (const i of [1, 2]) {
    const shard = listed(root, `--shard=${i}/2`)
    expect(shard).toEqual(listed(root, '--shard', `${i}/2`))
    expect(shard).toContain(`apps/desktop :: check:test:ui --shard=${i}/2`)
    expect(shard.length).toBeLessThan(all.length)
  }
}, 60_000)

test.each([
  ['--shard', '0/2'], ['--shard', '3/2'], ['--shard', '2'], ['--shard'], ['--shard=3/2'], ['--shard', '1/2x'],
  ['--shards', '1/2'], ['1/2'], ['--concurrency', 'all'], ['--concurrency', '0'],
].map(args => ({ args })))('$args is refused before anything runs', ({ args }) => {
  const run = checks(workspace('refused', { passes: 'node -e 0' }), ...args)
  expect(run.status, run.stderr).toBe(2)
  expect(run.stderr).toContain('::error::')
  expect(run.stdout).not.toContain('running')
}, 60_000)
