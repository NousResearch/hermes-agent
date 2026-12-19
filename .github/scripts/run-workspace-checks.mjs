// Run every workspace check at the same time and report all failures.
//
// The unit of work is a CHECK, and not a workspace. A package that declares
// `check:*` sub-scripts gives one unit for each sub-script. A package with a
// plain `check` gives that. This is the same selection rule the old CI matrix
// used, so the set of commands is unchanged. Only the schedule is different.
//
// This is not `pnpm -r run check`, because that command stops
// at the first workspace that fails. This runs every unit and fails at the
// end with the full list.
//
// The output of each unit goes to a buffer and prints on completion inside a
// group that collapses. Children that write to one stdout together interleave
// their lines, and a failure is then hard to read.
//
// This also runs on a laptop: `node .github/scripts/run-workspace-checks.mjs`.
// `--concurrency N` sets the limit. `--list` prints the units and exits.
// `--shard i/n` (or `--shard=i/n`) runs the i-th of n disjoint parts (see
// UNIT_COSTS); together the n parts run every unit exactly once. Any other
// argument is an error: an option this script ignored would run every unit in
// every shard and still report green.

import { execFileSync, spawn } from 'node:child_process'
import { readFileSync } from 'node:fs'
import { availableParallelism } from 'node:os'
import { join, relative } from 'node:path'
import { parseArgs } from 'node:util'

const IS_CI = Boolean(process.env.GITHUB_ACTIONS)
const PNPM = 'pnpm'

// What `--shard` balances: each unit's wall seconds on the 16-vCPU CI runner
// (median of five main runs). The runner is CPU-bound for the whole step, so one
// job could not go faster than its biggest unit: a `split` unit is a vitest run
// that takes `--shard=i/n` and runs a slice of its files in every shard. Every
// other unit runs whole in the least-loaded shard, largest first. A unit missing
// here costs DEFAULT_COST, so a new package or `check:*` script still runs in
// exactly one shard; add its cost once CI has timed it.
const UNIT_COSTS = {
  'apps/desktop :: check:test:ui': { seconds: 240, split: true },
  'apps/desktop :: check:lint': { seconds: 165 },
  'tests-js :: check': { seconds: 95 },
  'web :: check': { seconds: 48 },
  'ui-tui :: check': { seconds: 45 },
  'apps/desktop :: check:test:desktop:all': { seconds: 42 },
  'apps/desktop :: check:test:desktop:platforms': { seconds: 41 },
  'apps/shared :: check': { seconds: 21 },
  'apps/desktop :: check:test:ui-node': { seconds: 15 },
  'ui-tui/packages/hermes-ink :: check': { seconds: 13 },
  'apps/bootstrap-installer :: check': { seconds: 6 },
}
const DEFAULT_COST = { seconds: 30 }

/** @param {{pkg: string, script: string}} unit */
const labelOf = (unit) => `${unit.pkg} :: ${unit.script}`

/** @param {string[]} argv */
function parseOptions(argv) {
  try {
    return parseArgs({
      args: argv,
      options: { concurrency: { type: 'string' }, list: { type: 'boolean' }, shard: { type: 'string' } },
    }).values
  } catch (err) {
    console.error(`::error::${err.message}`)
    process.exit(2)
  }
}

/** @param {string | undefined} value */
function parseConcurrency(value) {
  if (value === undefined) return undefined
  if (!/^[1-9]\d*$/.test(value)) {
    console.error(`::error::--concurrency takes a positive integer, got ${JSON.stringify(value)}`)
    process.exit(2)
  }
  return Number(value)
}

/** @param {string} spec `i/n`, 1-based */
function parseShard(spec) {
  const match = /^(\d+)\/(\d+)$/.exec(spec ?? '')
  const [index, total] = match ? [Number(match[1]), Number(match[2])] : [0, 0]
  if (!(total >= 1 && index >= 1 && index <= total)) {
    console.error(`::error::--shard takes i/n with 1 <= i <= n, got ${JSON.stringify(spec)}`)
    process.exit(2)
  }
  return { index, total }
}

/**
 * The units of shard `index` of `total`, each with the extra args its script gets.
 * @param {{pkg: string, script: string}[]} units
 * @returns {{pkg: string, script: string, args: string[]}[]}
 */
function shardUnits(units, { index, total }) {
  const costed = units.map((unit) => ({ unit, ...(UNIT_COSTS[labelOf(unit)] ?? DEFAULT_COST) }))
  const load = Array.from({ length: total }, () => 0)
  /** @type {{pkg: string, script: string, args: string[]}[][]} */
  const shards = load.map(() => [])
  for (const { unit, seconds } of costed.filter((c) => c.split)) {
    for (let i = 0; i < total; i++) {
      shards[i].push({ ...unit, args: [`--shard=${i + 1}/${total}`] })
      load[i] += seconds / total
    }
  }
  const whole = costed.filter((c) => !c.split)
  whole.sort((a, b) => b.seconds - a.seconds || labelOf(a.unit).localeCompare(labelOf(b.unit)))
  for (const { unit, seconds } of whole) {
    const i = load.indexOf(Math.min(...load))
    shards[i].push({ ...unit, args: [] })
    load[i] += seconds
  }
  return shards[index - 1]
}

/** @returns {{pkg: string, script: string}[]} */
function discoverUnits() {
  const raw = execFileSync(PNPM, ['ls', '--recursive', '--depth', '-1', '--json'], {
    encoding: 'utf-8',
    shell: process.platform === 'win32',
  })
  /** @type {{path: string}[]} */
  const projects = JSON.parse(raw)
  const root = process.cwd()

  /** @type {{pkg: string, script: string}[]} */
  const units = []
  for (const project of projects) {
    const location = relative(root, project.path).split('\\').join('/')
    // The root's `check` runs every workspace's check: it is not a unit.
    if (!location) continue
    const pkg = { location, ...JSON.parse(readFileSync(join(project.path, 'package.json'), 'utf-8')) }
    const scripts = pkg.scripts || {}
    const subs = Object.keys(scripts).filter((s) => /^check:.+$/.test(s))
    if (subs.length > 0) {
      for (const script of subs) units.push({ pkg: pkg.location, script })
    } else if (scripts.check) {
      units.push({ pkg: pkg.location, script: 'check' })
    }
  }
  return units
}

/** @param {{pkg: string, script: string, args: string[]}} unit */
function runUnit(unit) {
  return new Promise((resolve) => {
    const started = Date.now()
    const args = ['--dir', unit.pkg, 'run', unit.script, ...unit.args]
    if (IS_CI && process.env.RUNNER_TEMP && labelOf(unit) === 'apps/desktop :: check:test:ui') {
      args.push('--reporter=default', '--reporter=json', '--outputFile=' + join(process.env.RUNNER_TEMP, 'desktop-ui.json'))
    }
    const child = spawn(PNPM, args, {
      // Buffer, and do not inherit. Children that share one stdout
      // interleave their lines, and a failure is then hard to read.
      stdio: ['ignore', 'pipe', 'pipe'],
      shell: process.platform === 'win32',
    })
    /** @type {Buffer[]} */
    const chunks = []
    child.stdout.on('data', (c) => chunks.push(c))
    child.stderr.on('data', (c) => chunks.push(c))
    child.on('error', (err) => {
      chunks.push(Buffer.from(`failed to spawn: ${err.message}\n`))
      resolve({ unit, code: 1, output: Buffer.concat(chunks).toString('utf-8'), ms: Date.now() - started })
    })
    child.on('close', (code) => {
      resolve({
        unit,
        code: code ?? 1,
        output: Buffer.concat(chunks).toString('utf-8'),
        ms: Date.now() - started,
      })
    })
  })
}

/** @param {{pkg: string, script: string, args: string[]}} unit */
const describe = (unit) => [labelOf(unit), ...unit.args].join(' ')

async function main() {
  const options = parseOptions(process.argv.slice(2))
  const shard = options.shard === undefined ? undefined : parseShard(options.shard)
  const requested = parseConcurrency(options.concurrency)
  const discovered = discoverUnits()

  if (discovered.length === 0) {
    console.error(
      '::error::No workspace package declares a check script — refusing to report green having run nothing.',
    )
    process.exit(1)
  }

  const units = shard ? shardUnits(discovered, shard) : discovered.map((unit) => ({ ...unit, args: [] }))
  if (units.length === 0) {
    console.error(`::error::Shard ${options.shard} has no checks — refusing to report green having run nothing.`)
    process.exit(1)
  }

  if (options.list) {
    for (const u of units) console.log(describe(u))
    return
  }

  const concurrency = requested ?? Math.min(units.length, availableParallelism())

  console.log(`running ${units.length} checks, up to ${concurrency} at a time:`)
  for (const u of units) console.log(`  ${describe(u)}`)
  console.log('')

  const queue = [...units]
  /** @type {{unit: {pkg: string, script: string, args: string[]}, code: number, output: string, ms: number}[]} */
  const results = []

  async function worker() {
    for (;;) {
      const unit = queue.shift()
      if (!unit) return
      const res = await runUnit(unit)
      results.push(res)
      const label = describe(res.unit)
      const secs = (res.ms / 1000).toFixed(1)
      const status = res.code === 0 ? 'PASS' : 'FAIL'
      if (IS_CI) console.log(`::group::${status} ${label} (${secs}s)`)
      else console.log(`----- ${status} ${label} (${secs}s) -----`)
      process.stdout.write(res.output.endsWith('\n') ? res.output : res.output + '\n')
      if (IS_CI) console.log('::endgroup::')
    }
  }

  await Promise.all(Array.from({ length: Math.min(concurrency, units.length) }, worker))

  const failed = results.filter((r) => r.code !== 0)
  console.log('\n=== summary ===')
  for (const r of [...results].sort((a, b) => b.ms - a.ms)) {
    console.log(
      `  ${r.code === 0 ? 'pass' : 'FAIL'}  ${(r.ms / 1000).toFixed(1).padStart(6)}s  ${describe(r.unit)}`,
    )
  }

  if (failed.length > 0) {
    for (const r of failed) console.error(`::error::${describe(r.unit)} failed`)
    console.error(`::error::${failed.length} of ${results.length} checks failed`)
    // Not process.exit(): it drops what stdout still buffers, which is the failing check's output.
    process.exitCode = 1
    return
  }
  console.log(`\nall ${results.length} checks passed`)
}

await main()
