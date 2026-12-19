/**
 * Run with a Desktop workspace's installed esbuild.
 * node sidebar.mjs /path/to/base /path/to/candidate > results.json
 * Set DESKTOP_DEPS to the Desktop directory with dependencies if needed.
 */
import { createHash } from 'node:crypto'
import { createRequire } from 'node:module'
import { execFileSync } from 'node:child_process'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'

const here = fileURLToPath(import.meta.url)
const args = process.argv.slice(2)
const worker = args[0] === '--worker'
const roots = args.slice(worker ? 1 : 0).map(path => resolve(path))
const deps = process.env.DESKTOP_DEPS || resolve(roots.at(-1), 'apps/desktop')
const { buildSync, version } = createRequire(resolve(deps, 'package.json'))('esbuild')
const sha = data => createHash('sha256').update(data).digest('hex')
const median = a => a.toSorted((x, y) => x - y)[Math.floor(a.length / 2)]

function load(root) {
  const app = resolve(root, 'apps/desktop')
  const bundle = buildSync({
    stdin: {
      contents: `
      export {flattenSessionsWithBranches as flatten} from './src/lib/session-branch-tree'
      export {groupEntriesByRecency as group} from './src/lib/session-date-groups'
      export {makeSessionInfo as row} from './src/test/session-info'`,
      resolveDir: app,
      loader: 'ts'
    },
    target: 'es2023',
    format: 'cjs',
    platform: 'node',
    bundle: true,
    write: false,
    tsconfig: resolve(app, 'tsconfig.json')
  }).outputFiles[0].text
  const mod = { exports: {} }
  new Function('module', 'exports', bundle)(mod, mod.exports)
  return { ...mod.exports, bundle: sha(bundle) }
}

function trial(root) {
  const { flatten, group, row, bundle } = load(root)
  const now = new Date(2026, 11, 15, 13, 20).getTime()
  const cases = {}
  for (const [count, mode, batch] of [
    [50, 'mixed', 20],
    [500, 'mixed', 3],
    [5000, 'mixed', 1],
    [500, 'stale', 3],
    [500, 'burst', 3]
  ]) {
    const rows = Array.from({ length: count }, (_, i) => {
      const id = 's' + i
      const time = now / 1000 - i * (mode === 'burst' ? 60 : 4 * 3600) - ((i * 137) % 901)
      return row({
        id,
        title: 'Project ' + i,
        source: 'gui',
        message_count: (i % 16) + 1,
        last_active: time,
        started_at: time - 1000,
        profile: 'default',
        ...(i % 13 === 12 ? { parent_session_id: 's' + (i - 1), _branched_from: 's' + (i - 1) } : {}),
        ...(mode === 'stale' && i % 15 === 1
          ? { parent_session_id: 's' + (i - 1), _lineage_root_id: 's' + (i - 1) }
          : {})
      })
    })
    const entries = flatten(rows)
    const pipeline = () => group(flatten(rows), now)
    const phases = { flatten: () => flatten(rows), group: () => group(entries, now), pipeline }
    const result = { digest: sha(JSON.stringify(pipeline())), ms: {} }
    for (const [name, fn] of Object.entries(phases)) {
      const samples = []
      let n = 0
      for (let i = 0; i < 18; i++) {
        const before = performance.now()
        for (let j = 0; j < batch; j++) n += fn().length
        if (i >= 5) samples.push((performance.now() - before) / batch)
      }
      assert(n > 0)
      result.ms[name] = median(samples)
    }
    const Real = globalThis.Date
    let dates = 0
    globalThis.Date = class extends Real {
      constructor(...xs) {
        super(...xs)
        dates++
      }
    }
    try {
      group(entries, now, 1)
    } finally {
      globalThis.Date = Real
    }
    result.dates = dates
    cases[count + '-' + mode] = result
  }
  return { bundle, cases }
}

if (worker) {
  process.stdout.write(JSON.stringify(trial(roots[0])))
} else {
  const output = {
    node: process.version,
    icu: process.versions.icu,
    esbuild: version,
    scorer: sha(readFileSync(here)),
    roots,
    pairs: []
  }
  for (let i = 0; i < Number(process.env.PAIRS || 7); i++) {
    const values = {}
    for (const root of i % 2 ? roots.toReversed() : roots) {
      const text = execFileSync(process.execPath, [here, '--worker', root], {
        timeout: 60000,
        env: { ...process.env, TZ: 'America/Los_Angeles', LANG: 'en_US.UTF-8', DESKTOP_DEPS: deps },
        encoding: 'utf8'
      })
      values[root] = JSON.parse(text)
    }
    const ordered = roots.map(root => values[root])
    for (const key in ordered[0].cases) {
      assert(
        ordered.every(x => x.cases[key].digest === ordered[0].cases[key].digest),
        key
      )
    }
    output.pairs.push(ordered)
  }
  console.log(JSON.stringify(output, null, 2))
}
