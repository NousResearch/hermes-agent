// Compare two VITE_PERF_PROBE=1 builds. Use disposable Electron profiles only:
// the real Mark all as read action would modify a connected user's read state.
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { createRequire } from 'node:module'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const worker = fileURLToPath(new URL('./lib/unread-window.cjs', import.meta.url))
const electron = createRequire(import.meta.url)('electron')
const [before, after, count = '7'] = process.argv.slice(2)
const pairs = Number(count)
assert(
  before && after && Number.isInteger(pairs) && pairs > 0,
  'Provide two apps/desktop paths and an optional pair count'
)

function measure(root) {
  const temp = mkdtempSync(join(tmpdir(), 'desktop-unread-'))
  try {
    execFileSync(electron, [`--user-data-dir=${temp}`, '--lang=en-US', worker], {
      env: {
        ...Object.fromEntries(
          ['PATH', 'DISPLAY', 'WAYLAND_DISPLAY', 'XDG_RUNTIME_DIR', 'SystemRoot'].flatMap(key =>
            process.env[key] ? [[key, process.env[key]]] : []
          )
        ),
        HOME: temp,
        USERPROFILE: temp,
        HERMES_HOME: join(temp, 'profile'),
        HERMES_RUNTIME_DIR: join(temp, 'runtime'),
        LANG: 'en_US.UTF-8',
        UNREAD_FIXTURE: temp,
        UNREAD_DIST: resolve(root, 'dist')
      },
      timeout: 60000,
      stdio: 'pipe'
    })
    return JSON.parse(readFileSync(join(temp, 'results.json'), 'utf8'))
  } finally {
    rmSync(temp, { recursive: true, force: true })
  }
}

const results = []
for (let pair = 0; pair < pairs; pair++) {
  const arms = pair % 2 ? [after, before] : [before, after]
  const rows = arms.map(measure)
  if (pair % 2) rows.reverse()
  const outputs = run => run.samples.map(({ label, digest }) => [label, digest])
  assert.deepEqual(outputs(rows[0]), outputs(rows[1]))
  if (pair) assert.deepEqual(outputs(rows[0]), outputs(results[0][0]))
  results.push(rows)
  console.log(JSON.stringify({ pair, before: rows[0], after: rows[1] }))
}

function median(values) {
  const sorted = values.toSorted((a, b) => a - b)
  return (sorted[Math.floor((pairs - 1) / 2)] + sorted[Math.floor(pairs / 2)]) / 2
}

for (const [i, { label }] of results[0][0].samples.entries()) {
  for (const field of ['sync', 'frames']) {
    const times = results.map(pair => pair.map(run => run.samples[i][field]))
    const medians = [0, 1].map(arm => median(times.map(row => row[arm])).toFixed(2))
    console.error(label, field, medians.join(' → '), 'ms', times.filter(([a, b]) => b < a).length, '/', pairs, 'faster')
  }
}
