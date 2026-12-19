// Separate processes keep one revision's JIT history out of the other.
// See README.md for the fixture and the distinction from renderer startup.
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { fileURLToPath, pathToFileURL } from 'node:url'

const here = import.meta.url
const wing = new URL('../../src/lib/wing-breeze/', here)
const [baseline, rgba, count = '7'] = process.argv.slice(2)

function measure(createWingBreeze, image, preset, w, dpr) {
  const width = Math.round(w * dpr)
  const height = Math.round(((w * 9) / 16) * dpr)
  const options = {
    ...preset,
    width,
    height,
    background: null,
    ink: '#8585ff',
    wing: { ...preset.wing, dotSize: Math.max(1, Math.round(dpr)), widthPct: 42, offsetXPct: 3, offsetYPct: 4 }
  }
  const hash = createHash('sha256')
  const start = performance.now()
  const engine = createWingBreeze(image, options)
  const init = performance.now() - start
  const samples = []
  // First frame, 30 moving frames, then 30 samples with increasing dissolve.
  for (let i = 0; i <= 60; i++) {
    const time = i / 60
    const begin = performance.now()
    if (i > 30) {
      const k = (i - 30) / 30
      engine.update({ dissolve: { strengthPct: 37 + 63 * k * k * (3 - 2 * k) } })
    }
    const frame = engine.render(time)
    samples.push(performance.now() - begin)
    hash.update(frame)
  }
  const mean = values => values.reduce((a, b) => a + b, 0) / values.length
  const warm = []
  for (let i = 0; i < 7; i++) {
    const t = performance.now()
    const check = createWingBreeze(image, options)
    warm.push(performance.now() - t)
    assert.equal(check.info().dots, engine.info().dots)
  }
  return {
    w,
    dpr,
    init,
    first: samples[0],
    moving: mean(samples.slice(1, 31)),
    exit: mean(samples.slice(31)),
    warm: warm.sort((a, b) => a - b)[3],
    samples,
    digest: hash.digest('hex')
  }
}

function run(engine) {
  const output = execFileSync(process.execPath, [fileURLToPath(here), engine, rgba, '--worker'], { encoding: 'utf8' })
  return JSON.parse(output)
}

if (count === '--worker') {
  const { createWingBreeze } = await import(pathToFileURL(baseline))
  const preset = JSON.parse(readFileSync(new URL('downstroke-bursts.json', wing), 'utf8'))
  const image = { data: new Uint8ClampedArray(readFileSync(rgba)), width: 1440, height: 779 }
  assert.equal(image.data.length, image.width * image.height * 4)
  const sizes = [
    [640, 2],
    [640, 1],
    [342, 2],
    [503, 1.25]
  ]
  console.log(JSON.stringify(sizes.map(([w, dpr]) => measure(createWingBreeze, image, preset, w, dpr))))
} else {
  const pairs = Number(count)
  assert(
    baseline && rgba && Number.isSafeInteger(pairs) && pairs > 0,
    'usage: node scripts/perf/wing-bench.mjs <baseline.ts> <wing.rgba> [pairs]'
  )
  const candidate = fileURLToPath(new URL('engine.ts', wing))
  for (let i = 0; i < pairs; i++) {
    const pair = i % 2 ? { head: run(candidate), base: run(baseline) } : { base: run(baseline), head: run(candidate) }
    assert.deepEqual(
      pair.base.map(r => r.digest),
      pair.head.map(r => r.digest),
      'Rendered wing pixels changed'
    )
    console.log(JSON.stringify({ i, ...pair }))
  }
}
