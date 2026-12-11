import assert from 'node:assert/strict'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { test } from 'vitest'

import { createReactCompilerPool, withCompilerCache } from './compiler-cache.mjs'

function setup() {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'compiler-cache-'))
  const lock = path.join(root, 'pnpm-lock.yaml')
  fs.writeFileSync(lock, "lockfileVersion: '9.0'")
  const calls = []
  const plugin = () => ({
    transform: {
      handler: async (code, id) => {
        calls.push(id)
        return { code: `compiled(${code})`, map: { version: 3, sources: [id], sourcesContent: [code], mappings: 'AAAA' } }
      }
    }
  })
  const cached = (options = {}) =>
    withCompilerCache(plugin(), {
      command: 'build',
      cacheRoot: path.join(root, 'cache'),
      base: root,
      toolchain: [lock],
      env: { NODE_ENV: 'production' },
      ...options
    })
  const entries = () =>
    fs.readdirSync(path.join(root, 'cache'), { recursive: true }).filter(name => String(name).endsWith('.json'))
  return { root, lock, calls, cached, entries, cleanup: () => fs.rmSync(root, { recursive: true, force: true }) }
}

test('a warm build serves the stored output, identical to a fresh compile, without recompiling', async () => {
  const t = setup()
  try {
    const id = path.join(t.root, 'src/App.tsx')
    const cold = await t.cached().transform.handler('<App/>', id)
    const warm = await t.cached().transform.handler('<App/>', id)
    assert.deepEqual(warm, cold)
    assert.deepEqual(warm.map.sourcesContent, ['<App/>']) // rebuilt from the key's own text
    assert.equal(t.calls.length, 1)
    await t.cached().transform.handler('<App changed/>', id)
    assert.equal(t.calls.length, 2) // new module text is a new key
  } finally { t.cleanup() }
})

test('a toolchain or NODE_ENV change starts a new generation; a corrupt entry is a miss', async () => {
  const t = setup()
  try {
    const id = path.join(t.root, 'src/App.tsx')
    await t.cached().transform.handler('<App/>', id)
    await t.cached({ env: { NODE_ENV: 'development' } }).transform.handler('<App/>', id)
    assert.equal(t.calls.length, 2)
    fs.writeFileSync(t.lock, "lockfileVersion: '6.0'")
    await t.cached().transform.handler('<App/>', id)
    assert.equal(t.calls.length, 3)
    for (const name of t.entries()) fs.writeFileSync(path.join(t.root, 'cache', String(name)), '{torn')
    const result = await t.cached().transform.handler('<App/>', id)
    assert.equal(result.code, 'compiled(<App/>)')
    assert.equal(t.calls.length, 4)
  } finally { t.cleanup() }
})

test('closing a build keeps only the entries and generation it used; watch builds and dev servers never prune or cache', async () => {
  const t = setup()
  try {
    const a = path.join(t.root, 'src/A.tsx')
    const b = path.join(t.root, 'src/B.tsx')
    const first = t.cached()
    await first.transform.handler('<A/>', a)
    await first.transform.handler('<B/>', b)
    await t.cached({ env: { NODE_ENV: 'development' } }).transform.handler('<A/>', a) // a stale generation
    assert.equal(fs.readdirSync(path.join(t.root, 'cache')).length, 2)

    const watch = t.cached()
    await watch.transform.handler('<A/>', a)
    await watch.closeBundle.call({ meta: { watchMode: true } })
    assert.equal(t.entries().length, 3) // a partial watch graph prunes nothing

    const failed = t.cached()
    await failed.transform.handler('<A/>', a)
    await failed.buildEnd.call({ meta: {} }, new Error('compile failed'))
    await failed.closeBundle.call({ meta: {} })
    assert.equal(t.entries().length, 3) // a failed build prunes nothing

    const second = t.cached()
    await second.transform.handler('<A/>', a)
    await second.closeBundle.call({ meta: {} })
    assert.equal(fs.readdirSync(path.join(t.root, 'cache')).length, 1)
    assert.equal(t.entries().length, 1) // B (unused this build) and the dev generation are gone

    const plain = { transform: { handler: async () => ({ code: 'x' }) } }
    assert.equal(withCompilerCache(plain, { command: 'serve', cacheRoot: path.join(t.root, 'never'), base: t.root, toolchain: [t.lock] }), plain)
    assert.equal(plain.closeBundle, undefined)
    assert.equal(fs.existsSync(path.join(t.root, 'never')), false)
  } finally { t.cleanup() }
})

test('withCompilerCache delegates misses to a custom compile hook and disposes once on buildEnd/closeBundle', async () => {
  const t = setup()
  try {
    const compiled = []
    let disposed = 0
    const plugin = t.cached({
      compile: async (code, id) => {
        compiled.push(id)
        return { code: `pool(${code})`, map: null }
      },
      dispose: async () => { disposed += 1 },
    })
    const id = path.join(t.root, 'src/Pool.tsx')
    const first = await plugin.transform.handler('<Pool/>', id)
    const second = await plugin.transform.handler('<Pool/>', id)
    assert.deepEqual(first, { code: 'pool(<Pool/>)', map: null })
    assert.deepEqual(second, first)
    assert.equal(compiled.length, 1)
    assert.equal(t.calls.length, 0)
    await plugin.buildEnd.call({ meta: { watchMode: true } })
    await plugin.closeBundle.call({ meta: { watchMode: true } })
    assert.equal(disposed, 0)
    await plugin.buildEnd.call({ meta: {} })
    await plugin.closeBundle.call({ meta: {} })
    assert.equal(disposed, 1)
    // map: null entries are stored as raw .js files (no JSON overhead) and pruned like .json entries
    const jsEntries = fs.readdirSync(path.join(t.root, 'cache'), { recursive: true }).filter(name => String(name).endsWith('.js'))
    assert.equal(jsEntries.length, 1)
    const empty = t.cached({ compile: async () => ({ code: 'unused', map: null }) })
    await empty.closeBundle.call({ meta: {} })
    assert.equal(fs.readdirSync(path.join(t.root, 'cache'), { recursive: true }).filter(name => String(name).endsWith('.js')).length, 0)
  } finally { t.cleanup() }
})

const desktopDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')
const poolCwd = fs.existsSync(path.join(desktopDir, 'node_modules/@babel/core/package.json'))
  ? desktopDir
  : path.resolve(desktopDir, '../../.build/webapp-workspace/apps/desktop')
const hasBabelDeps = fs.existsSync(path.join(poolCwd, 'node_modules/@babel/core/package.json'))

test.skipIf(!hasBabelDeps)('createReactCompilerPool compiles TSX in worker threads and surfaces syntax errors cleanly', async () => {
  const pool = createReactCompilerPool({ cwd: poolCwd, sourceMap: false, maxWorkers: 2 })
  try {
    const [a, b] = await Promise.all([
      pool.compile('export function Greeting({ name }: { name: string }) { return <div>{name}</div> }', path.join(poolCwd, 'src/Greeting.tsx')),
      pool.compile('export const double = (n: number) => n * 2', path.join(poolCwd, 'src/math.ts')),
    ])
    assert.match(a.code, /react\/compiler-runtime/)
    assert.equal(a.map, null)
    assert.match(b.code, /double/)
    await assert.rejects(
      () => pool.compile('export function Broken( { return <div/> }', path.join(poolCwd, 'src/Broken.tsx')),
      /\[BabelError\]/,
    )
  } finally {
    await pool.dispose()
  }
})
