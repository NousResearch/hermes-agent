import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { afterEach, expect, test } from 'vitest'

import {
  COMPILER_CACHE_ROOT_PLUGIN,
  computeWorkerCount,
  createReactCompilerPool,
  resolveToolchainPackages,
  withReactCompilerCache,
} from '../scripts/build/react-compiler-cache.mjs'

const repo = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')
const desktopDir = path.join(repo, 'apps/desktop')
const webDir = path.join(repo, 'web')
const hasDesktopBabel = fs.existsSync(path.join(desktopDir, 'node_modules/@babel/core/package.json'))
const hasWebBabel = fs.existsSync(path.join(webDir, 'node_modules/@babel/core/package.json'))

const temporary = []
afterEach(() => {
  for (const dir of temporary.splice(0)) fs.rmSync(dir, { recursive: true, force: true })
})

function setupCacheFixture() {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'react-compiler-cache-'))
  temporary.push(root)
  const appDir = path.join(root, 'web')
  fs.mkdirSync(path.join(appDir, 'node_modules/@babel/core'), { recursive: true })
  fs.mkdirSync(path.join(appDir, 'node_modules/babel-plugin-react-compiler/node_modules/@babel/types'), { recursive: true })
  fs.writeFileSync(path.join(appDir, 'package.json'), '{"name":"web","type":"module"}')
  fs.writeFileSync(
    path.join(appDir, 'node_modules/@babel/core/package.json'),
    '{"name":"@babel/core","version":"8.0.7","main":"index.js"}',
  )
  fs.writeFileSync(path.join(appDir, 'node_modules/@babel/core/index.js'), 'module.exports = {}')
  fs.writeFileSync(
    path.join(appDir, 'node_modules/babel-plugin-react-compiler/package.json'),
    '{"name":"babel-plugin-react-compiler","version":"1.0.0","main":"index.js","dependencies":{"@babel/types":"^7.26.0"}}',
  )
  fs.writeFileSync(path.join(appDir, 'node_modules/babel-plugin-react-compiler/index.js'), 'module.exports = {}')
  fs.writeFileSync(
    path.join(appDir, 'node_modules/babel-plugin-react-compiler/node_modules/@babel/types/package.json'),
    '{"name":"@babel/types","version":"7.29.8","main":"index.js"}',
  )
  fs.writeFileSync(path.join(appDir, 'node_modules/babel-plugin-react-compiler/node_modules/@babel/types/index.js'), 'module.exports = {}')
  const viteConfig = path.join(appDir, 'vite.config.ts')
  fs.writeFileSync(viteConfig, '// config v1')

  const calls = []
  const makePlugin = () => ({
    transform: {
      handler: async (code, id) => {
        calls.push(id)
        return {
          code: `compiled(${code})`,
          map: { version: 3, sources: [id], sourcesContent: [code], mappings: 'AAAA' },
        }
      },
    },
  })

  const cacheRoot = path.join(root, '.cache/hermes-react-compiler')
  const wrap = ({
    command = 'build',
    sourcemap = false,
    env = { NODE_ENV: 'production' },
    plugins = [],
    ...rest
  } = {}) => {
    const plugin = withReactCompilerCache(makePlugin(), {
      cwd: appDir,
      cacheRoot,
      base: appDir,
      toolchain: [viteConfig],
      env,
      useWorkerPool: false,
      ...rest,
    })
    plugin.configResolved({ command, build: { sourcemap }, plugins })
    return plugin
  }

  const entries = () =>
    fs.existsSync(cacheRoot)
      ? fs.readdirSync(cacheRoot, { recursive: true }).filter(name => /\.(js|json)$/.test(String(name)))
      : []

  return { root, appDir, viteConfig, cacheRoot, calls, wrap, entries }
}

test.skipIf(!hasWebBabel)('resolveToolchainPackages resolves full transitive dependency closure including both @babel/types majors', () => {
  const packages = resolveToolchainPackages(webDir)
  const names = packages.map(pkg => pkg.name)
  expect(names).toEqual(expect.arrayContaining([
    '@babel/core',
    'babel-plugin-react-compiler',
    '@vitejs/plugin-react',
    '@rolldown/plugin-babel',
    '@babel/parser',
    '@babel/traverse',
    '@babel/generator',
    '@babel/types',
  ]))
  // babel-plugin-react-compiler depends on @babel/types 7.x while @babel/core 8.x depends on 8.x:
  // both resolved manifests must be present in the closure.
  const babelTypesVersions = packages
    .filter(pkg => pkg.name === '@babel/types' && pkg.manifestPath)
    .map(pkg => JSON.parse(fs.readFileSync(pkg.manifestPath, 'utf8')).version)
  expect(babelTypesVersions.some(v => v.startsWith('7.'))).toBe(true)
  expect(babelTypesVersions.some(v => v.startsWith('8.'))).toBe(true)
  for (const pkg of packages) {
    expect(pkg.realEntry, `${pkg.name} realEntry`).toBeTruthy()
    expect(pkg.manifestPath, `${pkg.name} manifestPath`).toBeTruthy()
    expect(JSON.parse(fs.readFileSync(pkg.manifestPath, 'utf8')).name).toBe(pkg.name)
  }
})

test('cache stores raw .js when sourcemap is off, .json when on, and keys on code, manifests, config, options, NODE_ENV, and sourcemap', async () => {
  const t = setupCacheFixture()
  const id = path.join(t.appDir, 'src/App.tsx')

  const cold = await t.wrap().transform.handler('<App/>', id)
  const warm = await t.wrap().transform.handler('<App/>', id)
  expect(warm).toEqual(cold)
  expect(warm.map).toBeNull()
  expect(t.calls).toHaveLength(1)
  expect(t.entries().some(name => String(name).endsWith('.js'))).toBe(true)

  // Enabling sourcemaps uses a separate generation, stores .json, and restores sourcesContent from code.
  const coldSm = await t.wrap({ sourcemap: true }).transform.handler('<App/>', id)
  const warmSm = await t.wrap({ sourcemap: true }).transform.handler('<App/>', id)
  expect(warmSm).toEqual(coldSm)
  expect(warmSm.map.sourcesContent).toEqual(['<App/>'])
  expect(t.calls).toHaveLength(2)
  expect(t.entries().some(name => String(name).endsWith('.json'))).toBe(true)

  // Changing code, compilerOptions, NODE_ENV, config, or package manifests misses the cache.
  await t.wrap().transform.handler('<App v2/>', id)
  expect(t.calls).toHaveLength(3)

  await t.wrap({ compilerOptions: { target: '19' } }).transform.handler('<App/>', id)
  expect(t.calls).toHaveLength(4)

  await t.wrap({ env: { NODE_ENV: 'development' } }).transform.handler('<App/>', id)
  expect(t.calls).toHaveLength(5)

  fs.writeFileSync(t.viteConfig, '// config v2')
  await t.wrap().transform.handler('<App/>', id)
  expect(t.calls).toHaveLength(6)

  fs.writeFileSync(
    path.join(t.appDir, 'node_modules/babel-plugin-react-compiler/package.json'),
    '{"name":"babel-plugin-react-compiler","version":"1.0.1","main":"index.js","dependencies":{"@babel/types":"^7.26.0"}}',
  )
  await t.wrap().transform.handler('<App/>', id)
  expect(t.calls).toHaveLength(7)

  // Bumping a transitive dependency of babel-plugin-react-compiler also invalidates the generation.
  fs.writeFileSync(
    path.join(t.appDir, 'node_modules/babel-plugin-react-compiler/node_modules/@babel/types/package.json'),
    '{"name":"@babel/types","version":"7.29.9","main":"index.js"}',
  )
  await t.wrap().transform.handler('<App/>', id)
  expect(t.calls).toHaveLength(8)

  // Corrupt JSON entry degrades cleanly to a cache miss.
  for (const name of t.entries().filter(n => String(n).endsWith('.json'))) {
    fs.writeFileSync(path.join(t.cacheRoot, String(name)), '{torn')
  }
  const recovered = await t.wrap({ sourcemap: true }).transform.handler('<App/>', id)
  expect(recovered.code).toBe('compiled(<App/>)')
  expect(t.calls).toHaveLength(9)
})

test('two checkouts with identical pnpm virtual-store slots share one cache generation', async () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'compiler-cache-shared-'))
  temporary.push(root)
  const sharedCache = path.join(root, '.cache/hermes-react-compiler')
  const makeWorkspace = name => {
    const dir = path.join(root, name)
    const slot = path.join(dir, 'node_modules/.pnpm/@babel+core@8.0.7/node_modules/@babel/core')
    fs.mkdirSync(slot, { recursive: true })
    fs.writeFileSync(path.join(slot, 'package.json'), '{"name":"@babel/core","version":"8.0.7","main":"index.js"}')
    fs.writeFileSync(path.join(slot, 'index.js'), 'module.exports = {}')
    fs.mkdirSync(path.join(dir, 'node_modules/@babel'), { recursive: true })
    fs.symlinkSync(slot, path.join(dir, 'node_modules/@babel/core'), 'junction')
    fs.writeFileSync(path.join(dir, 'package.json'), '{"name":"desktop","type":"module"}')
    fs.writeFileSync(path.join(dir, 'vite.config.ts'), '// identical config')
    return dir
  }
  const desktop = makeWorkspace('desktop')
  const mirror = makeWorkspace('webapp-mirror')
  const calls = []
  const run = (dir, code) => {
    const plugin = withReactCompilerCache(
      { transform: { handler: async (c, id) => { calls.push(id); return { code: `ok(${c})`, map: null } } } },
      { cwd: dir, cacheRoot: sharedCache, base: dir, toolchain: [path.join(dir, 'vite.config.ts')], useWorkerPool: false },
    )
    plugin.configResolved({ command: 'build', build: { sourcemap: false }, plugins: [] })
    return plugin.transform.handler(code, path.join(dir, 'src/App.tsx'))
  }
  const first = await run(desktop, '<App/>')
  const second = await run(mirror, '<App/>')
  expect(second).toEqual(first)
  expect(calls).toHaveLength(1)
  expect(fs.readdirSync(sharedCache)).toHaveLength(1)
})

test('failed/watch builds never prune, clean builds prune stale entries, and serve/null cacheRoot write nothing', async () => {
  const t = setupCacheFixture()
  const a = path.join(t.appDir, 'src/A.tsx')
  const b = path.join(t.appDir, 'src/B.tsx')

  const first = t.wrap()
  await first.transform.handler('<A/>', a)
  await first.transform.handler('<B/>', b)
  await t.wrap({ env: { NODE_ENV: 'development' } }).transform.handler('<A/>', a)
  expect(fs.readdirSync(t.cacheRoot)).toHaveLength(2)
  expect(t.entries()).toHaveLength(3)

  // Watch builds never prune.
  const watch = t.wrap()
  await watch.transform.handler('<A/>', a)
  await watch.closeBundle.call({ meta: { watchMode: true } })
  expect(t.entries()).toHaveLength(3)

  // Failed builds never prune.
  const failed = t.wrap()
  await failed.transform.handler('<A/>', a)
  await failed.buildEnd.call({ meta: {} }, new Error('compile failed'))
  await failed.closeBundle.call({ meta: {} })
  expect(t.entries()).toHaveLength(3)

  // Clean build preserves a recently used sibling generation and recent in-flight .tmp files,
  // while pruning unused entries in the active generation.
  const activeGen = fs.readdirSync(t.cacheRoot).find(name => fs.readdirSync(path.join(t.cacheRoot, name)).length === 2)
  const siblingGen = fs.readdirSync(t.cacheRoot).find(name => name !== activeGen)
  const inflightTmp = path.join(t.cacheRoot, activeGen, 'inflight.1234.1.tmp')
  fs.writeFileSync(inflightTmp, 'writing')
  const second = t.wrap()
  await second.transform.handler('<A/>', a)
  await second.buildEnd.call({ meta: {} })
  await second.closeBundle.call({ meta: {} })
  expect(fs.readdirSync(t.cacheRoot)).toHaveLength(2)
  expect(fs.existsSync(inflightTmp)).toBe(true)
  expect(fs.readdirSync(path.join(t.cacheRoot, activeGen)).filter(n => !n.endsWith('.tmp'))).toHaveLength(1)

  // Once a sibling generation ages past generationTtlMs, a clean build prunes it.
  const oldSec = (Date.now() - 10 * 24 * 60 * 60 * 1000) / 1000
  fs.utimesSync(path.join(t.cacheRoot, siblingGen), oldSec, oldSec)
  const third = t.wrap()
  await third.transform.handler('<A/>', a)
  await third.buildEnd.call({ meta: {} })
  await third.closeBundle.call({ meta: {} })
  expect(fs.readdirSync(t.cacheRoot)).toHaveLength(1)
  expect(t.entries()).toHaveLength(1)

  // Serve (vite dev) never touches disk cache.
  const devRoot = path.join(t.root, 'never-dev')
  const devPlugin = t.wrap({ command: 'serve', cacheRoot: devRoot })
  await devPlugin.transform.handler('<A/>', a)
  expect(fs.existsSync(devRoot)).toBe(false)

  // Plugin API override with cacheRoot: null disables disk writes cleanly (read-only source builds).
  const optOutRoot = path.join(t.root, 'never-optout')
  const optOut = t.wrap({
    cacheRoot: optOutRoot,
    plugins: [{ name: COMPILER_CACHE_ROOT_PLUGIN, api: { cacheRoot: null } }],
  })
  await optOut.transform.handler('<A/>', a)
  expect(fs.existsSync(optOutRoot)).toBe(false)
})

test('custom compile/dispose hooks run on misses and dispose once across buildEnd/closeBundle', async () => {
  const t = setupCacheFixture()
  const compiled = []
  let disposed = 0
  const plugin = t.wrap({
    compile: async (code, id) => {
      compiled.push(id)
      return { code: `pool(${code})`, map: null }
    },
    dispose: async () => { disposed++ },
  })
  const id = path.join(t.appDir, 'src/Widget.tsx')
  expect(await plugin.transform.handler('<Widget/>', id)).toEqual({ code: 'pool(<Widget/>)', map: null })
  expect(compiled).toEqual([id])
  expect(t.calls).toHaveLength(0)

  await plugin.buildEnd.call({ meta: { watchMode: true } })
  expect(disposed).toBe(0)
  await plugin.buildEnd.call({ meta: {} })
  await plugin.closeBundle.call({ meta: {} })
  expect(disposed).toBe(1)
})

test('worker pool failure degrades cleanly to in-process compilation', async () => {
  const t = setupCacheFixture()
  const a = path.join(t.appDir, 'src/A.tsx')
  const b = path.join(t.appDir, 'src/B.tsx')
  const c = path.join(t.appDir, 'src/C.tsx')
  // Fixture @babel/core is a stub missing transformSync, so worker startup fails and falls back in-process.
  const plugin = t.wrap({
    useWorkerPool: true,
    env: { NODE_ENV: 'production', RAYON_NUM_THREADS: '4' },
    plugins: [{ name: COMPILER_CACHE_ROOT_PLUGIN, api: { cacheRoot: null } }],
  })
  expect((await plugin.transform.handler('<A/>', a)).code).toBe('compiled(<A/>)')
  expect((await plugin.transform.handler('<B/>', b)).code).toBe('compiled(<B/>)')
  expect((await plugin.transform.handler('<C/>', c)).code).toBe('compiled(<C/>)')
  expect(t.calls).toEqual([a, b, c])
  await plugin.buildEnd.call({ meta: {} })
})

test.skipIf(!hasDesktopBabel)('createReactCompilerPool compiles TSX/TS in worker threads and surfaces Babel errors', async () => {
  const pool = createReactCompilerPool({ cwd: desktopDir, sourceMap: false, maxWorkers: 2 })
  try {
    const [a, b] = await Promise.all([
      pool.compile('export function Greeting({ name }: { name: string }) { return <div>{name}</div> }', path.join(desktopDir, 'src/Greeting.tsx')),
      pool.compile('export const double = (n: number) => n * 2', path.join(desktopDir, 'src/math.ts')),
    ])
    expect(a.code).toMatch(/react\/compiler-runtime/)
    expect(a.map).toBeNull()
    expect(b.code).toMatch(/double/)
    await expect(
      pool.compile('export function Broken( { return <div/> }', path.join(desktopDir, 'src/Broken.tsx')),
    ).rejects.toThrow(/\[BabelError\]/)
  } finally {
    await pool.dispose()
  }
})

test('computeWorkerCount stays inside RAYON_NUM_THREADS, HERMES_WEB_BUILD_LIGHT, and host/cgroup memory caps', () => {
  expect(computeWorkerCount({ env: { HERMES_WEB_BUILD_LIGHT: '1' }, cores: 12, totalMemoryMb: 16384, cgroupLimitMb: null })).toBe(0)
  // 2-vCPU VPS (RAYON_NUM_THREADS=1) and 4-vCPU VPS (RAYON_NUM_THREADS=2) stay in-process within thread budget.
  expect(computeWorkerCount({ env: { RAYON_NUM_THREADS: '1' }, cores: 2, totalMemoryMb: 3788, cgroupLimitMb: null })).toBe(0)
  expect(computeWorkerCount({ env: { RAYON_NUM_THREADS: '2' }, cores: 4, totalMemoryMb: 3788, cgroupLimitMb: null })).toBe(0)
  // 3.7 GiB host with 4-thread budget caps at 2 workers.
  expect(computeWorkerCount({ env: { RAYON_NUM_THREADS: '4' }, cores: 8, totalMemoryMb: 3788, cgroupLimitMb: null })).toBe(2)
  // 2 GiB cgroup container stays in-process even with many cores.
  expect(computeWorkerCount({ env: { RAYON_NUM_THREADS: '6' }, cores: 12, totalMemoryMb: 16384, cgroupLimitMb: 2048 })).toBe(0)
  // 8-core / 16 GiB (4-thread budget) gets 3 workers (+ main = 4).
  expect(computeWorkerCount({ env: { RAYON_NUM_THREADS: '4' }, cores: 8, totalMemoryMb: 16384, cgroupLimitMb: null })).toBe(3)
  // 12-core / 16 GiB with maxWorkers=4 caps at 4; default Desktop cap allows up to 8.
  expect(computeWorkerCount({ env: { RAYON_NUM_THREADS: '6' }, cores: 12, totalMemoryMb: 16384, cgroupLimitMb: null, maxWorkers: 4 })).toBe(4)
  expect(computeWorkerCount({ env: {}, cores: 12, totalMemoryMb: 16384, cgroupLimitMb: null })).toBe(8)
})
