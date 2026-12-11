import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { afterEach, expect, test } from 'vitest'

import {
  computeWorkerCount,
  resolveToolchainPackages,
  withReactCompilerCache,
} from '../web/scripts/react-compiler-cache.mjs'
import { rewriteLucideImports } from '../web/scripts/lucide-direct.mjs'

const repo = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')
const temporary = []
afterEach(() => {
  for (const dir of temporary.splice(0)) fs.rmSync(dir, { recursive: true, force: true })
})

function setupCacheFixture() {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'web-compiler-cache-'))
  temporary.push(root)
  const webDir = path.join(root, 'web')
  fs.mkdirSync(path.join(webDir, 'node_modules/@babel/core'), { recursive: true })
  fs.mkdirSync(path.join(webDir, 'node_modules/babel-plugin-react-compiler'), { recursive: true })
  fs.writeFileSync(path.join(webDir, 'package.json'), '{"name":"web","type":"module"}')
  fs.writeFileSync(
    path.join(webDir, 'node_modules/@babel/core/package.json'),
    '{"name":"@babel/core","version":"8.0.7","main":"index.js"}',
  )
  fs.writeFileSync(path.join(webDir, 'node_modules/@babel/core/index.js'), 'module.exports = {}')
  fs.writeFileSync(
    path.join(webDir, 'node_modules/babel-plugin-react-compiler/package.json'),
    '{"name":"babel-plugin-react-compiler","version":"1.0.0","main":"index.js"}',
  )
  fs.writeFileSync(path.join(webDir, 'node_modules/babel-plugin-react-compiler/index.js'), 'module.exports = {}')
  const viteConfig = path.join(webDir, 'vite.config.ts')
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

  const cacheRoot = path.join(root, '.cache/hermes-react-compiler-web')
  const wrap = ({
    command = 'build',
    sourcemap = false,
    env = { NODE_ENV: 'production' },
    plugins = [],
    ...rest
  } = {}) => {
    const plugin = withReactCompilerCache(makePlugin(), {
      cwd: webDir,
      cacheRoot,
      base: webDir,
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
      ? fs.readdirSync(cacheRoot, { recursive: true }).filter(name => String(name).endsWith('.json'))
      : []

  return { root, webDir, viteConfig, cacheRoot, calls, wrap, entries }
}

test('resolveToolchainPackages resolves all four real Babel/React Compiler manifests from web/', () => {
  const packages = resolveToolchainPackages(path.join(repo, 'web'))
  expect(packages.map(pkg => pkg.name)).toEqual([
    '@babel/core',
    'babel-plugin-react-compiler',
    '@vitejs/plugin-react',
    '@rolldown/plugin-babel',
  ])
  for (const pkg of packages) {
    expect(pkg.realEntry, `${pkg.name} realEntry`).toBeTruthy()
    expect(pkg.manifestPath, `${pkg.name} manifestPath`).toBeTruthy()
    expect(JSON.parse(fs.readFileSync(pkg.manifestPath, 'utf8')).name).toBe(pkg.name)
  }
})

test('web React Compiler cache serves warm hits identically and keys on code, manifests, config, options, NODE_ENV, and sourcemap', async () => {
  const t = setupCacheFixture()
  const id = path.join(t.webDir, 'src/App.tsx')

  const cold = await t.wrap().transform.handler('<App/>', id)
  const warm = await t.wrap().transform.handler('<App/>', id)
  expect(warm).toEqual(cold)
  expect(warm.map).toBeNull()
  expect(t.calls).toHaveLength(1)

  // Enabling sourcemaps uses a separate generation and restores sourcesContent from the input code.
  const coldSm = await t.wrap({ sourcemap: true }).transform.handler('<App/>', id)
  const warmSm = await t.wrap({ sourcemap: true }).transform.handler('<App/>', id)
  expect(warmSm).toEqual(coldSm)
  expect(warmSm.map.sourcesContent).toEqual(['<App/>'])
  expect(t.calls).toHaveLength(2)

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
    path.join(t.webDir, 'node_modules/babel-plugin-react-compiler/package.json'),
    '{"name":"babel-plugin-react-compiler","version":"1.0.1","main":"index.js"}',
  )
  await t.wrap().transform.handler('<App/>', id)
  expect(t.calls).toHaveLength(7)

  // Torn/corrupt JSON degrades cleanly to a miss and rewrites the entry.
  for (const name of t.entries()) fs.writeFileSync(path.join(t.cacheRoot, String(name)), '{corrupt')
  const recovered = await t.wrap().transform.handler('<App/>', id)
  expect(recovered.code).toBe('compiled(<App/>)')
  expect(t.calls).toHaveLength(8)
})

test('web React Compiler cache prunes on clean closeBundle, preserves cache after build errors, and honors plugin cacheRoot override', async () => {
  const t = setupCacheFixture()
  const a = path.join(t.webDir, 'src/A.tsx')
  const b = path.join(t.webDir, 'src/B.tsx')

  const first = t.wrap()
  await first.transform.handler('<A/>', a)
  await first.transform.handler('<B/>', b)
  await t.wrap({ env: { NODE_ENV: 'development' } }).transform.handler('<A/>', a)
  expect(fs.readdirSync(t.cacheRoot)).toHaveLength(2)

  // Watch mode never prunes.
  const watch = t.wrap()
  await watch.transform.handler('<A/>', a)
  await watch.closeBundle.call({ meta: { watchMode: true } })
  expect(t.entries()).toHaveLength(3)

  // A failed build (buildEnd receives an error) must NOT prune cached entries for the next retry.
  const failed = t.wrap()
  await failed.transform.handler('<A/>', a)
  await failed.buildEnd(new Error('mid-build failure'))
  await failed.closeBundle.call({ meta: {} })
  expect(t.entries()).toHaveLength(3)

  // A clean build prunes stale generations and unused entries.
  const second = t.wrap()
  await second.transform.handler('<A/>', a)
  await second.buildEnd()
  await second.closeBundle.call({ meta: {} })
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
    plugins: [{ name: 'hermes:web-compiler-cache-root', api: { cacheRoot: null } }],
  })
  await optOut.transform.handler('<A/>', a)
  expect(fs.existsSync(optOutRoot)).toBe(false)
})

test('worker pool failure degrades cleanly to in-process compilation', async () => {
  const t = setupCacheFixture()
  const a = path.join(t.webDir, 'src/A.tsx')
  const b = path.join(t.webDir, 'src/B.tsx')
  const c = path.join(t.webDir, 'src/C.tsx')
  // Fixture lacks @vitejs/plugin-react so worker startup fails; fallback compiles in-process.
  const plugin = t.wrap({
    useWorkerPool: true,
    env: { NODE_ENV: 'production', RAYON_NUM_THREADS: '4' },
    plugins: [{ name: 'hermes:web-compiler-cache-root', api: { cacheRoot: null } }],
  })
  expect((await plugin.transform.handler('<A/>', a)).code).toBe('compiled(<A/>)')
  expect((await plugin.transform.handler('<B/>', b)).code).toBe('compiled(<B/>)')
  expect((await plugin.transform.handler('<C/>', c)).code).toBe('compiled(<C/>)')
  expect(t.calls).toEqual([a, b, c])
  await plugin.buildEnd()
})

test('computeWorkerCount stays inside RAYON_NUM_THREADS, HERMES_WEB_BUILD_LIGHT, and VPS memory caps', () => {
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
  // 12-core / 16 GiB (6-thread budget) caps at 4 workers.
  expect(computeWorkerCount({ env: { RAYON_NUM_THREADS: '6' }, cores: 12, totalMemoryMb: 16384, cgroupLimitMb: null })).toBe(4)
})

test('rewriteLucideImports rewrites icons directly, normalizes Windows paths, and preserves exact line count', () => {
  const iconMap = new Map([
    ['Check', 'C:\\pkg\\lucide-react\\dist\\esm\\icons\\check.js'],
    ['X', '/pkg/lucide-react/dist/esm/icons/x.js'],
    ['BarChart3', '/pkg/lucide-react/dist/esm/icons/chart-column.js'],
  ])

  const input = [
    `import {`,
    `  Check,`,
    `  X as CloseIcon,`,
    `  /* alias */ BarChart3,`,
    `  type LucideIcon,`,
    `  createLucideIcon,`,
    `} from 'lucide-react';`,
    `import type { LucideProps } from 'lucide-react';`,
    `export const line = 9;`,
  ].join('\n')

  const rewritten = rewriteLucideImports(input, iconMap)
  expect(rewritten).toBeTruthy()
  expect(rewritten.split('\n')).toHaveLength(input.split('\n').length)
  expect(rewritten).toContain(`import Check from "C:/pkg/lucide-react/dist/esm/icons/check.js";`)
  expect(rewritten).toContain(`import CloseIcon from "/pkg/lucide-react/dist/esm/icons/x.js";`)
  expect(rewritten).toContain(`import BarChart3 from "/pkg/lucide-react/dist/esm/icons/chart-column.js";`)
  expect(rewritten).toContain(`import type { LucideIcon } from 'lucide-react';`)
  expect(rewritten).toContain(`import { createLucideIcon } from 'lucide-react';`)
  expect(rewritten.split('\n')[8]).toBe(`export const line = 9;`)

  // Type-only or non-lucide files return null (no-op).
  expect(rewriteLucideImports(`import type { LucideProps } from 'lucide-react';`, iconMap)).toBeNull()
  expect(rewriteLucideImports(`import { useState } from 'react';`, iconMap)).toBeNull()
})
