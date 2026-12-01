import assert from 'node:assert/strict'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { build as viteBuild } from 'vite'
import { test } from 'vitest'

import { preloadMainBundle, selectMainPreloads } from './preload-main-bundle.mjs'

function makeChunk(fileName, { code = '', dynamicImports = [], facadeModuleId = null, imports = [], isEntry = false, css = [] } = {}) {
  return {
    type: 'chunk',
    fileName,
    code,
    isEntry,
    facadeModuleId,
    imports,
    dynamicImports,
    viteMetadata: { importedCss: new Set(css) }
  }
}

function makeAsset(fileName, source = '') {
  return { type: 'asset', fileName, source }
}

test('selectMainPreloads bounds static JS and CSS by size, excludes entry and lazy dynamicImports', () => {
  const bundle = {
    'assets/index-1.js': makeChunk('assets/index-1.js', {
      isEntry: true,
      facadeModuleId: '/repo/apps/desktop/index.html',
      imports: ['assets/sync-1.js'],
      dynamicImports: ['assets/main-1.js']
    }),
    'assets/sync-1.js': makeChunk('assets/sync-1.js', { code: 'x'.repeat(5000) }),
    'assets/main-1.js': makeChunk('assets/main-1.js', {
      facadeModuleId: '/repo/apps/desktop/src/main.tsx',
      code: 'm'.repeat(3000),
      imports: ['assets/sync-1.js', 'assets/actions-1.js', 'assets/tiny-1.js', 'assets/mid-1.js'],
      dynamicImports: ['assets/shiki-1.js'],
      css: ['assets/main-1.css']
    }),
    'assets/actions-1.js': makeChunk('assets/actions-1.js', {
      code: 'a'.repeat(8000),
      imports: ['assets/transitive-1.js'],
      css: ['assets/small-1.css']
    }),
    'assets/transitive-1.js': makeChunk('assets/transitive-1.js', { code: 't'.repeat(2000) }),
    'assets/mid-1.js': makeChunk('assets/mid-1.js', { code: 'd'.repeat(1500) }),
    'assets/tiny-1.js': makeChunk('assets/tiny-1.js', { code: 'y'.repeat(100) }),
    'assets/shiki-1.js': makeChunk('assets/shiki-1.js', {
      code: 's'.repeat(99_000),
      css: ['assets/shiki-1.css']
    }),
    'assets/main-1.css': makeAsset('assets/main-1.css', 'c'.repeat(5000)),
    'assets/small-1.css': makeAsset('assets/small-1.css', 'c'.repeat(200)),
    'assets/shiki-1.css': makeAsset('assets/shiki-1.css', 'c'.repeat(90_000))
  }

  assert.deepEqual(selectMainPreloads(bundle), {
    js: ['assets/main-1.js', 'assets/actions-1.js'],
    css: ['assets/main-1.css']
  })

  assert.deepEqual(selectMainPreloads(bundle, { maxJs: 10, maxCss: 10 }), {
    js: ['assets/main-1.js', 'assets/actions-1.js', 'assets/transitive-1.js', 'assets/mid-1.js', 'assets/tiny-1.js'],
    css: ['assets/main-1.css', 'assets/small-1.css']
  })
})

test('preloadMainBundle emits matching crossorigin preload tags, skips duplicates, and no-ops without main dynamic import', () => {
  const bundle = {
    'assets/index-1.js': makeChunk('assets/index-1.js', {
      isEntry: true,
      dynamicImports: ['assets/main-1.js']
    }),
    'assets/main-1.js': makeChunk('assets/main-1.js', {
      facadeModuleId: '/repo/apps/desktop/src/main.tsx',
      code: 'm'.repeat(1000),
      imports: ['assets/already-1.js', 'assets/actions-1.js'],
      css: ['assets/main-1.css']
    }),
    'assets/already-1.js': makeChunk('assets/already-1.js', { code: 'a'.repeat(9000) }),
    'assets/actions-1.js': makeChunk('assets/actions-1.js', { code: 'b'.repeat(4000) }),
    'assets/main-1.css': makeAsset('assets/main-1.css', 'body{}')
  }

  const plugin = preloadMainBundle()
  plugin.configResolved({ base: './' })

  const html = '<head><link rel="modulepreload" crossorigin href="./assets/already-1.js"></head>'
  const result = plugin.transformIndexHtml.handler(html, { bundle })
  assert.equal(result.html, html)
  assert.deepEqual(result.tags, [
    {
      tag: 'link',
      attrs: { rel: 'modulepreload', crossorigin: true, href: './assets/main-1.js' },
      injectTo: 'head'
    },
    {
      tag: 'link',
      attrs: { rel: 'modulepreload', crossorigin: true, href: './assets/actions-1.js' },
      injectTo: 'head'
    },
    {
      tag: 'link',
      attrs: { rel: 'preload', as: 'style', crossorigin: true, href: './assets/main-1.css' },
      injectTo: 'head'
    }
  ])

  const staticOnlyBundle = {
    'assets/index-1.js': makeChunk('assets/index-1.js', {
      isEntry: true,
      facadeModuleId: '/repo/apps/desktop/src/main.tsx'
    })
  }
  assert.equal(plugin.transformIndexHtml.handler(html, { bundle: staticOnlyBundle }), html)
  assert.equal(plugin.transformIndexHtml.handler(html, {}), html)
})

test('real Vite build with preloadMainBundle injects bounded modulepreload and style preload without affecting plain builds', async () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-preload-vite-'))
  try {
    fs.mkdirSync(path.join(root, 'src'), { recursive: true })
    fs.writeFileSync(
      path.join(root, 'index.html'),
      '<!doctype html><html><head><title>App</title></head><body><script type="module" src="/src/entry.ts"></script></body></html>'
    )
    fs.writeFileSync(path.join(root, 'src/entry.ts'), 'export const boot = () => import("./main")\nvoid boot()\n')
    fs.writeFileSync(path.join(root, 'src/styles.css'), `body { color: #222; /* ${'a'.repeat(4096)} */ }\n`)
    fs.writeFileSync(path.join(root, 'src/lazy.css'), `.lazy { color: #333; /* ${'z'.repeat(8192)} */ }\n`)
    fs.writeFileSync(path.join(root, 'src/lazy.ts'), 'import "./lazy.css"\nexport const lazy = "' + 'L'.repeat(16_384) + '"\n')
    fs.writeFileSync(
      path.join(root, 'src/main.tsx'),
      'import "./styles.css"\nexport const loadLazy = () => import("./lazy")\nconsole.log("main-ready")\n'
    )

    const webappOut = path.join(root, 'dist-webapp')
    await viteBuild({
      root,
      configFile: false,
      base: './',
      logLevel: 'silent',
      plugins: [preloadMainBundle()],
      build: { outDir: webappOut, emptyOutDir: true, manifest: 'renderer-manifest.json' }
    })

    const webappHtml = fs.readFileSync(path.join(webappOut, 'index.html'), 'utf8')
    const manifest = JSON.parse(fs.readFileSync(path.join(webappOut, 'renderer-manifest.json'), 'utf8'))
    const mainChunk = manifest['src/main.tsx']
    const lazyChunk = manifest['src/lazy.ts']

    assert.ok(webappHtml.includes(`<link rel="modulepreload" crossorigin href="./${mainChunk.file}">`))
    assert.ok(webappHtml.includes(`<link rel="preload" as="style" crossorigin href="./${mainChunk.css[0]}">`))
    assert.ok(!webappHtml.includes('<link rel="stylesheet"'))
    assert.ok(!webappHtml.includes(lazyChunk.file))
    assert.ok(!webappHtml.includes(lazyChunk.css[0]))

    const electronOut = path.join(root, 'dist-electron')
    await viteBuild({
      root,
      configFile: false,
      base: './',
      logLevel: 'silent',
      build: { outDir: electronOut, emptyOutDir: true }
    })
    const electronHtml = fs.readFileSync(path.join(electronOut, 'index.html'), 'utf8')
    assert.ok(!electronHtml.includes('rel="preload"'))
    assert.ok(!electronHtml.includes(mainChunk.file))
  } finally {
    fs.rmSync(root, { recursive: true, force: true })
  }
})
