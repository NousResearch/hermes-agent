import assert from 'node:assert/strict'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { test } from 'vitest'

import {
  createRendererIndexCache,
  createRendererIndexWalker,
  missingRendererAssets,
  parseLazyChunkRefs,
  parseModuleAssetRefs,
  presentRendererIndexes,
  type RendererBundleDeps
} from './renderer-bundle'

// A production-shaped index.html: the module entry Vite emits plus a
// modulepreload for a lazy chunk. These are the refs the browser fetches
// before any app code runs, and the ones a torn update leaves dangling.
const INDEX_HTML = [
  '<!doctype html>',
  '<html>',
  '  <head>',
  '    <script type="module" crossorigin src="/assets/index-a1b2c3.js"></script>',
  '    <link rel="modulepreload" href="/assets/shiki-block-COiz1pEN.js" />',
  '    <link rel="stylesheet" href="/assets/index-d4e5f6.css" />',
  '  </head>',
  '  <body><div id="root"></div></body>',
  '</html>'
].join('\n')

test('parseModuleAssetRefs collects module scripts and modulepreload hrefs', () => {
  assert.deepEqual(parseModuleAssetRefs(INDEX_HTML), ['/assets/index-a1b2c3.js', '/assets/shiki-block-COiz1pEN.js'])
})

test('parseModuleAssetRefs ignores non-module tags (plain stylesheet, non-module script)', () => {
  const html = [
    '<link rel="stylesheet" href="/assets/app.css" />',
    '<script src="/assets/analytics.js"></script>',
    '<script type="module" src="/assets/entry.js"></script>'
  ].join('\n')

  // Only the type="module" script is a boot-critical module ref; the stylesheet
  // and the classic (non-module) script are not part of the module graph.
  assert.deepEqual(parseModuleAssetRefs(html), ['/assets/entry.js'])
})

test('parseModuleAssetRefs drops absolute/CDN URLs — they are not this generation', () => {
  const html = [
    '<script type="module" src="https://cdn.example.com/vendor.js"></script>',
    '<link rel="modulepreload" href="//cdn.example.com/chunk.js" />',
    '<script type="module" src="/assets/local.js"></script>'
  ].join('\n')

  assert.deepEqual(parseModuleAssetRefs(html), ['/assets/local.js'])
})

test('parseModuleAssetRefs strips a leading ./ and any query/hash suffix', () => {
  const html = [
    '<script type="module" src="./assets/entry.js?v=123"></script>',
    '<link rel="modulepreload" href="./assets/lazy.js#frag" />'
  ].join('\n')

  assert.deepEqual(parseModuleAssetRefs(html), ['assets/entry.js', 'assets/lazy.js'])
})

test('parseModuleAssetRefs returns [] for empty/nullish/module-free html', () => {
  assert.deepEqual(parseModuleAssetRefs(''), [])
  assert.deepEqual(parseModuleAssetRefs(undefined as unknown as string), [])
  assert.deepEqual(parseModuleAssetRefs('<html><body>no modules here</body></html>'), [])
})

// Build a deps object whose fs is backed by an in-memory set of files that
// "exist beside index.html", so the intact/torn matrix is testable without a
// real bundle on disk.
function depsFor(indexDir: string, html: string, presentFiles: string[]): RendererBundleDeps {
  const present = new Set(presentFiles.map(f => path.join(indexDir, f)))

  return {
    readFileSync: () => html,
    existsSync: (file: string) => present.has(file)
  }
}

const INDEX_PATH = path.join('/app', 'dist', 'index.html')
const INDEX_DIR = path.dirname(INDEX_PATH)

test('missingRendererAssets: intact generation reports nothing missing', () => {
  const deps = depsFor(INDEX_DIR, INDEX_HTML, ['assets/index-a1b2c3.js', 'assets/shiki-block-COiz1pEN.js'])

  assert.deepEqual(missingRendererAssets(INDEX_PATH, deps), [])
})

test('missingRendererAssets: torn generation names the dangling chunk', () => {
  // The exact real-world crash: index.html names shiki-block-COiz1pEN.js but the
  // update never wrote it beside index.html.
  const deps = depsFor(INDEX_DIR, INDEX_HTML, ['assets/index-a1b2c3.js'])

  assert.deepEqual(missingRendererAssets(INDEX_PATH, deps), ['/assets/shiki-block-COiz1pEN.js'])
})

test('missingRendererAssets: existence is checked relative to the index dir, per copy', () => {
  // The same module name present next to one index but not the other is how a
  // split app.asar vs app.asar.unpacked package presents: one copy is intact,
  // the other is torn. Resolution must be dir-relative so the loader can prefer
  // the intact copy.
  const unpackedIndex = path.join('/app', 'app.asar.unpacked', 'dist', 'index.html')
  const unpackedDir = path.dirname(unpackedIndex)

  const intact = depsFor(unpackedDir, INDEX_HTML, ['assets/index-a1b2c3.js', 'assets/shiki-block-COiz1pEN.js'])

  const torn = depsFor(INDEX_DIR, INDEX_HTML, ['assets/index-a1b2c3.js'])

  assert.deepEqual(missingRendererAssets(unpackedIndex, intact), [])
  assert.deepEqual(missingRendererAssets(INDEX_PATH, torn), ['/assets/shiki-block-COiz1pEN.js'])
})

test('missingRendererAssets: an unreadable index is not treated as torn', () => {
  // A read failure is the existence gate's concern, not this check's — returning
  // [] here keeps the caller from skipping a copy it never actually inspected.
  const deps: RendererBundleDeps = {
    readFileSync: () => {
      throw new Error('EACCES: permission denied')
    },
    existsSync: () => false
  }

  assert.deepEqual(missingRendererAssets(INDEX_PATH, deps), [])
})

// #96857: a stat on a path inside app.asar goes through Electron's asar shim, which constructs the
// deprecated fs.Stats and prints DEP0180 on every packaged launch. Choosing a renderer copy must
// answer from reads and existence checks alone, for the in-archive copy as much as the unpacked one.
test('renderer index probes never stat, so app.asar paths never construct fs.Stats', () => {
  const resources = path.join('/opt', 'Hermes', 'resources')
  const copies = ['app.asar.unpacked', 'app.asar'].map(root => path.join(resources, root, 'dist'))
  const files = new Map<string, string>()

  for (const dir of copies) {
    files.set(path.join(dir, 'index.html'), INDEX_HTML)

    for (const chunk of ['assets/index-a1b2c3.js', 'assets/shiki-block-COiz1pEN.js']) {
      files.set(path.join(dir, chunk), '')
    }
  }

  const statted: string[] = []

  const stat = (file: string) => {
    statted.push(file)
    throw new Error('DEP0180: fs.Stats constructor is deprecated')
  }

  const fsStub = {
    readFileSync: (file: string) => {
      const body = files.get(file)

      if (body === undefined) {
        throw Object.assign(new Error(`ENOENT: ${file}`), { code: 'ENOENT' })
      }

      return body
    },
    existsSync: (file: string) => files.has(file),
    statSync: stat,
    lstatSync: stat
  }

  const [unpackedIndex, asarIndex] = copies.map(dir => path.join(dir, 'index.html'))

  const present = presentRendererIndexes(
    [unpackedIndex, asarIndex, unpackedIndex, path.join('/nope', 'index.html')],
    fsStub
  )

  assert.deepEqual(present, [unpackedIndex, asarIndex])
  assert.deepEqual(
    present.map(index => missingRendererAssets(index, fsStub)),
    [[], []]
  )
  assert.deepEqual(statted, [])
})

// ---------------------------------------------------------------------------
// Lazy-chunk (__vite__mapDeps) awareness — #93479. index.html only names the
// boot-critical modules; the chunks behind React.lazy() routes (syntax-diff-*,
// shiki-*, mermaid-embed-*) live in each chunk's inline __vite__mapDeps table.
// A torn install whose preloads are intact but whose lazy chunks are missing
// used to pass the generation check and die on the first lazy import.
// ---------------------------------------------------------------------------

// Production-shaped Vite output: the deps table definition plus an index-only
// call site that must NOT be misread as a filename list.
const ENTRY_JS = [
  'const __vite__mapDeps=(i,m=__vite__mapDeps,d=(m.f||(m.f=[',
  '"assets/syntax-diff-Bo0962zh.js","assets/shiki-block-COiz1pEN.js","assets/mermaid-embed-Cq7Xw2aa.js"',
  '])))=>i.map(i=>d[i]);',
  'const load=()=>import("./syntax-diff").then(m=>m.default);',
  '__vite__mapDeps([0,1])'
].join('\n')

test('parseLazyChunkRefs reads the __vite__mapDeps filename table, not call sites', () => {
  assert.deepEqual(parseLazyChunkRefs(ENTRY_JS), [
    'assets/syntax-diff-Bo0962zh.js',
    'assets/shiki-block-COiz1pEN.js',
    'assets/mermaid-embed-Cq7Xw2aa.js'
  ])
})

test('parseLazyChunkRefs returns [] for chunk-free/nullish js', () => {
  assert.deepEqual(parseLazyChunkRefs(''), [])
  assert.deepEqual(parseLazyChunkRefs(undefined as unknown as string), [])
  assert.deepEqual(parseLazyChunkRefs('console.log("no deps table here")'), [])
})

// deps helper for the graph walk: per-file contents, not one shared html.
function graphDepsFor(indexDir: string, files: Record<string, string>): RendererBundleDeps {
  const byPath = new Map(Object.entries(files).map(([rel, content]) => [path.join(indexDir, rel), content]))

  return {
    readFileSync: (file: string) => {
      const content = byPath.get(file)

      if (content === undefined) {
        throw new Error(`ENOENT: ${file}`)
      }

      return content
    },
    existsSync: (file: string) => byPath.has(file)
  }
}

const GRAPH_INDEX_HTML = [
  '<!doctype html>',
  '<script type="module" crossorigin src="./assets/index-a1b2c3.js"></script>'
].join('\n')

test('missingRendererAssets: generation with all lazy chunks present is intact', () => {
  const deps = graphDepsFor(INDEX_DIR, {
    'index.html': GRAPH_INDEX_HTML,
    'assets/index-a1b2c3.js': ENTRY_JS,
    'assets/syntax-diff-Bo0962zh.js': '// present',
    'assets/shiki-block-COiz1pEN.js': '// present',
    'assets/mermaid-embed-Cq7Xw2aa.js': '// present'
  })

  assert.deepEqual(missingRendererAssets(INDEX_PATH, deps), [])
})

test('missingRendererAssets: torn lazy chunk is detected even when every preload exists', () => {
  // The exact #93479 shape: index.html's own module list checks out, but the
  // syntax-diff chunk behind React.lazy() never landed. Loading this copy
  // boots fine and then blanks the workspace on the first diff render.
  const deps = graphDepsFor(INDEX_DIR, {
    'index.html': GRAPH_INDEX_HTML,
    'assets/index-a1b2c3.js': ENTRY_JS,
    'assets/shiki-block-COiz1pEN.js': '// present',
    'assets/mermaid-embed-Cq7Xw2aa.js': '// present'
  })

  assert.deepEqual(missingRendererAssets(INDEX_PATH, deps), ['assets/syntax-diff-Bo0962zh.js'])
})

test('missingRendererAssets: walks transitive map-deps without looping on cycles', () => {
  // A lazy chunk can carry its own deps table (shiki language chunks do).
  // The walk must follow it — and a mutual reference must not hang the boot.
  const deps = graphDepsFor(INDEX_DIR, {
    'index.html': GRAPH_INDEX_HTML,
    'assets/index-a1b2c3.js': [
      'const __vite__mapDeps=(i,m=__vite__mapDeps,d=(m.f||(m.f=["assets/level-one-aaa.js"])))=>i.map(i=>d[i]);'
    ].join('\n'),
    'assets/level-one-aaa.js': [
      'const __vite__mapDeps=(i,m=__vite__mapDeps,d=(m.f||(m.f=[',
      '"assets/index-a1b2c3.js","assets/level-two-bbb.js"',
      '])))=>i.map(i=>d[i]);'
    ].join('\n')
  })

  assert.deepEqual(missingRendererAssets(INDEX_PATH, deps), ['assets/level-two-bbb.js'])
})

// Every window open used to re-walk the whole renderer generation (read
// renderer-manifest.json plus every chunk) synchronously on the main thread.
// Boot validates once; secondary windows reuse that path until something
// re-checks the disk on purpose.
test('createRendererIndexCache walks once and reuses the validated generation', () => {
  let walks = 0
  const cache = createRendererIndexCache(() => {
    walks += 1

    return { index: '/dist/index.html', missing: [] }
  })

  assert.equal(cache.resolve(), '/dist/index.html')
  assert.equal(cache.resolve(), '/dist/index.html')
  assert.equal(cache.resolve(), '/dist/index.html')
  assert.equal(walks, 1)
})

test('createRendererIndexCache.fresh re-reads the disk and caches the new generation', () => {
  let generation = 'a'
  const cache = createRendererIndexCache(() => ({ index: `/dist/${generation}/index.html`, missing: [] }))

  assert.equal(cache.resolve(), '/dist/a/index.html')

  generation = 'b'

  assert.equal(cache.fresh().index, '/dist/b/index.html')
  assert.equal(cache.resolve(), '/dist/b/index.html')
})

test('a torn walk is never cached, so a repaired bundle heals the next open', () => {
  let torn = true
  let walks = 0
  const cache = createRendererIndexCache(() => {
    walks += 1

    return torn ? { index: '/dist/torn/index.html', missing: ['assets/lazy.js'] } : { index: '/dist/ok/index.html', missing: [] }
  })

  assert.deepEqual(cache.fresh(), { index: '/dist/torn/index.html', missing: ['assets/lazy.js'] })
  // Not memoized: resolve() must look again and find the repaired generation.
  torn = false
  assert.equal(cache.resolve(), '/dist/ok/index.html')
  assert.equal(cache.resolve(), '/dist/ok/index.html')
  assert.equal(walks, 2)
})

test('a fresh walk that turns torn drops the previously validated path', () => {
  let torn = false
  const cache = createRendererIndexCache(() => (torn ? { index: '/dist/new/index.html', missing: ['index.js'] } : { index: '/old/index.html', missing: [] }))

  assert.equal(cache.resolve(), '/old/index.html')

  torn = true

  assert.equal(cache.fresh().missing.length, 1)
  // The memo is gone: the next window resolves from disk again rather than
  // loading a path the recovery walk just called incomplete.
  torn = false
  assert.equal(cache.resolve(), '/old/index.html')
})

function writeRendererCopy(dir: string, name: string, complete: boolean): string {
  const copy = path.join(dir, name)

  fs.mkdirSync(path.join(copy, 'assets'), { recursive: true })
  fs.writeFileSync(path.join(copy, 'index.html'), '<script type="module" src="/assets/entry.js"></script>')

  if (complete) {
    fs.writeFileSync(path.join(copy, 'assets', 'entry.js'), 'export const x = 1\n')
  }

  return path.join(copy, 'index.html')
}

test('createRendererIndexWalker picks the first complete copy and logs the torn ones', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-walker-'))

  try {
    const torn = writeRendererCopy(dir, 'torn', false)
    const ok = writeRendererCopy(dir, 'ok', true)
    const logs: string[] = []

    const resolution = createRendererIndexWalker({ candidates: () => [torn, ok], log: message => logs.push(message) })()

    assert.equal(resolution.index, ok)
    assert.deepEqual(resolution.missing, [])
    assert.equal(logs.length, 1)
    assert.match(logs[0], /skipping torn renderer bundle/)
  } finally {
    fs.rmSync(dir, { force: true, recursive: true })
  }
})

test('createRendererIndexWalker falls back to the first copy when every one is torn', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-walker-'))

  try {
    const first = writeRendererCopy(dir, 'first', false)
    const second = writeRendererCopy(dir, 'second', false)
    const logs: string[] = []

    const resolution = createRendererIndexWalker({ candidates: () => [first, second], log: message => logs.push(message) })()

    // The first copy loads (better than a blank window) with ITS missing list.
    assert.equal(resolution.index, first)
    assert.deepEqual(resolution.missing, ['/assets/entry.js'])
    assert.equal(logs.length, 3)
    assert.match(logs.at(-1)!, /every renderer bundle is incomplete/)
  } finally {
    fs.rmSync(dir, { force: true, recursive: true })
  }
})

test('createRendererIndexWalker reports a missing renderer bundle with the tried paths', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-walker-'))
  const absent = [path.join(dir, 'a', 'index.html'), path.join(dir, 'b', 'index.html')]
  const logs: string[] = []

  try {
    const resolution = createRendererIndexWalker({ candidates: () => absent, log: message => logs.push(message) })()

    assert.equal(resolution.index, absent[0])
    assert.deepEqual(resolution.missing, [])
    assert.equal(logs.length, 1)
    assert.match(logs[0], /index\.html not found/)
  } finally {
    fs.rmSync(dir, { force: true, recursive: true })
  }
})

test('createRendererIndexCache does not memoize an absent bundle when nothing is on disk yet', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-walker-absent-'))
  const first = path.join(dir, 'a', 'index.html')
  const second = path.join(dir, 'b', 'index.html')

  try {
    const cache = createRendererIndexCache(
      createRendererIndexWalker({ candidates: () => [first, second], log: () => undefined })
    )

    const initial = cache.fresh()

    assert.equal(initial.index, first)
    assert.equal(initial.present, false)

    // Later, a complete bundle lands in the second candidate: resolve() must
    // re-walk and discover it instead of returning the non-existent first path.
    writeRendererCopy(dir, 'b', true)
    assert.equal(cache.resolve(), second)
  } finally {
    fs.rmSync(dir, { force: true, recursive: true })
  }
})
