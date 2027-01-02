import { expect, test } from 'vitest'

import { startupChunks } from '../scripts/build/startup-chunks.mjs'

/** A module graph from `{ id: { imports, lazy } }`, answering what the bundler's getModuleInfo does. */
function graph(modules) {
  const ids = Object.keys(modules)
  const info = id => ({
    dynamicImporters: ids.filter(other => modules[other].lazy?.includes(id)),
    importedIds: modules[id].imports ?? [],
    isEntry: id === '/src/entry.ts'
  })
  return Object.fromEntries(startupChunks(ids, info))
}

test('groups only what startup already loads and a lazy page shares', () => {
  const chunks = graph({
    '/src/entry.ts': { imports: ['/src/boot.ts'], lazy: ['/src/main.tsx'] },
    '/src/boot.ts': {},
    '/src/main.tsx': {
      imports: ['/src/boot.ts', '/src/shell.tsx', '/src/button.tsx', '/node_modules/ui/index.js'],
      lazy: ['/src/page.tsx']
    },
    '/src/shell.tsx': {},
    '/src/button.tsx': {},
    '/node_modules/ui/index.js': { imports: ['/src/alias.ts'] },
    '/src/alias.ts': {},
    '/src/page.tsx': {
      imports: ['/src/boot.ts', '/src/button.tsx', '/src/alias.ts', '/node_modules/ui/index.js', '/src/page-only.ts']
    },
    '/src/page-only.ts': {}
  })

  // The entry's modules, main's own and the page's own all stay where they were.
  expect(chunks).toEqual({
    '/src/button.tsx': 'startup-app',
    '/node_modules/ui/index.js': 'startup-vendor',
    // With the package that imports it: in the app chunk the two would import each other.
    '/src/alias.ts': 'startup-vendor'
  })
})

test('leaves a build without the app entry alone', () => {
  expect(graph({ '/src/entry.ts': { imports: ['/src/boot.ts'] }, '/src/boot.ts': {} })).toEqual({})
})
