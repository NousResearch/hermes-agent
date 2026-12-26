// electron-builder rewrites the packaged exe twice within seconds (asar integrity, then version
// resources), each time with one bare
// readFile and writeFile. Send all four through held-exe.mjs.
import path from 'node:path'
import { createRequire, registerHooks } from 'node:module'
import { pathToFileURL } from 'node:url'

const require = createRequire(import.meta.url)
const dist = path.dirname(require.resolve('app-builder-lib'))
const targets = new Set(['electron/win/electronWin.js', 'util/win/resEdit.js'].map(file => pathToFileURL(path.join(dist, file)).href))
const needle = 'import { readFile, writeFile } from "fs/promises";'
const replacement = `import { readFile, writeFile } from ${JSON.stringify(new URL('held-exe.mjs', import.meta.url).href)};`

// Transform the two modules in memory only; an upstream shape change must fail the build, not drop the retry.
registerHooks({
  load(url, context, nextLoad) {
    const loaded = nextLoad(url, context)
    if (!targets.has(url)) return loaded
    const source = loaded.source.toString()
    if (!source.includes(needle)) {
      throw new Error('app-builder-lib exe rewrite shape changed; revalidate patch-electron-builder-held-exe.mjs')
    }
    return { ...loaded, source: source.replace(needle, () => replacement) }
  }
})
