import { createRequire } from 'node:module'
import path from 'node:path'
import { pathToFileURL } from 'node:url'
import { parentPort, workerData } from 'node:worker_threads'

const { cwd, sourceMap, compilerOptions } = workerData
const requireFromWorkspace = createRequire(path.join(cwd, 'package.json'))
const babel = await import(pathToFileURL(requireFromWorkspace.resolve('@babel/core')).href)
if (typeof babel.loadOptionsAsync !== 'function' || typeof babel.transformAsync !== 'function') {
  throw new Error('Resolved @babel/core is missing loadOptionsAsync/transformAsync')
}
const { reactCompilerPreset } = await import(pathToFileURL(requireFromWorkspace.resolve('@vitejs/plugin-react')).href)
const compilerPreset = reactCompilerPreset(compilerOptions).preset

function parserPluginsFor(id) {
  const clean = id.split('?')[0]
  if (clean.endsWith('.tsx')) return ['typescript', 'jsx']
  if (clean.endsWith('.ts') || clean.endsWith('.mts') || clean.endsWith('.cts')) return ['typescript']
  if (clean.endsWith('.jsx')) return ['jsx']
  return []
}

parentPort.on('message', async ({ seq, code, id }) => {
  try {
    const loadedOptions = await babel.loadOptionsAsync({
      cwd,
      babelrc: false,
      configFile: false,
      sourceMaps: sourceMap,
      inputSourceMap: false,
      filename: id,
      parserOpts: {
        sourceType: 'module',
        allowAwaitOutsideFunction: true,
        plugins: parserPluginsFor(id),
      },
      presets: [compilerPreset],
    })
    if (!loadedOptions || loadedOptions.plugins.length === 0) {
      parentPort.postMessage({ seq, result: null })
      return
    }
    const transformed = await babel.transformAsync(code, loadedOptions)
    parentPort.postMessage({
      seq,
      result: transformed ? { code: transformed.code ?? undefined, map: sourceMap ? transformed.map : null } : null,
    })
  } catch (err) {
    parentPort.postMessage({
      seq,
      error: {
        message: err?.message ?? String(err),
        loc: err?.loc,
        pos: err?.pos,
        code: err?.code,
        reasonCode: err?.reasonCode,
      },
    })
  }
})
