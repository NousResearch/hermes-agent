import { createRequire } from 'node:module'
import path from 'node:path'
import { parentPort, workerData } from 'node:worker_threads'

const { cwd, sourceMap = false, compilerOptions = {} } = workerData
const requireFromWorkspace = createRequire(path.join(cwd, 'package.json'))
const babel = requireFromWorkspace('@babel/core')
const reactCompiler = requireFromWorkspace('babel-plugin-react-compiler')
if (typeof babel?.transformSync !== 'function') {
  throw new Error('Resolved @babel/core is missing transformSync')
}

const compilerPlugin = babel.createConfigItemSync
  ? [babel.createConfigItemSync([reactCompiler, compilerOptions], { type: 'plugin' })]
  : [[reactCompiler, compilerOptions]]

// Mirrors `@rolldown/plugin-babel`'s per-extension parserOpts so worker compilation
// produces byte-identical output to the in-process plugin pass.
function parserPluginsFor(id) {
  const clean = id.split('?')[0]
  if (clean.endsWith('.tsx')) return ['typescript', 'jsx']
  if (clean.endsWith('.ts')) return ['typescript']
  if (clean.endsWith('.jsx')) return ['jsx']
  return []
}

parentPort.on('message', ({ seq, code, id }) => {
  try {
    const result = babel.transformSync(code, {
      cwd,
      filename: id,
      babelrc: false,
      configFile: false,
      sourceMaps: sourceMap,
      inputSourceMap: false,
      parserOpts: {
        sourceType: 'module',
        allowAwaitOutsideFunction: true,
        plugins: parserPluginsFor(id),
      },
      plugins: compilerPlugin,
    })
    parentPort.postMessage({
      seq,
      result: result ? { code: result.code ?? undefined, map: sourceMap ? (result.map ?? null) : null } : null,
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
