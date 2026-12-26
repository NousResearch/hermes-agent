import { createRequire, enableCompileCache, flushCompileCache } from 'node:module'
import path from 'node:path'
import { parentPort, workerData } from 'node:worker_threads'

// Mirrors `@rolldown/plugin-babel`'s per-extension parserOpts so worker and lazy
// in-process compilation produce byte-identical output to `@rolldown/plugin-babel`.
function parserPluginsFor(id) {
  const clean = id.split('?')[0]
  if (clean.endsWith('.tsx')) return ['typescript', 'jsx']
  if (clean.endsWith('.ts')) return ['typescript']
  if (clean.endsWith('.jsx')) return ['jsx']
  return []
}

function toBabelError(err) {
  const wrapped = new Error(`[BabelError] ${err?.message ?? String(err)}`)
  Object.assign(wrapped, {
    loc: err?.loc,
    pos: err?.pos,
    code: err?.code,
    reasonCode: err?.reasonCode,
    isBabelError: true,
    ...(err?.code || err?.reasonCode ? { pluginCode: `${err.code}:${err.reasonCode}` } : {}),
  })
  return wrapped
}

/**
 * Create a reusable synchronous Babel + React Compiler runner bound to `cwd`.
 * Shared between worker threads and the main-thread lazy in-process fallback so
 * both paths execute identical parser and plugin options.
 */
export function createBabelCompiler({ cwd, sourceMap = false, compilerOptions = {} }) {
  const requireFromWorkspace = createRequire(path.join(cwd, 'package.json'))
  const babel = requireFromWorkspace('@babel/core')
  const reactCompiler = requireFromWorkspace('babel-plugin-react-compiler')
  if (typeof babel?.transformSync !== 'function') {
    throw new Error('Resolved @babel/core is missing transformSync')
  }

  const compilerPlugin = babel.createConfigItemSync
    ? [babel.createConfigItemSync([reactCompiler, compilerOptions], { type: 'plugin' })]
    : [[reactCompiler, compilerOptions]]

  return function compileSource(code, id) {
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
      return result ? { code: result.code ?? undefined, map: sourceMap ? (result.map ?? null) : null } : null
    } catch (err) {
      throw toBabelError(err)
    }
  }
}

if (parentPort && workerData?.reactCompilerWorker) {
  enableCompileCache?.()
  const compileSource = createBabelCompiler(workerData)
  let flushedCompileCache = false
  parentPort.on('message', ({ seq, code, id }) => {
    try {
      parentPort.postMessage({ seq, result: compileSource(code, id) })
      if (!flushedCompileCache) {
        flushedCompileCache = true
        flushCompileCache?.()
      }
    } catch (err) {
      parentPort.postMessage({
        seq,
        error: {
          message: err?.message?.replace(/^\[BabelError\]\s*/, '') ?? String(err),
          loc: err?.loc,
          pos: err?.pos,
          code: err?.code,
          reasonCode: err?.reasonCode,
        },
      })
    }
  })
}
