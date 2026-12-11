import { createRequire } from 'node:module'
import path from 'node:path'
import { parentPort, workerData } from 'node:worker_threads'

const { cwd, sourceMap = false } = workerData
const requireFromApp = createRequire(path.join(cwd, 'package.json'))
const babel = requireFromApp('@babel/core')
const reactCompiler = requireFromApp('babel-plugin-react-compiler')
const compilerPlugin = babel.createConfigItemSync
  ? [babel.createConfigItemSync([reactCompiler, {}], { type: 'plugin' })]
  : [[reactCompiler, {}]]

const JSX_RE = /\.jsx(?:$|\?)/
const TS_RE = /\.ts(?:$|\?)/
const TSX_RE = /\.tsx(?:$|\?)/

function parserPluginsFor(id) {
  if (TSX_RE.test(id)) return ['typescript', 'jsx']
  if (TS_RE.test(id)) return ['typescript']
  if (JSX_RE.test(id)) return ['jsx']
  return []
}

parentPort.on('message', ({ seq, code, id }) => {
  try {
    const result = babel.transformSync(code, {
      cwd,
      filename: id,
      babelrc: false,
      configFile: false,
      compact: !sourceMap,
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
      result: result ? { code: result.code ?? undefined, map: result.map ?? null } : null,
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
