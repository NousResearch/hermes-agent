#!/usr/bin/env node
import { execFileSync } from 'node:child_process'
import { cpSync, existsSync, readdirSync } from 'node:fs'
import { enableCompileCache } from 'node:module'
import { dirname, join, relative, resolve, sep } from 'node:path'
import { pathToFileURL } from 'node:url'
import { bundleElectronMain, isElectronOutput } from '../../apps/desktop/scripts/bundle-electron-main.mjs'
import { checkDistBuilt } from '../../apps/desktop/scripts/assert-dist-built.mjs'
import { classifyNativeBinary } from '../../apps/desktop/scripts/stage-native-deps.mjs'
import { copyNativeTree } from '../../apps/desktop/scripts/prepared-native-deps.mjs'
import { frontendArgs, isInside, isMain, productOutput, withProduct, workspaceTool } from './frontend-common.mjs'
import { recordProduct, buildInputs, rendererCurrent } from './freshness.mjs'
import { COMPILER_CACHE_ROOT_PLUGIN } from './react-compiler-cache.mjs'
import { resolveSourceTsrs, typecheckWithTsrs } from './run-tsrs.mjs'

function validateNativeTree(nativeDeps, platform) {
  const pty = join(nativeDeps, 'node-pty')
  if (!existsSync(join(pty, 'package.json'))) throw new Error(`Missing prepared node-pty: ${pty}`)
  const bindings = readdirSync(pty, { recursive: true }).filter(name => name.endsWith('.node'))
  if (!bindings.length) throw new Error(`Prepared node-pty has no native binding: ${pty}`)
  for (const binding of bindings) {
    if (classifyNativeBinary(join(pty, binding)) !== platform) {
      throw new Error(`Prepared node-pty binding does not match ${platform}: ${binding}`)
    }
  }
  // get-windows is optional only on win32, where stage-native-deps leaves it out when an in-place
  // update half-extracted it (#90829) and the app ships without read_window_below. A darwin tree
  // without its macOS helper, or any other tree without the package, is incomplete.
  const getWindows = join(nativeDeps, 'get-windows')
  if (platform === 'darwin' && !existsSync(join(getWindows, 'main'))) {
    throw new Error('Prepared get-windows is missing its macOS helper')
  }
  if (platform !== 'win32' && !existsSync(join(getWindows, 'lib', 'windows.js'))) {
    throw new Error(`Missing prepared get-windows: ${getWindows}`)
  }
}

// Only main/preload bake the install stamp (bundleElectronMain); the renderer is a function of
// the source tree, icons and native inputs alone. A new commit with no desktop change therefore
// leaves the published renderer valid: reuse it when the receipt proves those inputs and the
// output bytes are unchanged, and rebuild only what carries the stamp. The native trees are
// recopied from nativeDeps below either way.
const notReusedDirs = new Set(['node_modules', 'native'])
const isReusedRendererEntry = name => !notReusedDirs.has(name) && !isElectronOutput(name)

/** Pure desktop compilation. out is the dist directory, not the source app. */
export async function buildDesktop({ source, out, icons, stamp, nativeDeps, typecheck = false, platform = process.platform }) {
  if (!icons || !stamp || !nativeDeps) throw new Error('icons, stamp and nativeDeps are required prepared inputs')
  const app = 'apps/desktop'
  ;({ source, out } = productOutput(source, out, [
    // Source children can be symlinks outside the checkout. Protect their
    // canonical paths, but leave generated dist/build trees to productOutput.
    ...readdirSync(join(resolve(source), app)).filter(name => !['dist', 'build'].includes(name)).map(name => `${app}/${name}`),
    `${app}/scripts`, 'scripts/build', 'package.json', 'pnpm-lock.yaml', 'pnpm-workspace.yaml',
    'apps/shared', 'apps/docs/public/img/catalog', 'node_modules',
    ...[join(resolve(icons), app, 'public'), stamp, nativeDeps].map(input => relative(resolve(source), resolve(input))),
  ]))
  const publicIcons = join(resolve(icons), app, 'public')
  if (!existsSync(join(publicIcons, 'apple-touch-icon.png'))) throw new Error(`Missing desktop icon: ${join(publicIcons, 'apple-touch-icon.png')}`)
  validateNativeTree(resolve(nativeDeps), platform)
  const inputs = buildInputs(source, 'desktop', { icons: publicIcons, stamp, nativeDeps })
  // A typechecked build must run the check: a reused renderer never passed through tsc here.
  const reuse = !typecheck && rendererCurrent(out, inputs)
  await withProduct(out, async (product, scratch) => {
    if (reuse) {
      cpSync(out, product, { recursive: true, filter: file => isReusedRendererEntry(relative(out, file).split(sep)[0]) })
    } else await compileRenderer(product, scratch)
    // The receipt must carry the clock this output BAKED, not whatever the live
    // stamp says by now: electron-builder copies that live file into the bundle
    // after the receipt is written, and productCurrent must be able to tell that
    // the two disagree (#123308).
    const { stampClock } = await bundleElectronMain({ source, out: product, stamp })
    copyNativeTree({ nativeDeps, out: join(product, 'node_modules') })
    const result = checkDistBuilt(product)
    if (!result.ok) throw new Error(result.error)
    recordProduct({ source, product: 'desktop', out: product, inputs, stampClock })
  }, { source })
  return { out, reusedRenderer: reuse }

  async function compileRenderer(product, scratch) {
    enableCompileCache?.()
    const publicDir = join(scratch, 'public')
    const sourcePublic = join(source, app, 'public')
    if (existsSync(sourcePublic)) cpSync(sourcePublic, publicDir, { recursive: true })
    cpSync(publicIcons, publicDir, { recursive: true })
    const inTree = isInside(source, out)
    if (typecheck) {
      const appRoot = join(source, app)
      const tsrsBin = resolveSourceTsrs(source, appRoot)
      const tsBuildInfoDir = inTree ? join(source, '.cache/hermes-tsbuildinfo') : scratch
      if (!tsrsBin || !typecheckWithTsrs(tsrsBin, appRoot, tsBuildInfoDir)) {
        const ts = workspaceTool(source, app, 'typescript')
        execFileSync(process.execPath, [join(dirname(ts), 'tsc.js'), '-p', join(appRoot, 'tsconfig.json'),
          '--noEmit', '--incremental', '--tsBuildInfoFile', join(scratch, 'renderer.tsbuildinfo')], { cwd: appRoot, stdio: 'inherit' })
      }
    }
    const { build } = await import(pathToFileURL(workspaceTool(source, app, 'vite')).href)
    // Only persist the compiler cache inside `source` when publishing into `source`;
    // out-of-tree builds (release staging, isolated tests) treat `source` as read-only.
    const compilerCacheRoot = inTree
      ? join(source, '.cache/hermes-react-compiler')
      : null
    await build({
      root: join(source, app),
      configLoader: 'runner',
      publicDir,
      cacheDir: join(scratch, 'vite-cache'),
      plugins: [{ name: COMPILER_CACHE_ROOT_PLUGIN, api: { cacheRoot: compilerCacheRoot } }],
      build: { outDir: product, emptyOutDir: true, reportCompressedSize: false },
    })
  }
}

if (isMain(import.meta.url)) {
  const args = frontendArgs(process.argv.slice(2), {
    icons: { type: 'string' }, stamp: { type: 'string' }, 'native-deps': { type: 'string' },
    typecheck: { type: 'boolean' }, platform: { type: 'string' },
  })
  await buildDesktop({ ...args, nativeDeps: args['native-deps'] })
}
