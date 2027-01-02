#!/usr/bin/env node
import { execFileSync } from 'node:child_process'
import { existsSync, mkdirSync, readdirSync, readFileSync, rmSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { pathToFileURL } from 'node:url'
import { parseArgs } from 'node:util'
import { isMain, workspaceTool } from '../../../scripts/build/frontend-common.mjs'
import { environmentDefaultsBanner } from './bundle-env.mjs'

const repoRoot = resolve(import.meta.dirname, '../../..')

// Evaluate the one identity module in a fresh process. Its CJS cache and the
// caller's environment must not carry a previous variant into this artifact.
function productIdentity(source, stamp) {
  const variant = stamp.updateMechanism === 'microsoft-store' ? 'store'
    : stamp.payload === 'bootstrap' ? '' : stamp.payload
  if (!['', 'bundled', 'light', 'store'].includes(variant)) {
    throw new Error(`Invalid desktop stamp payload: ${stamp.payload}`)
  }
  return execFileSync(process.execPath, ['-e', 'console.log(JSON.stringify(require(process.argv[1])))',
    join(source, 'apps/desktop/product-identity.cjs')], {
    env: { ...process.env, HERMES_DESKTOP_VARIANT: variant, HERMES_PAYLOAD_TAG: stamp.tag || '',
      // Commit builds stamp source='commit-build'; the display name carries
      // the short SHA (see product-identity.cjs). Tagged builds pass ''.
      HERMES_BUILD_COMMIT: stamp.source === 'commit-build' ? (stamp.commit || '') : '' },
    encoding: 'utf8',
  }).trim()
}

/** Every fixed file bundleElectronMain writes: the only outputs that bake the install stamp. */
export const electronOutputs = Object.freeze({
  main: 'electron-main.mjs',
  preload: 'electron-preload.js',
  previewGuestPreload: 'preview-guest-preload.js',
  previewPopupPreload: 'preview-popup-preload.js',
})

/** Prefix for code-split main chunks emitted alongside electron-main.mjs at dist/ depth. */
export const ELECTRON_CHUNK_PREFIX = 'electron-chunk-'

const fixedOutputNames = new Set(Object.values(electronOutputs))

/** True for any top-level file in dist/ owned by bundleElectronMain (entries, chunks, sourcemaps). */
export function isElectronOutput(name) {
  if (fixedOutputNames.has(name)) return true
  if (name.endsWith('.map') && fixedOutputNames.has(name.slice(0, -4))) return true
  return name.startsWith(ELECTRON_CHUNK_PREFIX) && (name.endsWith('.mjs') || name.endsWith('.mjs.map'))
}

/** Bundle main/preload using only the prepared workspace's compiler. */
export async function bundleElectronMain({ source, out, stamp, dev = false }) {
  source = resolve(source)
  out = resolve(out)
  const { build } = await import(pathToFileURL(workspaceTool(source, 'apps/desktop', 'esbuild')).href)
  // Defaults must run once before bundled modules resolve paths or onboarding flags.
  // Dev bundles leave the environment alone so source-tree resolution keeps working.
  const envBanner = dev
    ? ''
    : `\nif (!globalThis.__hermesBundleEnvApplied) { globalThis.__hermesBundleEnvApplied = true; ${environmentDefaultsBanner(process.env.HERMES_BUNDLE_ENV_JSON || '{}')} }`
  const define = {}
  let bakedStamp = null
  if (!dev) {
    if (!stamp) throw new Error('A prepared install stamp is required')
    const raw = readFileSync(stamp, 'utf8')
    const metadata = JSON.parse(raw)
    // The baked bytes, and the clock the caller must record: re-reading the stamp
    // after this point would report a restamp the output never saw.
    bakedStamp = metadata.builtAt ?? null
    define['process.env.HERMES_DESKTOP_IS_PACKAGED'] = JSON.stringify(true)
    define.__HERMES_INSTALL_STAMP__ = raw
    define.__HERMES_PRODUCT_IDENTITY__ = productIdentity(source, metadata)
  }
  mkdirSync(out, { recursive: true })
  if (existsSync(out)) {
    for (const name of readdirSync(out)) {
      if (name.startsWith(ELECTRON_CHUNK_PREFIX) && (name.endsWith('.mjs') || name.endsWith('.mjs.map'))) {
        rmSync(join(out, name), { force: true })
      }
    }
  }
  const callbackFonts = ['Oswald', 'Mona Sans'].map(family => {
    const file = join(source, 'apps/desktop/src/fonts', `${family.replace(' ', '')}.ttf`)
    const data = readFileSync(file).toString('base64')
    return `@font-face { font-family: "${family}"; font-weight: 100 900; src: url(data:font/ttf;base64,${data}); }`
  }).join('\n')
  define.__HERMES_CALLBACK_FONTS__ = JSON.stringify(callbackFonts)
  if (process.platform === 'win32') {
    // Node workers cannot depend on Electron's ASAR resolver. Embed each
    // self-contained entry without exposing the launch environment in source.
    const workers = {
      __HERMES_GIT_WORKER__: 'git-worker.ts',
      __HERMES_TICKET_WORKER__: 'gateway-ticket-worker.ts'
    }
    for (const [name, entry] of Object.entries(workers)) {
      const worker = await build({
        entryPoints: [join(source, 'apps/desktop/electron', entry)],
        platform: 'node',
        target: 'node20',
        format: 'cjs',
        bundle: true,
        write: false,
        minify: true
      })
      define[name] = JSON.stringify(worker.outputFiles[0].text)
    }
  }
  const common = {
    absWorkingDir: join(source, 'apps/desktop'),
    bundle: true,
    platform: 'node',
    target: 'node20',
    external: ['electron', 'node-pty', 'get-windows', 'fs'],
    minify: true,
    keepNames: true,
    sourcemap: dev ? 'linked' : false,
    sourcesContent: false,
    define,
    logLevel: 'info',
  }
  await build({
    ...common,
    // entry.ts picks the Linux ozone platform (native Wayland/WSLg) and
    // relaunches before main.ts loads; Electron reads it only from argv.
    // Code-splitting keeps entry.ts tiny and defers non-boot subsystems until invoked.
    // Chunks stay at dist/ depth (same as electron-main.mjs) so import.meta.url-relative
    // lookups (../product-identity.cjs, ../dist/native/*) resolve identically.
    entryPoints: { 'electron-main': join(source, 'apps/desktop/electron/entry.ts') },
    format: 'esm',
    splitting: true,
    outdir: out,
    chunkNames: `${ELECTRON_CHUNK_PREFIX}[name]-[hash]`,
    outExtension: { '.js': '.mjs' },
    banner: { js: "import { createRequire } from 'module'; const require = createRequire(import.meta.url);" + envBanner },
  })
  await build({
    ...common,
    entryPoints: [join(source, 'apps/desktop/electron/preload.ts')],
    format: 'cjs',
    outfile: join(out, electronOutputs.preload),
  })
  // Preview-pane <webview> guest preload; main.ts hands this path to the
  // preview webview via will-attach-webview.
  await build({
    ...common,
    entryPoints: [join(source, 'apps/desktop/electron/preview-guest-preload-entry.ts')],
    format: 'cjs',
    outfile: join(out, electronOutputs.previewGuestPreload),
  })
  // The same page's sign-in popups; preview-user-agent.ts registers it.
  await build({
    ...common,
    entryPoints: [join(source, 'apps/desktop/electron/preview-popup-preload-entry.ts')],
    format: 'cjs',
    outfile: join(out, electronOutputs.previewPopupPreload),
  })
  return { stampClock: bakedStamp }
}

if (isMain(import.meta.url)) {
  const { values } = parseArgs({ options: {
    source: { type: 'string', default: repoRoot },
    out: { type: 'string' }, stamp: { type: 'string' }, dev: { type: 'boolean' },
  } })
  await bundleElectronMain({
    ...values,
    out: values.out || join(values.source, 'apps/desktop/dist'),
    stamp: values.stamp || join(values.source, 'apps/desktop/build/install-stamp.json'),
  })
}
