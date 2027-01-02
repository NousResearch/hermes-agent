import { execFileSync } from 'node:child_process'
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { pathToFileURL } from 'node:url'

import { afterAll, beforeAll, expect, test } from 'vitest'

import { bundleElectronMain, electronOutputs } from './bundle-electron-main.mjs'

const repo = resolve(import.meta.dirname, '../../..')
let root
let bundle
let preload

// The platform the entry picked, and the marker that lets a restart pick again.
const selected = platform => [`--ozone-platform=${platform}`, `--hermes-selected-ozone=${platform}`]

// Run the shipped electron-main.mjs under plain Node as if on Linux. The entry
// relaunches through process.execPath; the preload (inherited through
// NODE_OPTIONS) makes that child print its argv instead of starting the app.
beforeAll(async () => {
  root = mkdtempSync(join(tmpdir(), 'hermes-electron-entry-'))
  await bundleElectronMain({ source: repo, out: join(root, 'dist'), dev: true })
  bundle = join(root, 'dist/electron-main.mjs')
  preload = join(root, 'preload.mjs')
  // product-identity.ts loads ../product-identity.cjs relative to import.meta.url, which requires dist/ depth.
  writeFileSync(
    join(root, 'product-identity.cjs'),
    'module.exports = { appId: "com.nousresearch.hermes", appNamePascal: "Hermes", artifactNamePascal: "Hermes", displayName: "Hermes", token: null }\n'
  )
  writeFileSync(
    preload,
    `
    import { existsSync, readdirSync, readFileSync } from 'node:fs'
    import { registerHooks } from 'node:module'
    import { dirname, join } from 'node:path'
    Object.defineProperty(process, 'platform', { value: 'linux' })
    if (process.env.HERMES_TEST_LAUNCHED) {
      const { HERMES_DESKTOP_OZONE_HINT: resolved, ELECTRON_OZONE_PLATFORM_HINT: hint } = process.env
      const inherited = resolved || hint ? { inherited: { hint, resolved } } : {}
      console.log(JSON.stringify({ relaunched: process.argv.slice(2), ...inherited }))
      process.exit(0)
    }
    process.env.HERMES_TEST_LAUNCHED = '1'
    // Externals the bundle leaves to Electron's node_modules. Stub each with
    // every name the bundle (and its split chunks) imports from it. Plain Node never becomes ready.
    const distDir = dirname(${JSON.stringify(bundle)})
    const bundleFiles = [${JSON.stringify(bundle)}, ...readdirSync(distDir)
      .filter(name => name.startsWith('electron-chunk-') && name.endsWith('.mjs'))
      .map(name => join(distDir, name))]
    const bundled = bundleFiles.map(file => readFileSync(file, 'utf8')).join('\\n')
    const stub = specifier => {
      const names = new Set(specifier === 'electron' ? ['app'] : [])
      for (const [, list, from] of bundled.matchAll(/import\\s*\\{([^}]*)\\}\\s*from\\s*"([^"]+)"/g)) {
        if (from !== specifier) continue
        for (const name of list.split(',')) names.add(name.trim().split(/\\s+as\\s+/)[0])
      }
      names.delete('')
      return [...names].map(name => name === 'app'
        ? 'export const app = { exit: code => { if (process.env.HERMES_TEST_PRINT_MAIN_REACHED) console.log(JSON.stringify({ reachedMain: true, code })); process.exit(code) }, getPath: () => process.env.HERMES_HOME || "/tmp", setPath: () => {}, setName: () => {}, requestSingleInstanceLock: () => false, whenReady: () => new Promise(() => {}) }'
        : 'export const ' + name + ' = {}').join('\\n') + '\\nexport default {}'
    }
    const externals = new Set(['electron', 'node-pty', 'get-windows'])
    registerHooks({
      resolve: (specifier, context, next) => externals.has(specifier)
        ? { url: 'hermes-stub:' + specifier, shortCircuit: true } : next(specifier, context),
      load: (url, context, next) => url.startsWith('hermes-stub:')
        ? { format: 'module', source: stub(url.slice('hermes-stub:'.length)), shortCircuit: true } : next(url, context),
    })
    `
  )
}, 120_000)

afterAll(() => rmSync(root, { recursive: true, force: true }))

function launch(env, config, extraEnv = {}, args = ['.']) {
  const home = mkdtempSync(join(root, 'home-'))

  if (config) {
    mkdirSync(home, { recursive: true })
    writeFileSync(join(home, 'config.yaml'), config)
  }

  // The preloaded Linux resolver expects POSIX paths. On Windows this
  // fixture and its cwd share a drive, and os.homedir() uses USERPROFILE.
  const homes = { HERMES_HOME: home, ...extraEnv }
  if (process.platform === 'win32') {
    homes.HERMES_HOME = homes.HERMES_HOME.replace(/^[a-z]:/i, '').replaceAll('\\', '/')
    homes.USERPROFILE = homes.HOME || home
  }

  const out = execFileSync(process.execPath, [bundle, ...args], {
    cwd: root,
    encoding: 'utf8',
    env: {
      PATH: process.env.PATH,
      NODE_OPTIONS: `--import=${pathToFileURL(preload).href}`,
      ...env,
      ...homes
    }
  })

  return JSON.parse(out.trim().split('\n').at(-1))
}

test('the bundled entry relaunches native Wayland sessions with the wayland ozone platform', () => {
  expect(launch({ XDG_SESSION_TYPE: 'wayland', WAYLAND_DISPLAY: 'wayland-0', DISPLAY: ':0' })).toEqual({
    relaunched: ['.', ...selected('wayland')]
  })
})

test('the bundled entry lets desktop.electron_flags choose the ozone platform', () => {
  const config = 'desktop:\n  electron_flags:\n    - --ozone-platform=x11\n'

  expect(launch({ XDG_SESSION_TYPE: 'wayland', WAYLAND_DISPLAY: 'wayland-0', DISPLAY: ':0' }, config)).toEqual({
    relaunched: ['.', ...selected('x11')]
  })
})

// The bundled entry must read config.yaml from the same home main.ts does
// (resolveDesktopHermesHome), or desktop.electron_flags set for the real
// profile silently never reaches the relaunch. The two cases below are the
// ones the inline resolution in configuredElectronFlags() got wrong: the
// data-dir suffix channel installs rely on, and multiplexed profiles/ homes.
test('the bundled entry reads desktop.electron_flags through a suffixed home', () => {
  const config = 'desktop:\n  electron_flags:\n    - --ozone-platform=x11\n'
  const home = mkdtempSync(join(root, 'suffixed-home-'))
  mkdirSync(join(home, '.hermes-canary'), { recursive: true })
  writeFileSync(join(home, '.hermes-canary', 'config.yaml'), config)

  expect(
    launch({ XDG_SESSION_TYPE: 'wayland', WAYLAND_DISPLAY: 'wayland-0', DISPLAY: ':0' }, undefined, {
      HERMES_DATA_DIR_SUFFIX: '-canary',
      HERMES_HOME: '',
      HOME: home
    })
  ).toEqual({ relaunched: ['.', ...selected('x11')] })
})

test('the bundled entry reads desktop.electron_flags from the parent of a profiles/-rooted HERMES_HOME', () => {
  const config = 'desktop:\n  electron_flags:\n    - --ozone-platform=x11\n'
  const home = mkdtempSync(join(root, 'profiles-home-'))
  mkdirSync(home, { recursive: true })
  writeFileSync(join(home, 'config.yaml'), config)

  expect(
    launch({ XDG_SESSION_TYPE: 'wayland', WAYLAND_DISPLAY: 'wayland-0', DISPLAY: ':0' }, undefined, {
      HERMES_HOME: join(home, 'profiles', 'alpha')
    })
  ).toEqual({ relaunched: ['.', ...selected('x11')] })
})

const session = { XDG_SESSION_TYPE: 'wayland', WAYLAND_DISPLAY: 'wayland-0', DISPLAY: ':0' }
const ozone = result => result.relaunched?.find(arg => arg.startsWith('--ozone-platform='))?.split('=')[1]
// What `hermes desktop` hands over for the setting it resolved (_desktop_launch_env).
const fromCli = hint => ({ ELECTRON_OZONE_PLATFORM_HINT: hint, HERMES_DESKTOP_OZONE_HINT: hint })
const hintConfig = hint => `desktop:\n  ozone_platform_hint: ${hint}\n`

test.each([
  // [case, root, managed, the active profile's hint, environment, platform]
  ['the root setting', 'x11', undefined, undefined, {}, 'x11'],
  ['a managed setting over the user', 'x11', 'wayland', undefined, {}, 'wayland'],
  ['a managed X11 over the user', 'wayland', 'x11', undefined, {}, 'x11'],
  ['a managed auto over the user', 'x11', 'auto', undefined, {}, 'wayland'],
  ['the active profile over the root', 'x11', undefined, 'auto', {}, 'wayland'],
  ['an auto `hermes desktop` resolved', 'x11', undefined, undefined, fromCli('auto'), 'wayland'],
  ["the user's own variable", 'wayland', 'wayland', undefined, { ELECTRON_OZONE_PLATFORM_HINT: 'x11' }, 'x11']
])('the bundled entry follows %s', (_case, user, managed, profile, env, platform) => {
  const home = mkdtempSync(join(root, 'hint-home-'))
  const write = (dir, hint) => {
    mkdirSync(join(home, dir), { recursive: true })
    writeFileSync(join(home, dir, 'config.yaml'), hintConfig(hint))
  }
  write('.', user)
  if (managed) write('managed', managed)
  if (profile) {
    write('profiles/work', profile)
    writeFileSync(join(home, 'active_profile'), 'work\n')
  }

  // A machine-wide /etc/hermes must not reach the test: name a folder that has no config.
  const scope = { HERMES_HOME: home, HERMES_MANAGED_DIR: join(home, 'managed') }
  expect(ozone(launch(session, undefined, { ...scope, ...env }))).toBe(platform)
})

// Root and CLI choice stay on X11 or Wayland as given; `work` holds the setting under test.
test.each([
  // [case, root hint, work's hint, saved desktop profile, CLI's choice, arguments, environment, platform]
  ['--profile', 'auto', 'x11', undefined, undefined, ['--profile', 'work'], {}, 'x11'],
  ['--profile over the saved one', 'x11', 'auto', 'default', undefined, ['--profile=work'], {}, 'wayland'],
  ['the saved desktop profile', 'auto', 'x11', 'work', undefined, [], {}, 'x11'],
  ["the saved desktop profile over the CLI's choice", 'x11', 'auto', 'default', 'work', [], {}, 'x11'],
  ["the CLI's choice while Desktop saved none", 'auto', 'x11', undefined, 'work', [], {}, 'x11'],
  ['default when the saved profile is gone', 'x11', 'auto', 'gone', undefined, [], {}, 'x11'],
  ["the saved desktop profile over the hint `hermes desktop` read", 'auto', 'x11', 'work', undefined, [], fromCli('auto'), 'x11']
])('the hint comes from %s', (_case, user, work, saved, cli, args, env, platform) => {
  const home = mkdtempSync(join(root, 'launch-home-'))
  const userData = join(home, 'user-data')
  mkdirSync(join(home, 'profiles', 'work'), { recursive: true })
  mkdirSync(userData)
  writeFileSync(join(home, 'config.yaml'), hintConfig(user))
  writeFileSync(join(home, 'profiles', 'work', 'config.yaml'), hintConfig(work))
  if (saved) writeFileSync(join(userData, 'active-profile.json'), JSON.stringify({ profile: saved }))
  if (cli) writeFileSync(join(home, 'active_profile'), cli)

  const scope = { HERMES_DESKTOP_USER_DATA_DIR: userData, HERMES_HOME: home, HERMES_MANAGED_DIR: join(home, 'managed') }
  expect(ozone(launch(session, undefined, { ...scope, ...env }, ['.', ...args]))).toBe(platform)
})

// Restart Hermes, an update and a swapped bundle all start the app again with the arguments of the running one.
test.each([
  ['x11', 'auto', 'wayland'],
  ['auto', 'x11', 'x11']
])('a restart after changing the setting from %s to %s opens on %s', (before, after, platform) => {
  const first = launch(session, hintConfig(before), fromCli(before))
  const { hint = '', resolved = '' } = first.inherited ?? {}
  const inherited = { ELECTRON_OZONE_PLATFORM_HINT: hint, HERMES_DESKTOP_OZONE_HINT: resolved }
  const kept = Object.fromEntries(Object.entries(inherited).filter(([, value]) => value))
  const reached = { HERMES_TEST_PRINT_MAIN_REACHED: '1' }

  expect(ozone(launch(session, hintConfig(after), kept, first.relaunched))).toBe(platform)
  // Nothing changed: straight into the app, no second process.
  expect(launch(session, hintConfig(before), { ...kept, ...reached }, first.relaunched)).toMatchObject({ reachedMain: true })
})

test('a restart keeps the platform the user passed', () => {
  const args = ['.', '--ozone-platform=wayland']
  expect(launch(session, hintConfig('x11'), { HERMES_TEST_PRINT_MAIN_REACHED: '1' }, args)).toMatchObject({ reachedMain: true })
})

test('the bundled entry splits main/lazy chunks at dist/ depth, emits compact dev sourcemaps, and reaches main in --dev', () => {
  const distDir = join(root, 'dist')
  expect(statSync(bundle).size).toBeLessThan(64 * 1024)
  const chunkFiles = readdirSync(distDir).filter(name => name.startsWith('electron-chunk-') && name.endsWith('.mjs'))
  expect(chunkFiles.length).toBeGreaterThan(1)
  const mapPath = `${bundle}.map`
  expect(existsSync(mapPath)).toBe(true)
  const map = JSON.parse(readFileSync(mapPath, 'utf8'))
  expect(map.sourcesContent).toBeUndefined()
  expect(map.sources.some(src => src.endsWith('electron/entry.ts'))).toBe(true)

  // Dev launch past entry.ts into the split main chunk.
  expect(launch({}, undefined, { HERMES_TEST_PRINT_MAIN_REACHED: '1' })).toEqual({ reachedMain: true, code: 0 })
})

// Every window loads these preloads with `sandbox: true`. A sandboxed preload's `require` resolves
// only electron, events, timers and url: anything else (a node builtin such as fs or path, or a
// package left external) throws before contextBridge runs, and the app boots into "Desktop IPC
// bridge is unavailable" with nothing on screen saying why.
test('the bundled preloads require only modules a sandboxed preload can load', () => {
  const sandboxed = new Set(['electron', 'events', 'timers', 'url'])

  for (const name of [electronOutputs.preload, electronOutputs.previewGuestPreload]) {
    const text = readFileSync(join(root, 'dist', name), 'utf8')
    const required = [...text.matchAll(/\brequire\(\s*(["'`])([^"'`]+)\1\s*\)/g)].map(match => match[2])

    expect(required, `${name} reaches the bridge through electron`).toContain('electron')
    expect(required.filter(module => !sandboxed.has(module)), name).toEqual([])
    expect(/\brequire\(\s*[^"'`\s)]/.test(text), `${name} has a computed require`).toBe(false)
  }
})
