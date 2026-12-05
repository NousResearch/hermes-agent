import { execFileSync } from 'node:child_process'
import { chmodSync, cpSync, existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, symlinkSync, writeFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import { tmpdir } from 'node:os'
import { delimiter, dirname, join } from 'node:path'

import { afterAll, afterEach, expect, test } from 'vitest'

import { pnpmCommand, prepareNodeDependencies } from '../scripts/build/node-deps.mjs'
import { cli, createFixture, disposeTemplate, installs, json, pinPnpm, webOnly } from './node-deps-fixture.mjs'

const roots = []
const fixture = () => createFixture(roots)

afterEach(() => {
  for (const root of roots.splice(0)) {
    rmSync(root, { force: true, recursive: true })
  }
})

afterAll(() => {
  disposeTemplate()
})

test('without a pnpm on PATH, the pnpm running the script is used', () => {
  const base = mkdtempSync(join(tmpdir(), 'pnpm-execpath-'))
  roots.push(base)
  const running = join(base, process.platform === 'win32' ? 'pnpm.exe' : 'pnpm')
  writeFileSync(running, '')

  expect(pnpmCommand({ env: { PATH: '', npm_execpath: running } })).toBe(running)
  expect(() => pnpmCommand({ env: { PATH: '', npm_execpath: join(base, 'npm-cli.js') } })).toThrow('pnpm is required on PATH')
})

test('selection fails closed on implicit, unknown or missing workspaces', () => {
  const { env, source } = fixture()
  expect(() => prepareNodeDependencies({ env, source, workspaces: [] })).toThrow(/workspace/)
  expect(() => prepareNodeDependencies({ env, source, workspaces: ['missing'] })).toThrow(/workspace/)
  expect(() => prepareNodeDependencies({ env, source, workspaces: ['.'] })).toThrow(/workspace/)
  rmSync(join(source, 'apps/desktop'), { recursive: true })
  expect(() => prepareNodeDependencies({ env, source, workspaces: ['apps/desktop'] })).toThrow(/workspace/)
  expect(existsSync(join(source, 'node_modules'))).toBe(false)
}, 30000)

test('read-only dependency preparation reuses complete receipts but refuses missing inputs', () => {
  const { env, source } = fixture()
  const options = { env, reuse: true, source, workspaces: ['web'] }
  expect(() => prepareNodeDependencies({ ...options, install: false })).toThrow(/disabled/)
  expect(existsSync(join(source, 'node_modules'))).toBe(false)
  prepareNodeDependencies(options)
  const receipt = readFileSync(join(source, 'node_modules/.hermes-node-deps'))
  prepareNodeDependencies({ ...options, install: false })
  prepareNodeDependencies(options)
  expect(installs(source)).toBe(1)
  rmSync(webOnly(source), { recursive: true })
  expect(() => prepareNodeDependencies({ ...options, install: false })).toThrow(/disabled/)
  expect(readFileSync(join(source, 'node_modules/.hermes-node-deps'))).toEqual(receipt)
  prepareNodeDependencies(options)
  rmSync(join(source, 'web/node_modules/web-only'))
  expect(() => prepareNodeDependencies({ ...options, install: false })).toThrow(/disabled/)
}, 30000)

test('reuse refuses a gutted package directory and repairs it', () => {
  const { env, source } = fixture()
  const options = { env, reuse: true, source, workspaces: ['web'] }
  prepareNodeDependencies(options)
  // #128935: an external cleanup or snapshot restore can leave the directory while stripping its contents.
  const gutted = webOnly(source)
  rmSync(gutted, { recursive: true })
  mkdirSync(gutted)
  expect(() => prepareNodeDependencies({ ...options, install: false })).toThrow(/disabled/)
  prepareNodeDependencies(options)
  expect(createRequire(join(source, 'web/package.json'))('web-only')).toBe('web-only')
}, 30000)

test('native toolchain admission rejects a changed compiler without breaking ordinary builders', () => {
  const { env, source } = fixture()
  const options = { env, reuse: true, source, workspaces: ['web'] }
  prepareNodeDependencies({ ...options, nativeToolchain: 'native-first' })
  const built = readFileSync(join(webOnly(source), 'built'), 'utf8')
  prepareNodeDependencies({ ...options, install: false })
  prepareNodeDependencies({ ...options, install: false, nativeToolchain: 'native-first' })
  expect(() => prepareNodeDependencies({ ...options, install: false, nativeToolchain: 'native-second' })).toThrow(/disabled/)
  expect(readFileSync(join(webOnly(source), 'built'), 'utf8')).toBe(built)
  execFileSync(process.execPath, cli(source, '--workspace', 'web', '--reuse', '--native-toolchain', 'native-second'), { env, stdio: 'pipe' })
  expect(readFileSync(join(webOnly(source), 'built'), 'utf8')).not.toBe(built)
  prepareNodeDependencies({ ...options, install: false, nativeToolchain: 'native-second' })
  prepareNodeDependencies({ ...options, install: false })
}, 30000)

test('one locked preparation retains the requested union without provisioning desktop', () => {
  const { env, source } = fixture()
  const lock = readFileSync(join(source, 'pnpm-lock.yaml'))
  prepareNodeDependencies({ env, source, workspaces: ['ui-tui', 'web', 'ui-tui'] })

  for (const [workspace, name] of [['ui-tui', 'tui-only'], ['web', 'web-only']]) {
    expect(createRequire(join(source, workspace, 'package.json'))(name)).toBe(name)
  }

  expect(createRequire(join(source, 'package.json'))('root-only')).toBe('root-only')
  expect(existsSync(join(source, 'apps/desktop/node_modules'))).toBe(false)
  expect(existsSync(join(source, 'apps/desktop/electron-provisioned'))).toBe(false)
  expect(readFileSync(join(source, 'pnpm-lock.yaml'))).toEqual(lock)
  execFileSync(process.execPath, cli(source, '--workspace', 'ui-tui', '--workspace', 'web'), { cwd: tmpdir(), env, stdio: 'pipe' })
  expect(createRequire(join(source, 'web/package.json'))('web-only')).toBe('web-only')
}, 30000)

test('electron: false installs Desktop without preparing its Electron binary', () => {
  const { env, source } = fixture()
  json(join(source, 'vendor/electron/package.json'), { name: 'electron', version: '1.0.0' })
  json(join(source, 'apps/desktop/package.json'), {
    devDependencies: { electron: 'file:../../vendor/electron' },
    name: 'desktop',
    version: '1.0.0'
  })
  execFileSync(pnpmCommand(), ['install', '--lockfile-only'], { cwd: source, env, stdio: 'pipe' })
  expect(() => prepareNodeDependencies({ env, source, workspaces: ['apps/desktop'] })).toThrow(/lock-pinned/)
  prepareNodeDependencies({ electron: false, env, source, workspaces: ['apps/desktop'] })
  expect(existsSync(join(source, 'apps/desktop/node_modules/electron/package.json'))).toBe(true)
}, 30000)

test('web-only selection excludes siblings and rejects stale locks without rewriting them', () => {
  const { env, source } = fixture()
  rmSync(join(source, 'apps/desktop'), { recursive: true })
  prepareNodeDependencies({ env, source, workspaces: ['web'] })
  expect(existsSync(join(source, 'ui-tui/node_modules'))).toBe(false)
  expect(existsSync(join(source, 'apps/desktop/electron-provisioned'))).toBe(false)
  const lock = readFileSync(join(source, 'pnpm-lock.yaml'))
  json(join(source, 'web/package.json'), { dependencies: { 'web-only': '9.0.0' }, name: 'web', version: '1.0.0' })
  expect(() => prepareNodeDependencies({ env, source, workspaces: ['web'] })).toThrow()
  expect(readFileSync(join(source, 'pnpm-lock.yaml'))).toEqual(lock)
}, 30000)

test('a restored completed install retains postinstall outputs only for matching inputs', () => {
  const { env, source } = fixture()
  prepareNodeDependencies({ env, reuse: true, source, workspaces: ['ui-tui', 'web'] })
  const artifact = 'node_modules/postinstall-output'
  writeFileSync(join(source, artifact), 'built')
  const restored = join(mkdtempSync(join(tmpdir(), 'restored node union-')), 'source')
  roots.push(dirname(restored))
  cpSync(source, restored, { recursive: true, verbatimSymlinks: true })
  prepareNodeDependencies({ env, reuse: true, source: restored, workspaces: ['web', 'ui-tui'] })
  expect(readFileSync(join(restored, artifact), 'utf8')).toBe('built')
  execFileSync(process.execPath, cli(restored, '--workspace', 'web', '--workspace', 'ui-tui', '--reuse'), { cwd: tmpdir(), env, stdio: 'pipe' })
  expect(readFileSync(join(restored, artifact), 'utf8')).toBe('built')
  expect(createRequire(join(restored, 'web/package.json'))('web-only')).toBe('web-only')

  prepareNodeDependencies({ env, reuse: true, source: restored, workspaces: ['web'] })
  expect(existsSync(join(restored, artifact))).toBe(false)
  expect(existsSync(join(restored, 'ui-tui/node_modules'))).toBe(false)
  writeFileSync(join(restored, artifact), 'built again')
  json(join(restored, 'web/package.json'), { dependencies: { 'web-only': '9.0.0' }, name: 'web', version: '1.0.0' })
  expect(() => prepareNodeDependencies({ env, reuse: true, source: restored, workspaces: ['web'] })).toThrow()
  cpSync(join(source, 'web/package.json'), join(restored, 'web/package.json'))
  prepareNodeDependencies({ env, reuse: true, source: restored, workspaces: ['web'] })
  expect(readFileSync(join(restored, artifact), 'utf8')).toBe('built again')
}, 30000)

test('reuse respects lifecycle configuration and repairs missing installed packages', () => {
  const { env, source } = fixture()
  const options = { env, reuse: true, source, workspaces: ['web'] }
  const marker = () => readFileSync(join(webOnly(source), 'built'), 'utf8')
  prepareNodeDependencies({ ...options, env: { ...env, pnpm_config_ignore_scripts: 'true' } })
  expect(existsSync(join(webOnly(source), 'built'))).toBe(false)
  expect(installs(source)).toBe(0)
  prepareNodeDependencies(options)
  const first = marker()
  prepareNodeDependencies(options)
  expect(marker()).toBe(first)
  rmSync(webOnly(source), { recursive: true })
  prepareNodeDependencies(options)
  const repaired = marker()
  expect(repaired).not.toBe(first)
  expect(createRequire(join(source, 'web/package.json'))('web-only')).toBe('web-only')
  prepareNodeDependencies({ ...options, reuse: false })
  expect(marker()).not.toBe(repaired)
}, 30000)

test('pnpm configuration name casing does not invalidate a completed install', () => {
  const fixtureEnv = fixture()
  const { source } = fixtureEnv
  const env = Object.fromEntries(Object.entries(fixtureEnv.env).filter(([key]) => key.toLowerCase() !== 'pnpm_config_child_concurrency'))
  const options = { reuse: true, source, workspaces: ['web'] }
  prepareNodeDependencies({ ...options, env: { ...env, pnpm_config_child_concurrency: '2' } })
  prepareNodeDependencies({ ...options, env: { ...env, PNPM_CONFIG_CHILD_CONCURRENCY: '2' } })
  expect(installs(source)).toBe(1)
  prepareNodeDependencies({ ...options, env: { ...env, PNPM_CONFIG_CHILD_CONCURRENCY: '3' } })
  expect(installs(source)).toBe(2)
}, 30000)

test('the download retry policy does not invalidate a completed install', () => {
  const { env, source } = fixture()
  const options = { reuse: true, source, workspaces: ['web'] }
  prepareNodeDependencies({ ...options, env })
  prepareNodeDependencies({ ...options, env: { ...env, pnpm_config_fetch_retries: '1' }, install: false })
  expect(installs(source)).toBe(1)
}, 30000)

test('the receipt is keyed on the lockfile and the workspace settings', () => {
  const { env, source } = fixture()
  const options = { env, reuse: true, source, workspaces: ['web'] }
  prepareNodeDependencies(options)
  writeFileSync(join(source, 'pnpm-workspace.yaml'), `${readFileSync(join(source, 'pnpm-workspace.yaml'), 'utf8')}childConcurrency: 2\n`)
  expect(() => prepareNodeDependencies({ ...options, install: false })).toThrow(/disabled/)
  prepareNodeDependencies(options)
  prepareNodeDependencies({ ...options, install: false })
  writeFileSync(join(source, 'pnpm-lock.yaml'), `${readFileSync(join(source, 'pnpm-lock.yaml'), 'utf8')}\n`)
  expect(() => prepareNodeDependencies({ ...options, install: false })).toThrow(/disabled/)
  prepareNodeDependencies(options)
  expect(installs(source)).toBe(3)
}, 30000)

test('an npm-installed tree is removed before the first pnpm install', () => {
  const { env, source } = fixture()
  json(join(source, 'node_modules/.package-lock.json'), { packages: {} })
  json(join(source, 'node_modules/web-only/package.json'), { name: 'web-only', version: '0.9.0' })
  json(join(source, 'web/node_modules/npm-only/package.json'), { name: 'npm-only', version: '1.0.0' })
  prepareNodeDependencies({ env, source, workspaces: ['web'] })
  expect(readdirSync(join(source, 'node_modules')).filter(name => name.startsWith('.ignored'))).toEqual([])
  expect(readdirSync(join(source, 'web/node_modules')).filter(name => name.startsWith('.ignored'))).toEqual([])
  expect(existsSync(join(source, 'node_modules/.package-lock.json'))).toBe(false)
  expect(existsSync(join(source, 'web/node_modules/npm-only'))).toBe(false)
  expect(createRequire(join(source, 'web/package.json'))('web-only')).toBe('web-only')
}, 30000)

// #150031: an update onto a new lockfile while the registry is unreachable must keep the previous install.
test('a failed install restores the previously installed trees', () => {
  const { env, source } = fixture()
  const options = { env, reuse: true, source, workspaces: ['ui-tui', 'web'] }
  prepareNodeDependencies(options)
  const receipt = readFileSync(join(source, 'node_modules/.hermes-node-deps'))
  const lock = readFileSync(join(source, 'pnpm-lock.yaml'), 'utf8')
  const manifest = readFileSync(join(source, 'web/package.json'))
  json(join(source, 'web/package.json'), {
    dependencies: { picocolors: '1.1.1', 'web-only': 'file:../vendor/web-only-1.0.0.tgz' },
    name: 'web',
    version: '1.0.0'
  })
  writeFileSync(
    join(source, 'pnpm-lock.yaml'),
    lock
      .replace('  web:\n    dependencies:\n', '  web:\n    dependencies:\n      picocolors:\n        specifier: 1.1.1\n        version: 1.1.1\n')
      .replace('packages:\n\n', 'packages:\n\n  picocolors@1.1.1:\n    resolution: {integrity: sha512-xceH2snhtb5M9liqDsmEw56le376mTZkEX/jEb/RxNFyegNul7eNslCXP9FDj/Lcu0X8KEyMceP2ntpaHrDEVA==}\n\n')
      .replace('snapshots:\n\n', 'snapshots:\n\n  picocolors@1.1.1: {}\n\n')
  )
  const dead = {
    ...env,
    pnpm_config_fetch_retries: '0',
    pnpm_config_offline: 'false',
    pnpm_config_registry: 'http://127.0.0.1:9/',
    pnpm_config_store_dir: join(dirname(source), 'empty-store')
  }
  expect(() => execFileSync(process.execPath, cli(source, '--workspace', 'ui-tui', '--workspace', 'web', '--reuse'), { env: dead, stdio: 'pipe' })).toThrow(/ERR_PNPM_TARBALL_FETCH/)

  for (const [workspace, name] of [['ui-tui', 'tui-only'], ['web', 'web-only']]) {
    expect(createRequire(join(source, workspace, 'package.json'))(name)).toBe(name)
  }

  expect(createRequire(join(source, 'package.json'))('root-only')).toBe('root-only')
  expect(readFileSync(join(source, 'node_modules/.hermes-node-deps'))).toEqual(receipt)
  expect(() => prepareNodeDependencies({ ...options, env: dead, install: false })).toThrow(/disabled/)
  expect(existsSync(join(source, '.cache/node-deps-previous'))).toBe(false)
  writeFileSync(join(source, 'pnpm-lock.yaml'), lock)
  writeFileSync(join(source, 'web/package.json'), manifest)
  prepareNodeDependencies({ ...options, install: false })
  expect(installs(source)).toBe(1)
}, 30000)

// #123933: manifest beside resolved executable avoids spawning pnpm --version when Job Objects fail.
function fakePnpm({ manifest }) {
  const fake = mkdtempSync(join(tmpdir(), 'pnpm layout with spaces-'))
  roots.push(fake)
  const spawned = join(fake, 'spawned')
  mkdirSync(join(fake, 'real'))
  mkdirSync(join(fake, 'bin'))
  const executable = join(fake, 'real/pnpm')
  const arm = ({ probeExit }) => {
    writeFileSync(
      executable,
      [
        '#!/bin/sh',
        `printf '%s\\n' "$1" >> '${spawned}'`,
        `if [ "$1" = --version ]; then echo 12.0.0; exit ${probeExit}; fi`,
        `exec '${pnpmCommand()}' "$@"`,
        ''
      ].join('\n')
    )
    chmodSync(executable, 0o755)
  }
  const writeManifest = version => json(join(fake, 'real/package.json'), { name: 'pnpm', version })

  if (manifest) {
    writeManifest(manifest)
  }

  arm({ probeExit: manifest ? 3 : 0 })
  symlinkSync(executable, join(fake, 'bin/pnpm'))

  return { arm, path: join(fake, 'bin'), spawned, writeManifest }
}

test.skipIf(process.platform === 'win32')('the pnpm version reads from the manifest beside the resolved executable without a child spawn', () => {
  const { env, source } = fixture()
  pinPnpm(source, '12.0.0')
  const pnpm = fakePnpm({ manifest: '12.0.0' })
  const options = { env: { ...env, PATH: `${pnpm.path}${delimiter}${env.PATH}` }, reuse: true, source, workspaces: ['web'] }
  prepareNodeDependencies(options)
  prepareNodeDependencies(options)
  expect(readFileSync(pnpm.spawned, 'utf8')).toBe('install\n')
}, 30000)

test.skipIf(process.platform === 'win32')('a pnpm layout without a readable manifest falls back to the child version probe', () => {
  const { env, source } = fixture()
  pinPnpm(source, '12.0.0')
  const pnpm = fakePnpm({ manifest: null })
  prepareNodeDependencies({ env: { ...env, PATH: `${pnpm.path}${delimiter}${env.PATH}` }, reuse: true, source, workspaces: ['web'] })
  expect(readFileSync(pnpm.spawned, 'utf8')).toBe('--version\ninstall\n')
}, 30000)

test.skipIf(process.platform === 'win32')('a receipt keyed by the probed version reuses under the manifest version, even when the probe fails', () => {
  const { env, source } = fixture()
  pinPnpm(source, '12.0.0')
  const pnpm = fakePnpm({ manifest: null })
  const options = { env: { ...env, PATH: `${pnpm.path}${delimiter}${env.PATH}` }, reuse: true, source, workspaces: ['web'] }
  prepareNodeDependencies(options)
  expect(readFileSync(pnpm.spawned, 'utf8')).toBe('--version\ninstall\n')
  pnpm.writeManifest('12.0.0')
  pnpm.arm({ probeExit: 1 })
  prepareNodeDependencies({ ...options, install: false })
  expect(readFileSync(pnpm.spawned, 'utf8')).toBe('--version\ninstall\n')
  pinPnpm(source, '12.0.1')
  pnpm.writeManifest('12.0.1')
  expect(() => prepareNodeDependencies({ ...options, install: false })).toThrow(/disabled/)
}, 30000)

test.skipIf(process.platform === 'win32')('a pnpm other than the pm/lock.json pin is refused before anything is installed', () => {
  const { env, source } = fixture()
  pinPnpm(source, '12.0.1')
  const pnpm = fakePnpm({ manifest: '12.0.0' })
  const options = { env: { ...env, PATH: `${pnpm.path}${delimiter}${env.PATH}` }, reuse: true, source, workspaces: ['web'] }
  expect(() => prepareNodeDependencies(options)).toThrow(/pnpm 12\.0\.1 is required \(pm\/lock\.json\).*found 12\.0\.0/)
  expect(existsSync(pnpm.spawned)).toBe(false)
  pnpm.writeManifest('12.0.1')
  prepareNodeDependencies(options)
  expect(readFileSync(pnpm.spawned, 'utf8')).toBe('install\n')
  pinPnpm(source, '12.0.2')
  expect(() => prepareNodeDependencies(options)).toThrow(/pnpm 12\.0\.2 is required \(pm\/lock\.json\)/)
}, 30000)

test.skipIf(process.platform === 'win32')('a source without a pm/lock.json pnpm pin is refused with the reason, before anything is installed', () => {
  const { env, source } = fixture()
  const pnpm = fakePnpm({ manifest: '12.0.0' })
  const options = { env: { ...env, PATH: `${pnpm.path}${delimiter}${env.PATH}` }, source, workspaces: ['web'] }
  json(join(source, 'pm/lock.json'), { packages: {}, schema: 1 })
  expect(() => prepareNodeDependencies(options)).toThrow(/pm\/lock\.json pins no pnpm/)
  rmSync(join(source, 'pm/lock.json'))
  expect(() => prepareNodeDependencies(options)).toThrow(/cannot read the pnpm pin from .*pm\/lock\.json: ENOENT/)
  expect(existsSync(pnpm.spawned)).toBe(false)
}, 30000)
