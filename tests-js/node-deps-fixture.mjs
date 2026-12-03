import { execFileSync } from 'node:child_process'
import { cpSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import { tmpdir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

import { pnpmCommand } from '../scripts/build/node-deps.mjs'

export const repo = resolve(dirname(fileURLToPath(import.meta.url)), '..')

export function json(path, value) {
  mkdirSync(dirname(path), { recursive: true })
  writeFileSync(path, JSON.stringify(value))
}

export function vendor(source, name, scripts) {
  json(join(source, 'vendor', name, 'package.json'), { name, version: '1.0.0', main: 'index.cjs', scripts })
  writeFileSync(join(source, 'vendor', name, 'index.cjs'), `module.exports = '${name}'`)
}

export function pinPnpm(source, version) {
  json(join(source, 'pm/lock.json'), { schema: 1, packages: { pnpm: { version, artifacts: {} } } })
}

export function installs(source) {
  return existsSync(join(source, 'installs')) ? readFileSync(join(source, 'installs'), 'utf8').length : 0
}

export function webOnly(source) {
  return dirname(createRequire(join(source, 'web/package.json')).resolve('web-only/package.json'))
}

export function cli(source, ...args) {
  return [join(repo, 'scripts/build/node-deps.mjs'), '--source', source, ...args]
}

// Build the base pnpm workspace template once per worker (tarballs + lockfile + pnpm version pin)
// and copy it into each test's isolated temp directory to avoid repeating pnpm pack/lockfile spawns.
let cachedTemplate = null
let cachedPnpmVersion = null

export function pnpmVersion() {
  cachedPnpmVersion ??= execFileSync(pnpmCommand(), ['--version'], { encoding: 'utf8' }).trim()

  return cachedPnpmVersion
}

function getTemplate() {
  if (cachedTemplate && existsSync(cachedTemplate.source)) {
    return cachedTemplate
  }

  const base = mkdtempSync(join(tmpdir(), 'node union template-'))
  const source = join(base, 'source')
  const env = {
    ...process.env,
    pnpm_config_cache_dir: join(base, 'cache'),
    pnpm_config_offline: 'true',
    pnpm_config_state_dir: join(base, 'state'),
    pnpm_config_store_dir: join(base, 'store')
  }

  vendor(source, 'root-only')
  vendor(source, 'tui-only')
  vendor(source, 'web-only', {
    install: `node -e "require('node:fs').writeFileSync('built', require('node:crypto').randomUUID())"`
  })

  for (const name of ['tui-only', 'web-only']) {
    execFileSync(pnpmCommand(), ['pack', '--pack-destination', join(source, 'vendor')], {
      cwd: join(source, 'vendor', name),
      env,
      stdio: 'pipe'
    })
  }

  json(join(source, 'package.json'), {
    dependencies: { 'root-only': 'file:vendor/root-only' },
    name: 'fixture',
    private: true,
    scripts: { postinstall: `node -e "require('node:fs').appendFileSync('installs', 'x')"` }
  })
  writeFileSync(
    join(source, 'pnpm-workspace.yaml'),
    [
      'packages:',
      '  - ui-tui',
      '  - web',
      '  - apps/desktop',
      'sideEffectsCache: false',
      'allowBuilds:',
      "  'web-only@file:vendor/web-only-1.0.0.tgz': true",
      ''
    ].join('\n')
  )
  json(join(source, 'ui-tui/package.json'), {
    dependencies: { 'tui-only': 'file:../vendor/tui-only-1.0.0.tgz' },
    name: 'tui',
    version: '1.0.0'
  })
  json(join(source, 'web/package.json'), {
    dependencies: { 'web-only': 'file:../vendor/web-only-1.0.0.tgz' },
    name: 'web',
    version: '1.0.0'
  })
  json(join(source, 'apps/desktop/package.json'), {
    name: 'desktop',
    scripts: { postinstall: 'node -e "require(\'fs\').writeFileSync(\'electron-provisioned\',\'yes\')"' },
    version: '1.0.0'
  })
  execFileSync(pnpmCommand(), ['install', '--lockfile-only'], { cwd: source, env, stdio: 'pipe' })
  pinPnpm(source, pnpmVersion())
  cachedTemplate = { base, source }

  return cachedTemplate
}

export function disposeTemplate() {
  if (!cachedTemplate) {
    return
  }

  rmSync(cachedTemplate.base, { force: true, recursive: true })
  cachedTemplate = null
}

export function createFixture(roots) {
  const template = getTemplate()
  const base = mkdtempSync(join(tmpdir(), 'node union with spaces-'))
  roots.push(base)
  const source = join(base, 'source')
  cpSync(template.source, source, { recursive: true })

  const env = {
    ...process.env,
    pnpm_config_cache_dir: join(base, 'cache'),
    pnpm_config_offline: 'true',
    pnpm_config_state_dir: join(base, 'state'),
    pnpm_config_store_dir: join(base, 'store')
  }

  return { env, source }
}

export function addExtraOnly(source, env) {
  vendor(source, 'extra-only')
  json(join(source, 'web/package.json'), {
    dependencies: { 'extra-only': 'file:../vendor/extra-only', 'web-only': 'file:../vendor/web-only-1.0.0.tgz' },
    name: 'web',
    version: '1.0.0'
  })
  execFileSync(pnpmCommand(), ['install', '--lockfile-only'], { cwd: source, env, stdio: 'pipe' })
}
