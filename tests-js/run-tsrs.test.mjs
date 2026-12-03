import { spawnSync } from 'node:child_process'
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

import { afterEach, describe, expect, test } from 'vitest'

import { platformPackageName, resolveTypechecker } from '../scripts/build/run-tsrs.mjs'

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')
const RUN_TSRS_SCRIPT = path.join(REPO_ROOT, 'scripts', 'build', 'run-tsrs.mjs')

const tempDirs = []

function makeTempDir(prefix) {
  const dir = mkdtempSync(path.join(os.tmpdir(), prefix))
  tempDirs.push(dir)
  return dir
}

afterEach(() => {
  while (tempDirs.length > 0) {
    rmSync(tempDirs.pop(), { recursive: true, force: true })
  }
})

describe('run-tsrs.mjs typechecker selection', () => {
  test('resolves the real installed @tsrs/* native binary through pnpm symlinks on supported hosts', () => {
    const supportedHost =
      (process.platform === 'linux' || process.platform === 'darwin' || process.platform === 'win32') &&
      (process.arch === 'x64' || process.arch === 'arm64')
    if (!supportedHost) {
      return
    }
    const resolved = resolveTypechecker({ cwd: REPO_ROOT, env: {} })
    expect(resolved.tool).toBe('tsrs')
    expect(resolved.reason).toMatch(/^@tsrs\//)
    expect(resolved.bin.replaceAll('\\', '/')).toMatch(/node_modules\/tsrs\/bin\/tsrs$/)
  })

  test('selects tsrs on supported hosts when the native binary is installed', () => {
    const resolved = resolveTypechecker({
      cwd: REPO_ROOT,
      platform: 'linux',
      arch: 'x64',
      env: {},
      isMusl: () => false,
      hasNativeBinary: pkg => pkg === '@tsrs/linux-x64-gnu'
    })
    expect(resolved.tool).toBe('tsrs')
    expect(resolved.reason).toBe('@tsrs/linux-x64-gnu')
    expect(resolved.bin.replaceAll('\\', '/')).toMatch(/node_modules\/tsrs\/bin\/tsrs$/)
  })

  test('falls back to tsc on Android ARM64 (Termux) where no @tsrs package exists', () => {
    expect(platformPackageName('android', 'arm64')).toBe('@tsrs/android-arm64')

    const resolved = resolveTypechecker({
      cwd: REPO_ROOT,
      platform: 'android',
      arch: 'arm64',
      env: {}
    })
    expect(resolved.tool).toBe('tsc')
    expect(resolved.reason).toBe('unsupported host @tsrs/android-arm64')
    expect(resolved.bin.replaceAll('\\', '/')).toMatch(/node_modules\/typescript\/bin\/tsc$/)
  })

  test('falls back to tsc when a supported host lacks its optional @tsrs binary', () => {
    const resolved = resolveTypechecker({
      cwd: REPO_ROOT,
      platform: 'linux',
      arch: 'arm64',
      env: {},
      isMusl: () => false,
      hasNativeBinary: () => false
    })
    expect(resolved.tool).toBe('tsc')
    expect(resolved.reason).toBe('missing optional package @tsrs/linux-arm64-gnu')
  })

  test('honors an explicit TSRS_BINARY override even on unsupported hosts', () => {
    const resolved = resolveTypechecker({
      cwd: REPO_ROOT,
      platform: 'android',
      arch: 'arm64',
      env: { TSRS_BINARY: '/opt/custom/tsrs' }
    })
    expect(resolved.tool).toBe('tsrs')
    expect(resolved.reason).toBe('TSRS_BINARY')
  })

  test('executes tsc fallback end-to-end when running under Android ARM64 platform values', () => {
    const dir = makeTempDir('run-tsrs-android-')
    const preload = path.join(dir, 'android-arm64.mjs')
    writeFileSync(
      preload,
      [
        "Object.defineProperty(process, 'platform', { value: 'android', configurable: true })",
        "Object.defineProperty(process, 'arch', { value: 'arm64', configurable: true })"
      ].join('\n')
    )
    writeFileSync(
      path.join(dir, 'tsconfig.json'),
      JSON.stringify({
        compilerOptions: {
          target: 'ES2022',
          module: 'ESNext',
          strict: true,
          noEmit: true,
          skipLibCheck: true
        },
        include: ['sample.ts']
      })
    )
    writeFileSync(path.join(dir, 'sample.ts'), 'export const ok: number = 42\n')

    const cleanRes = spawnSync(
      process.execPath,
      ['--import', pathToFileURL(preload).href, RUN_TSRS_SCRIPT, '--noEmit', '-p', 'tsconfig.json'],
      { cwd: dir, encoding: 'utf8', env: { ...process.env, TSRS_BINARY: '' } }
    )
    expect(cleanRes.status).toBe(0)

    writeFileSync(path.join(dir, 'sample.ts'), 'export const bad: number = "not a number"\n')
    const badRes = spawnSync(
      process.execPath,
      ['--import', pathToFileURL(preload).href, RUN_TSRS_SCRIPT, '--noEmit', '-p', 'tsconfig.json'],
      { cwd: dir, encoding: 'utf8', env: { ...process.env, TSRS_BINARY: '' } }
    )
    expect(badRes.status).not.toBe(0)
    expect(`${badRes.stdout}${badRes.stderr}`).toContain('TS2322')
  }, 30000)
})
