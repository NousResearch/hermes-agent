import { spawnSync } from 'node:child_process'
import {
  cpSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  realpathSync,
  rmSync,
  symlinkSync,
  writeFileSync
} from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

import { afterEach, describe, expect, test } from 'vitest'

import { detectMusl, platformPackageName, resolveSourceTsrs, resolveTypechecker, typecheckWithTsrs } from '../scripts/build/run-tsrs.mjs'

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')
const RUN_TSRS_SCRIPT = path.join(REPO_ROOT, 'scripts', 'build', 'run-tsrs.mjs')
const TSRS_DIR = realpathSync(path.join(REPO_ROOT, 'node_modules', 'tsrs'))
const TSRS_PKG = JSON.parse(readFileSync(path.join(TSRS_DIR, 'package.json'), 'utf8'))
const HOST_PKG = platformPackageName(process.platform, process.arch, process.platform === 'linux' && detectMusl())
const HOST_SUPPORTED = Object.keys(TSRS_PKG.optionalDependencies ?? {}).includes(HOST_PKG)
const TYPE_ERROR = 'export const bad: number = "not a number"\n'

const tempDirs = []

function makeTempDir(prefix) {
  const dir = mkdtempSync(path.join(os.tmpdir(), prefix))
  tempDirs.push(dir)
  return dir
}

function writeProject(dir, source) {
  writeFileSync(
    path.join(dir, 'tsconfig.json'),
    JSON.stringify({
      compilerOptions: { strict: true, noEmit: true, skipLibCheck: true, types: [] },
      include: ['sample.ts']
    })
  )
  writeFileSync(path.join(dir, 'sample.ts'), source)
}

// A repo holding the real launcher, the real tsrs JS launcher with the given optionalDependencies
// and no native package beside it, and the real typescript.
function makeRepo(optionalDependencies) {
  const repo = path.join(makeTempDir('run-tsrs-repo-'), 'repo')
  const tsrs = path.join(repo, 'node_modules', 'tsrs')
  mkdirSync(path.join(repo, 'scripts', 'build'), { recursive: true })
  cpSync(RUN_TSRS_SCRIPT, path.join(repo, 'scripts', 'build', 'run-tsrs.mjs'))
  for (const part of ['bin', 'lib']) {
    cpSync(path.join(TSRS_DIR, part), path.join(tsrs, part), { recursive: true })
  }
  writeFileSync(path.join(tsrs, 'package.json'), JSON.stringify({ ...TSRS_PKG, optionalDependencies }))
  symlinkSync(
    realpathSync(path.join(REPO_ROOT, 'node_modules', 'typescript')),
    path.join(repo, 'node_modules', 'typescript'),
    'junction'
  )
  const project = path.join(repo, 'project')
  mkdirSync(project)
  writeProject(project, 'export const ok: number = 42\n')
  return { launcher: path.join(repo, 'scripts', 'build', 'run-tsrs.mjs'), project }
}

function typecheck(launcher, project) {
  const res = spawnSync(process.execPath, [launcher, '--noEmit', '-p', 'tsconfig.json'], {
    cwd: project,
    encoding: 'utf8',
    env: { ...process.env, TSRS_BINARY: '' }
  })
  return { status: res.status, output: `${res.stdout}${res.stderr}` }
}

afterEach(() => {
  while (tempDirs.length > 0) {
    rmSync(tempDirs.pop(), { recursive: true, force: true })
  }
})

describe('run-tsrs.mjs typechecker selection', () => {
  test.runIf(HOST_SUPPORTED)(
    'type-checks with the installed tsrs native binary on hosts tsrs supports',
    () => {
      expect(resolveTypechecker({ cwd: REPO_ROOT, env: {} })).toMatchObject({ tool: 'tsrs', reason: HOST_PKG })

      const project = makeTempDir('run-tsrs-native-')
      writeProject(project, TYPE_ERROR)
      const res = typecheck(RUN_TSRS_SCRIPT, project)
      expect(res.status).not.toBe(0)
      expect(res.output).toContain('TS2322')
      expect(res.output).not.toContain('using tsc')
    },
    120000
  )

  test('never falls back to tsc on a host tsrs supports, even without its native package', () => {
    const resolved = resolveTypechecker({
      cwd: REPO_ROOT,
      platform: 'linux',
      arch: 'arm64',
      env: {},
      isMusl: () => false
    })
    expect(resolved.tool).toBe('tsrs')
    expect(resolved.reason).toBe('@tsrs/linux-arm64-gnu')
    expect(resolved.bin.replaceAll('\\', '/')).toMatch(/node_modules\/tsrs\/bin\/tsrs$/)
  })

  test.runIf(HOST_SUPPORTED)(
    'a supported host whose native package is missing fails instead of passing on tsc',
    () => {
      // Stand in for tsrs's launcher failing to resolve the host's native package. Exercising the
      // real resolution would depend on what Node can reach from the temp dir on the runner.
      const { launcher, project } = makeRepo(TSRS_PKG.optionalDependencies)
      const missing = `Cannot find the optional dependency ${HOST_PKG}`
      writeFileSync(
        path.join(path.dirname(path.dirname(path.dirname(launcher))), 'node_modules', 'tsrs', 'bin', 'tsrs'),
        `process.stderr.write(${JSON.stringify(`${missing}\n`)}); process.exit(1)\n`
      )
      const res = typecheck(launcher, project)
      expect(res.status, res.output).toBe(1)
      expect(res.output).toContain(missing)
      expect(res.output).not.toContain('using tsc')
    },
    120000
  )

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

  test('a host tsrs does not support type-checks with tsc and still fails on a type error', () => {
    const { launcher, project } = makeRepo({})

    const clean = typecheck(launcher, project)
    expect(clean.status, clean.output).toBe(0)
    // The clean run left incremental build info; the next run must still see the new error.
    const buildInfo = path.join(path.dirname(path.dirname(path.dirname(launcher))), 'node_modules', '.cache', 'hermes-tsbuildinfo')
    expect(readdirSync(buildInfo)).toHaveLength(1)

    writeFileSync(path.join(project, 'sample.ts'), TYPE_ERROR)
    const bad = typecheck(launcher, project)
    expect(bad.status).not.toBe(0)
    expect(bad.output).toContain('TS2322')
    expect(bad.output).toContain('using tsc')
  }, 120000)

  test('a launcher reached through a symlinked directory still type-checks', () => {
    const { launcher, project } = makeRepo({})
    writeFileSync(path.join(project, 'sample.ts'), TYPE_ERROR)
    const link = path.join(path.dirname(path.dirname(path.dirname(launcher))), 'linked-scripts')
    symlinkSync(path.dirname(launcher), link, 'junction')

    const res = typecheck(path.join(link, 'run-tsrs.mjs'), project)
    expect(res.status).not.toBe(0)
    expect(res.output).toContain('TS2322')
  }, 120000)

  test.runIf(HOST_SUPPORTED)(
    'typecheckWithTsrs parses JSONC tsconfigs with comments and trailing commas (like web/) and reuses buildInfo cleanly',
    () => {
      const tsrsBin = resolveSourceTsrs(REPO_ROOT, path.join(REPO_ROOT, 'web'))
      expect(tsrsBin).toBeTruthy()
      const buildInfoDir = path.join(makeTempDir('run-tsrs-jsonc-'), 'nested-cache')
      // Real web/tsconfig.app.json and web/tsconfig.node.json contain JSONC comments;
      // typecheckWithTsrs must return true (ran tsrs) rather than false (fell back to tsc).
      expect(typecheckWithTsrs(tsrsBin, path.join(REPO_ROOT, 'web'), buildInfoDir)).toBe(true)
      // Running again against the same buildInfoDir reuses the hashed .tsbuildinfo files cleanly.
      expect(readdirSync(buildInfoDir).filter(f => f.endsWith('.tsbuildinfo'))).toHaveLength(2)
      expect(typecheckWithTsrs(tsrsBin, path.join(REPO_ROOT, 'web'), buildInfoDir)).toBe(true)

      // Reusing buildInfoDir on a mutated project must still report newly introduced type errors.
      const proj = makeTempDir('run-tsrs-reuse-')
      writeFileSync(path.join(proj, 'tsconfig.json'), JSON.stringify({
        compilerOptions: { strict: true, noEmit: true, target: 'ES2022', module: 'ESNext' },
        include: ['sample.ts'],
      }))
      writeFileSync(path.join(proj, 'sample.ts'), 'export const value: number = 1\n')
      const reuseCache = path.join(proj, '.cache')
      expect(typecheckWithTsrs(tsrsBin, proj, reuseCache)).toBe(true)
      expect(readdirSync(reuseCache).filter(f => f.endsWith('.tsbuildinfo'))).toHaveLength(1)
      writeFileSync(path.join(proj, 'sample.ts'), TYPE_ERROR)
      expect(() => typecheckWithTsrs(tsrsBin, proj, reuseCache)).toThrow(/TS2322/)
    },
    120000
  )
})
