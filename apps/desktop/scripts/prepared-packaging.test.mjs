import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { afterEach, test } from 'vitest'
import * as prepared from './prepared-packaging.mjs'
import { validatePreparedBuilderArgs } from './run-electron-builder.mjs'
import { spawn, spawnSync } from 'node:child_process'
import http from 'node:http'

/** @type {string[]} */
const roots = []
afterEach(() => roots.splice(0).forEach(root => fs.rmSync(root, { recursive: true, force: true })))

/** @returns {{ source: string, out: string, electron: string, sevenZip: string, icons: string }} */
function fixture() {
  const source = fs.mkdtempSync(path.join(os.tmpdir(), 'prepared-packager-'))
  roots.push(source)
  const out = path.join(source, 'work')
  fs.mkdirSync(path.join(source, 'apps/desktop'), { recursive: true })
  fs.writeFileSync(path.join(source, 'pnpm-lock.yaml'), "lockfileVersion: '9.0'\n")
  fs.writeFileSync(path.join(source, 'apps/desktop/package.json'), '{}')
  fs.writeFileSync(path.join(source, 'apps/desktop/electron-builder.config.cjs'), 'module.exports = {}')
  const electron = path.join(out, 'electron.zip')
  const sevenZip = path.join(out, 'sevenZip')
  const icons = path.join(out, 'icons')
  fs.mkdirSync(path.join(sevenZip, 'bin'), { recursive: true })
  fs.mkdirSync(icons)
  fs.writeFileSync(electron, 'verified archive fixture')
  fs.writeFileSync(path.join(sevenZip, 'bin', process.platform === 'win32' ? '7za.exe' : '7za'), 'archive utility fixture')
  fs.writeFileSync(path.join(icons, 'icon-tool.js'), 'icon tool fixture')
  return { source, out, electron, sevenZip, icons }
}

test('a failed preparation invalidates an earlier completion claim before loading suppliers', () => {
  const { source, out } = fixture()
  const manifest = path.join(out, 'prepared.json')
  fs.writeFileSync(manifest, '{}')
  const result = spawnSync(process.execPath, [path.join(import.meta.dirname, 'prepare-packaging-tools.mjs'),
    '--source', source, '--out', out, '--cache', path.join(source, 'cache')], { encoding: 'utf8' })
  assert.notEqual(result.status, 0)
  assert.equal(fs.existsSync(manifest), false)
  assert.match(result.stderr, /lock|install|pinned/i)
})

test('prepared inputs are path-bound and reject changed or missing bytes without repair', async () => {
  const inputs = fixture()
  const manifest = await prepared.publishPackagingInputs({
    ...inputs, target: 'linux-x64', formats: ['dir'],
    toolsets: { sevenZip: inputs.sevenZip, icons: inputs.icons },
  })
  const result = prepared.readPackagingInputs(manifest, inputs.source, 'linux-x64')
  assert.equal(result.electron, inputs.electron)
  assert.throws(() => validatePreparedBuilderArgs([], result), /run preparation again/)
  assert.throws(() => validatePreparedBuilderArgs(['--dir', '-c.electronDist=/another.zip'], result), /run preparation again/)
  validatePreparedBuilderArgs(['--dir', '-c.extraMetadata.version=1.2.3'], result)
  fs.writeFileSync(inputs.electron, 'corrupt')
  assert.throws(() => prepared.readPackagingInputs(manifest, inputs.source, 'linux-x64'), /run preparation again/i)
  assert.equal(fs.readFileSync(inputs.electron, 'utf8'), 'corrupt')
  fs.rmSync(inputs.electron)
  assert.throws(() => prepared.readPackagingInputs(manifest, inputs.source, 'linux-x64'), /run preparation again/i)
})

/** @param {NodeJS.ProcessEnv} [base] @returns {NodeJS.ProcessEnv} */
function strippedSigningEnv(base = process.env) {
  const env = { ...base }
  for (const key of Object.keys(env)) {
    if (key.startsWith('AZURE_SIGN_') || key === 'AZURE_CLIENT_ID' || key === 'CSC_LINK' || key === 'WIN_CSC_LINK' || key === 'CSC_IDENTITY_AUTO_DISCOVERY') delete env[key]
  }
  return env
}

/** @param {NodeJS.ProcessEnv} [base] @returns {NodeJS.ProcessEnv} */
function unsignedEnv(base = process.env) {
  return {
    ...strippedSigningEnv(base),
    AZURE_SIGN_ENDPOINT: '',
    AZURE_CLIENT_ID: '',
    AZURE_SIGN_ACCOUNT: '',
    AZURE_SIGN_PROFILE: '',
    WIN_CSC_LINK: '',
    CSC_LINK: '',
  }
}

test('a mirror cannot vouch for its own Electron zip unless remote checksums are asked for', async () => {
  const source = path.resolve(import.meta.dirname, '../../..')
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'prepared-mirror-'))
  roots.push(root)
  // A foreign-arch unpacked build downloads only the Electron zip.
  const arch = process.arch === 'arm64' ? 'x64' : 'arm64'
  const zip = Buffer.from('not the released Electron')
  /** @type {string[]} */
  const served = []
  const server = http.createServer((request, response) => {
    const name = path.posix.basename(String(request.url))
    served.push(name)
    response.end(name === 'SHASUMS256.txt'
      ? `${createHash('sha256').update(zip).digest('hex')} *electron-v${electronVersion}-${process.platform}-${arch}.zip\n`
      : zip)
  })
  const { version: electronVersion } = JSON.parse(
    fs.readFileSync(path.join(source, 'apps/desktop/node_modules/electron/package.json'), 'utf8'))
  await new Promise(resolve => server.listen(0, '127.0.0.1', () => resolve(undefined)))
  const mirror = `http://127.0.0.1:${/** @type {import('node:net').AddressInfo} */ (server.address()).port}/`
  /** @param {string} name @param {NodeJS.ProcessEnv} extra @returns {Promise<{ status: number | null, stderr: string, out: string }>} */
  const prepare = (name, extra) => new Promise((resolveRun, rejectRun) => {
    const out = path.join(root, name)
    // npm spellings of these settings outrank ELECTRON_MIRROR.
    const inherited = Object.entries(unsignedEnv()).filter(([key]) => !/^(npm_(package_)?config_)?electron_/i.test(key))
    const env = { ...Object.fromEntries(inherited), ELECTRON_MIRROR: mirror, NO_PROXY: '127.0.0.1', ...extra }
    const child = spawn(process.execPath, [path.join(import.meta.dirname, 'prepare-packaging-tools.mjs'), '--source', source,
      '--out', out, '--cache', path.join(root, `${name}-cache`), '--format', 'dir', '--target', `${process.platform}-${arch}`],
    { env, stdio: ['ignore', 'ignore', 'pipe'] })
    let stderr = ''
    child.stderr.on('data', chunk => { stderr += chunk })
    child.on('error', rejectRun)
    child.on('close', status => resolveRun({ status, stderr, out }))
  })
  try {
    const refused = await prepare('refused', {})
    assert.notEqual(refused.status, 0)
    assert.match(refused.stderr, /did not match expected checksum/)
    assert.equal(fs.existsSync(path.join(refused.out, 'electron.zip')), false)
    assert.equal(served.includes('SHASUMS256.txt'), false)

    const optedOut = await prepare('opted-out', { electron_use_remote_checksums: '1' })
    assert.equal(optedOut.status, 0, optedOut.stderr)
    assert.deepEqual(fs.readFileSync(path.join(optedOut.out, 'electron.zip')), zip)
  } finally {
    await new Promise(resolve => server.close(() => resolve(undefined)))
  }
})

test('an unpacked build prepares from the lock-pinned install with every release host unreachable', async () => {
  const source = path.resolve(import.meta.dirname, '../../..')
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'prepared-dir-offline-'))
  roots.push(root)
  /** @type {string[]} */
  const requests = []
  const server = http.createServer((request, response) => {
    requests.push(String(request.url))
    response.writeHead(504).end()
  })
  await new Promise(resolve => server.listen(0, '127.0.0.1', () => resolve(undefined)))
  const mirror = `http://127.0.0.1:${/** @type {import('node:net').AddressInfo} */ (server.address()).port}/`
  const runPrepare = (out, extraArgs = []) => new Promise((resolveRun, rejectRun) => {
    const child = spawn(process.execPath, [path.join(import.meta.dirname, 'prepare-packaging-tools.mjs'),
      '--source', source, '--out', out, '--cache', path.join(root, 'cache'), '--format', 'dir', ...extraArgs], {
      env: { ...unsignedEnv(), ELECTRON_BUILDER_BINARIES_MIRROR: mirror, ELECTRON_BUILDER_DANGEROUSLY_ALLOW_HTTP: 'true',
        ELECTRON_MIRROR: mirror, HTTPS_PROXY: mirror, HTTP_PROXY: mirror, NO_PROXY: '' },
      stdio: ['ignore', 'pipe', 'pipe'],
    })
    let stderr = ''
    child.stderr.on('data', chunk => { stderr += chunk })
    child.on('error', rejectRun)
    child.on('close', status => resolveRun({ status, stderr }))
  })
  try {
    const out = path.join(root, 'packager')
    if (process.platform === 'win32') {
      fs.mkdirSync(path.join(out, 'winCodeSign'), { recursive: true })
      fs.mkdirSync(path.join(out, 'dotnet'), { recursive: true })
    }
    const first = await runPrepare(out)
    assert.equal(first.status, 0, first.stderr)
    assert.deepEqual(requests, [])
    if (process.platform === 'win32') {
      assert.equal(fs.existsSync(path.join(out, 'winCodeSign')), false)
      assert.equal(fs.existsSync(path.join(out, 'dotnet')), false)
    }
    const manifestPath = path.join(out, 'prepared.json')
    const inputs = prepared.readPackagingInputs(manifestPath, source)
    assert.deepEqual(inputs.toolsets, {})
    assert.equal(inputs.windows, null)
    assert.ok(fs.lstatSync(inputs.electron).isDirectory())

    const versionFile = path.join(inputs.electron, 'version')
    const before = fs.statSync(versionFile)
    const manifestBefore = fs.statSync(manifestPath)
    const reused = await runPrepare(out, ['--reuse'])
    assert.equal(reused.status, 0, reused.stderr)
    assert.deepEqual(requests, [])
    assert.equal(fs.statSync(versionFile).ino, before.ino)
    assert.equal(fs.statSync(versionFile).mtimeMs, before.mtimeMs)
    assert.equal(fs.statSync(manifestPath).mtimeMs, manifestBefore.mtimeMs)

    const synced = await runPrepare(out)
    assert.equal(synced.status, 0, synced.stderr)
    assert.deepEqual(requests, [])
    assert.equal(fs.statSync(versionFile).ino, before.ino)
    assert.equal(fs.statSync(versionFile).mtimeMs, before.mtimeMs)
    assert.equal(prepared.readPackagingInputs(manifestPath, source).electron, inputs.electron)

    const originalVersion = fs.readFileSync(versionFile, 'utf8')
    fs.writeFileSync(versionFile, 'tampered')
    const repaired = await runPrepare(out, ['--reuse'])
    assert.equal(repaired.status, 0, repaired.stderr)
    assert.equal(fs.readFileSync(versionFile, 'utf8'), originalVersion)
  } finally {
    await new Promise(resolve => server.close(resolve))
  }
})

test('source dir preparation with --reuse admits a valid manifest offline and drops damaged or signing-mismatched ones', async () => {
  const { source, out } = fixture()
  const electron = path.join(out, 'electron')
  fs.mkdirSync(electron, { recursive: true })
  fs.writeFileSync(path.join(electron, 'version'), 'v44.12.1')
  const target = `${process.platform}-${process.arch}`
  const writeManifest = () => prepared.publishPackagingInputs({
    source, out, target, formats: ['dir'], electron, toolsets: {},
  })
  const runPrepare = (env = unsignedEnv(), outDir = out) => spawnSync(process.execPath, [
    path.join(import.meta.dirname, 'prepare-packaging-tools.mjs'),
    '--source', source, '--out', outDir, '--cache', path.join(source, 'cache'), '--format', 'dir', '--reuse',
  ], { encoding: 'utf8', env })

  const manifest = await writeManifest()
  const reused = runPrepare()
  assert.equal(reused.status, 0, reused.stderr)
  assert.equal(reused.stdout.trim(), manifest)

  const outLink = path.join(path.dirname(out), 'out-link')
  let linked = false
  try {
    fs.symlinkSync(out, outLink, process.platform === 'win32' ? 'junction' : 'dir')
    linked = true
  } catch {
    linked = false
  }
  if (linked) {
    const reusedViaLink = runPrepare(unsignedEnv(), outLink)
    assert.equal(reusedViaLink.status, 0, reusedViaLink.stderr)
    assert.equal(reusedViaLink.stdout.trim(), manifest)
  }

  if (process.platform === 'win32') {
    const signed = runPrepare({ ...unsignedEnv(), AZURE_SIGN_ENDPOINT: 'https://test.invalid', AZURE_CLIENT_ID: 'client' })
    assert.notEqual(signed.status, 0)
    assert.equal(fs.existsSync(manifest), false)
    await writeManifest()

    const repo = path.resolve(import.meta.dirname, '../../..')
    const envSource = fs.mkdtempSync(path.join(os.tmpdir(), 'prepared-env-reuse-'))
    roots.push(envSource)
    const envOut = path.join(envSource, 'work')
    const envElectron = path.join(envOut, 'electron')
    fs.mkdirSync(path.join(envSource, 'apps/desktop'), { recursive: true })
    fs.mkdirSync(envElectron, { recursive: true })
    fs.writeFileSync(path.join(envElectron, 'version'), 'v44.12.1')
    fs.copyFileSync(path.join(repo, 'pnpm-lock.yaml'), path.join(envSource, 'pnpm-lock.yaml'))
    fs.writeFileSync(path.join(envSource, 'apps/desktop/package.json'), '{}')
    fs.writeFileSync(path.join(envSource, 'apps/desktop/electron-builder.config.cjs'), 'throw new Error("entered fresh preparation")')
    fs.symlinkSync(fs.realpathSync(path.join(repo, 'node_modules')), path.join(envSource, 'node_modules'), 'junction')
    fs.symlinkSync(fs.realpathSync(path.join(repo, 'apps/desktop/node_modules')), path.join(envSource, 'apps/desktop/node_modules'), 'junction')
    const envManifest = await prepared.publishPackagingInputs({
      source: envSource, out: envOut, target, formats: ['dir'], electron: envElectron, toolsets: {},
    })
    const envFile = path.join(envSource, 'apps/desktop/electron-builder.env')
    const runEnvPrepare = () => spawnSync(process.execPath, [
      path.join(import.meta.dirname, 'prepare-packaging-tools.mjs'),
      '--source', envSource, '--out', envOut, '--cache', path.join(envSource, 'cache'), '--format', 'dir', '--reuse',
    ], { encoding: 'utf8', env: strippedSigningEnv() })
    try {
      fs.writeFileSync(envFile, 'UNRELATED=1\n')
      const unrelated = runEnvPrepare()
      assert.equal(unrelated.status, 0, unrelated.stderr)
      assert.equal(unrelated.stdout.trim(), envManifest)

      fs.writeFileSync(envFile, 'WIN_CSC_LINK=cert.pfx\n')
      const viaEnvFile = runEnvPrepare()
      assert.notEqual(viaEnvFile.status, 0)
      assert.match(viaEnvFile.stderr, /entered fresh preparation/)
      assert.equal(fs.existsSync(envManifest), false)
    } finally {
      fs.rmSync(path.join(envSource, 'apps/desktop/node_modules'), { recursive: true, force: true })
      fs.rmSync(path.join(envSource, 'node_modules'), { recursive: true, force: true })
    }
  }

  fs.writeFileSync(path.join(electron, 'version'), 'tampered')
  const damaged = runPrepare()
  assert.notEqual(damaged.status, 0)
  assert.equal(fs.existsSync(manifest), false)
})

test('unpacked win32 dir manifests admit without Windows signing tools while packaged win32 formats still require them', async () => {
  const inputs = fixture()
  const dirManifest = await prepared.publishPackagingInputs({
    source: inputs.source, out: inputs.out, target: 'win32-x64', formats: ['dir'],
    electron: inputs.electron, toolsets: {},
  })
  const admitted = prepared.readPackagingInputs(dirManifest, inputs.source, 'win32-x64')
  assert.deepEqual(admitted.toolsets, {})
  assert.equal(admitted.windows, null)

  const msixManifest = await prepared.publishPackagingInputs({
    source: inputs.source, out: inputs.out, target: 'win32-x64', formats: ['msix'],
    electron: inputs.electron, toolsets: { sevenZip: inputs.sevenZip, icons: inputs.icons },
  })
  assert.throws(() => prepared.readPackagingInputs(msixManifest, inputs.source, 'win32-x64'), /Missing Windows tool selection/)

  const dotnet = path.join(inputs.out, 'dotnet')
  const winCodeSign = path.join(inputs.out, 'winCodeSign')
  fs.mkdirSync(dotnet, { recursive: true })
  fs.mkdirSync(winCodeSign, { recursive: true })
  fs.writeFileSync(path.join(dotnet, 'dotnet.exe'), 'runtime fixture')
  const partialWindows = await prepared.publishPackagingInputs({
    source: inputs.source, out: inputs.out, target: 'win32-x64', formats: ['dir'],
    electron: inputs.electron, toolsets: {},
    windows: { makeappx: 'makeappx.exe', signtool: 'signtool.exe', dlib: null, dotnetRoot: dotnet },
  })
  assert.throws(() => prepared.readPackagingInputs(partialWindows, inputs.source, 'win32-x64'), /Missing Windows tool selection/)

  const withWindows = await prepared.publishPackagingInputs({
    source: inputs.source, out: inputs.out, target: 'win32-x64', formats: ['dir'],
    electron: inputs.electron, toolsets: { winCodeSign },
    windows: { makeappx: 'makeappx.exe', signtool: 'signtool.exe', dlib: null, dotnetRoot: dotnet },
  })
  fs.writeFileSync(path.join(dotnet, 'dotnet.exe'), 'corrupt')
  assert.throws(() => prepared.readPackagingInputs(withWindows, inputs.source, 'win32-x64'), /Missing or changed packaging input/)

  const emptyFormats = await prepared.publishPackagingInputs({
    source: inputs.source, out: inputs.out, target: 'win32-x64', formats: [],
    electron: inputs.electron, toolsets: {},
  })
  assert.throws(() => prepared.readPackagingInputs(emptyFormats, inputs.source, 'win32-x64'), /Stale or foreign packaging inputs/)
})

test('packaged formats still require the archive and icon tools', async () => {
  const inputs = fixture()
  const manifest = await prepared.publishPackagingInputs({
    ...inputs, target: 'linux-x64', formats: ['AppImage'], toolsets: { sevenZip: inputs.sevenZip },
  })
  assert.throws(() => prepared.readPackagingInputs(manifest, inputs.source, 'linux-x64'), /archive or icon tool/)
})
