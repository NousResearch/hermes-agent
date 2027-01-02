import assert from 'node:assert/strict'
import { test } from 'vitest'
import { spawnSync } from 'node:child_process'
import path from 'node:path'
import { builderNodeOptions, runElectronBuilder } from './run-electron-builder.mjs'
import fs from 'node:fs'
import os from 'node:os'
import { publishPackagingInputs } from './prepared-packaging.mjs'
import { recordNativeInputs } from './prepared-native-deps.mjs'
import { productOutput } from '../../../scripts/build/frontend-common.mjs'

test('validate-only admits real prepared inputs without launching tools and rejects unsafe arguments', async () => {
  const source = path.resolve(import.meta.dirname, '../../..')
  const out = fs.mkdtempSync(path.join(os.tmpdir(), 'builder-validation-'))
  try {
    const electron = path.join(out, 'electron.zip')
    fs.writeFileSync(electron, 'fixture archive')
    const toolsets = { sevenZip: path.join(out, 'sevenZip'), icons: path.join(out, 'icons') }
    for (const dir of Object.values(toolsets)) fs.mkdirSync(dir)
    const manifest = await publishPackagingInputs({ source, out, target: `${process.platform}-${process.arch}`, formats: ['dir'], electron, toolsets })
    const nativeDeps = path.join(out, 'native')
    fs.mkdirSync(path.join(nativeDeps, 'node-pty'), { recursive: true })
    fs.writeFileSync(path.join(nativeDeps, 'node-pty/package.json'), '{}')
    recordNativeInputs({ source, out: nativeDeps, platform: process.platform, arch: process.arch })
    const args = ['--validate-only', '--prepared', manifest, '--native-deps', nativeDeps, '--dir']
    const options = { spawn: () => { throw new Error('validation must not launch tools') } }
    const envDir = path.join(out, 'env')
    fs.mkdirSync(envDir)
    withSigningEnv({}, () => {
      assert.equal(runElectronBuilder(args, { ...options, envDir }), 0)
      assert.throws(() => runElectronBuilder([...args, '-c.npmRebuild=true'], { ...options, envDir }), /not admitted/)
      assert.throws(() => runElectronBuilder(['--validate-only'], { ...options, envDir }), /--prepared/)
    })
    const cli = spawnSync(process.execPath, [path.join(import.meta.dirname, 'run-electron-builder.mjs'), ...args], { encoding: 'utf8', env: unsignedCliEnv() })
    assert.equal(cli.status, 0, cli.stderr)
  } finally {
    fs.rmSync(out, { recursive: true, force: true })
  }
})

const SIGNING_OVERRIDE_KEYS = ['AZURE_SIGN_ENDPOINT', 'AZURE_CLIENT_ID', 'AZURE_SIGN_ACCOUNT', 'AZURE_SIGN_PROFILE', 'WIN_CSC_LINK', 'CSC_LINK']

/** @param {NodeJS.ProcessEnv} [base] @returns {NodeJS.ProcessEnv} */
function unsignedCliEnv(base = process.env) {
  const env = { ...base }
  for (const key of Object.keys(env)) {
    if (key.startsWith('AZURE_SIGN_') || key === 'AZURE_CLIENT_ID' || key === 'CSC_LINK' || key === 'WIN_CSC_LINK' || key === 'CSC_IDENTITY_AUTO_DISCOVERY') {
      delete env[key]
    }
  }
  for (const key of SIGNING_OVERRIDE_KEYS) env[key] = ''
  return env
}

/** @param {Record<string, string | undefined>} overrides @param {() => void} fn */
function withSigningEnv(overrides, fn) {
  /** @type {Array<[string, string | undefined]>} */
  const saved = []
  const keys = new Set([
    ...Object.keys(process.env).filter(key => key.startsWith('AZURE_SIGN_') || key === 'AZURE_CLIENT_ID' || key === 'CSC_LINK' || key === 'WIN_CSC_LINK' || key === 'CSC_IDENTITY_AUTO_DISCOVERY'),
    ...Object.keys(overrides),
  ])
  for (const key of keys) {
    saved.push([key, Object.prototype.hasOwnProperty.call(process.env, key) ? process.env[key] : undefined])
    delete process.env[key]
  }
  for (const [key, value] of Object.entries(overrides)) {
    if (value !== undefined) process.env[key] = value
  }
  try {
    fn()
  } finally {
    for (const [key, value] of saved) {
      if (value === undefined) delete process.env[key]
      else process.env[key] = value
    }
  }
}

test('strict Windows dir admission rejects unsigned receipts when signing is active in env or electron-builder.env', async () => {
  const source = path.resolve(import.meta.dirname, '../../..')
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'builder-signing-admission-'))
  try {
    /** @param {string} name @param {{ withKit?: boolean, dlib?: string | null }} [opts] */
    const makeReceipt = async (name, { withKit = false, dlib = null } = {}) => {
      const out = path.join(root, name)
      const electron = path.join(out, 'electron')
      fs.mkdirSync(electron, { recursive: true })
      fs.writeFileSync(path.join(electron, 'version'), 'v44.12.1')
      if (!withKit) {
        return publishPackagingInputs({ source, out, target: 'win32-x64', formats: ['dir'], electron, toolsets: {} })
      }
      const kitSrc = path.join(out, 'kit-src')
      const dotnetRoot = path.join(out, 'dotnet')
      fs.mkdirSync(kitSrc)
      fs.mkdirSync(dotnetRoot)
      return publishPackagingInputs({
        source, out, target: 'win32-x64', formats: ['dir'], electron, toolsets: { winCodeSign: kitSrc },
        windows: { makeappx: 'makeappx.exe', signtool: 'signtool.exe', dlib, dotnetRoot },
      })
    }
    const nativeDeps = path.join(root, 'native')
    fs.mkdirSync(path.join(nativeDeps, 'node-pty'), { recursive: true })
    fs.writeFileSync(path.join(nativeDeps, 'node-pty/package.json'), '{}')
    recordNativeInputs({ source, out: nativeDeps, platform: 'win32', arch: 'x64' })
    const unsignedManifest = await makeReceipt('unsigned')
    const noDlibManifest = await makeReceipt('no-dlib', { withKit: true, dlib: null })
    const fullSignedManifest = await makeReceipt('full-signed', { withKit: true, dlib: 'Azure.CodeSigning.Dlib.dll' })
    const envDir = path.join(root, 'env')
    fs.mkdirSync(envDir)
    const preparedToolsDir = path.join(root, 'staged-tools')
    const validateArgs = ['--validate-only', '--prepared', unsignedManifest, '--native-deps', nativeDeps, '--win', '--x64', '--dir']
    const launchArgs = ['--prepared', unsignedManifest, '--native-deps', nativeDeps, '--win', '--x64', '--dir']
    const noDlibArgs = ['--validate-only', '--prepared', noDlibManifest, '--native-deps', nativeDeps, '--win', '--x64', '--dir']
    const fullSignedArgs = ['--validate-only', '--prepared', fullSignedManifest, '--native-deps', nativeDeps, '--win', '--x64', '--dir']
    const refuseSpawn = () => { throw new Error('must not launch tools') }
    const okSpawn = () => ({ status: 0 })

    withSigningEnv({}, () => {
      assert.equal(runElectronBuilder(validateArgs, { spawn: refuseSpawn, envDir }), 0)
      assert.equal(runElectronBuilder(launchArgs, { spawn: okSpawn, preparedToolsDir, envDir }), 0)
    })
    const cleanEnv = unsignedCliEnv()
    const cliOk = spawnSync(process.execPath, [path.join(import.meta.dirname, 'run-electron-builder.mjs'), ...validateArgs], { encoding: 'utf8', env: cleanEnv })
    assert.equal(cliOk.status, 0, cliOk.stderr)
    const cliSigned = spawnSync(process.execPath, [path.join(import.meta.dirname, 'run-electron-builder.mjs'), ...validateArgs], {
      encoding: 'utf8',
      env: { ...cleanEnv, AZURE_SIGN_ENDPOINT: 'https://test.invalid', AZURE_CLIENT_ID: 'client' },
    })
    assert.notEqual(cliSigned.status, 0)
    assert.match(cliSigned.stderr, /Missing Windows tool selection/)

    withSigningEnv({
      AZURE_SIGN_ENDPOINT: 'https://test.invalid',
      AZURE_CLIENT_ID: 'client',
      AZURE_SIGN_ACCOUNT: 'acct',
      AZURE_SIGN_PROFILE: 'prof',
    }, () => {
      assert.throws(() => runElectronBuilder(validateArgs, { spawn: refuseSpawn, envDir }), /Missing Windows tool selection/)
      assert.throws(() => runElectronBuilder(launchArgs, { spawn: refuseSpawn, preparedToolsDir, envDir }), /Missing Windows tool selection/)
    })

    withSigningEnv({ WIN_CSC_LINK: 'cert.pfx', CSC_IDENTITY_AUTO_DISCOVERY: 'false' }, () => {
      assert.throws(() => runElectronBuilder(validateArgs, { spawn: refuseSpawn, envDir }), /Missing Windows tool selection/)
      assert.equal(runElectronBuilder(noDlibArgs, { spawn: refuseSpawn, envDir }), 0)
    })

    withSigningEnv({ WIN_CSC_LINK: '', CSC_LINK: 'cert.pfx' }, () => {
      assert.equal(runElectronBuilder(validateArgs, { spawn: refuseSpawn, envDir }), 0)
    })

    const envFile = path.join(envDir, 'electron-builder.env')
    fs.writeFileSync(envFile, 'BASE=cert\nWIN_CSC_LINK=${BASE}.pfx\n')
    withSigningEnv({}, () => {
      assert.throws(() => runElectronBuilder(validateArgs, { spawn: refuseSpawn, envDir }), /Missing Windows tool selection/)
      assert.equal(runElectronBuilder(noDlibArgs, { spawn: refuseSpawn, envDir }), 0)
    })
    withSigningEnv({ WIN_CSC_LINK: '' }, () => {
      assert.equal(runElectronBuilder(validateArgs, { spawn: refuseSpawn, envDir }), 0)
    })

    fs.writeFileSync(envFile, 'AZURE_SIGN_ENDPOINT=https://test.invalid\nAZURE_CLIENT_ID=client\n')
    withSigningEnv({}, () => {
      assert.throws(() => runElectronBuilder(validateArgs, { spawn: refuseSpawn, envDir }), /Missing Windows tool selection/)
      assert.throws(() => runElectronBuilder(noDlibArgs, { spawn: refuseSpawn, envDir }), /Missing Windows tool selection/)
      assert.equal(runElectronBuilder(fullSignedArgs, { spawn: refuseSpawn, envDir }), 0)
    })

    fs.rmSync(envFile)
    fs.mkdirSync(envFile)
    withSigningEnv({}, () => {
      assert.throws(() => runElectronBuilder(validateArgs, { spawn: refuseSpawn, envDir }))
    })
  } finally {
    fs.rmSync(root, { recursive: true, force: true })
  }
})

test('unsigned Windows dir builds remove stale staged winCodeSign while signed and non-Windows builds keep it', async () => {
  const source = path.resolve(import.meta.dirname, '../../..')
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'builder-staged-tools-'))
  try {
    const electron = path.join(root, 'electron')
    fs.mkdirSync(electron)
    fs.writeFileSync(path.join(electron, 'version'), 'v44.12.1')
    const nativeDeps = path.join(root, 'native')
    fs.mkdirSync(path.join(nativeDeps, 'node-pty'), { recursive: true })
    fs.writeFileSync(path.join(nativeDeps, 'node-pty/package.json'), '{}')
    recordNativeInputs({ source, out: nativeDeps, platform: 'win32', arch: 'x64' })
    const preparedToolsDir = path.join(root, 'staged-tools')
    const stagedKit = path.join(preparedToolsDir, 'winCodeSign')
    fs.mkdirSync(stagedKit, { recursive: true })
    fs.writeFileSync(path.join(stagedKit, 'signtool.exe'), 'stale')

    const unsignedManifest = await publishPackagingInputs({
      source, out: root, target: 'win32-x64', formats: ['dir'], electron, toolsets: {},
    })
    /** @type {Array<{ args: string[], env: NodeJS.ProcessEnv }>} */
    const calls = []
    const spawn = (_node, args, options) => { calls.push({ args, env: options.env }); return { status: 0 } }
    withSigningEnv({}, () => {
      assert.equal(runElectronBuilder(['--prepared', unsignedManifest, '--native-deps', nativeDeps, '--win', '--x64', '--dir'],
        { spawn, preparedToolsDir, envDir: root }), 0)
    })
    assert.equal(fs.existsSync(stagedKit), false)
    assert.equal(calls[0].args.some(arg => arg.startsWith('-c.toolsets.winCodeSign.url=')), false)
    assert.equal(calls[0].env.DOTNET_ROOT, process.env.DOTNET_ROOT)
    assert.equal(calls[0].args.some(arg => arg.endsWith('/patch-electron-builder-held-exe.mjs')), process.platform === 'win32')

    const kitSrc = path.join(root, 'kit-src')
    const dotnetRoot = path.join(root, 'dotnet')
    fs.mkdirSync(kitSrc)
    fs.writeFileSync(path.join(kitSrc, 'signtool.exe'), 'fresh')
    fs.mkdirSync(dotnetRoot)
    const signedManifest = await publishPackagingInputs({
      source, out: root, target: 'win32-x64', formats: ['dir'], electron, toolsets: { winCodeSign: kitSrc },
      windows: { makeappx: 'makeappx.exe', signtool: 'signtool.exe', dlib: null, dotnetRoot },
    })
    withSigningEnv({}, () => {
      assert.equal(runElectronBuilder(['--prepared', signedManifest, '--native-deps', nativeDeps, '--win', '--x64', '--dir'],
        { spawn, preparedToolsDir, envDir: root }), 0)
    })
    assert.equal(fs.readFileSync(path.join(stagedKit, 'signtool.exe'), 'utf8'), 'fresh')
    assert.equal(calls[1].env.DOTNET_ROOT, dotnetRoot)

    const linuxNative = path.join(root, 'native-linux')
    fs.mkdirSync(path.join(linuxNative, 'node-pty'), { recursive: true })
    fs.writeFileSync(path.join(linuxNative, 'node-pty/package.json'), '{}')
    recordNativeInputs({ source, out: linuxNative, platform: 'linux', arch: 'x64' })
    const linuxManifest = await publishPackagingInputs({
      source, out: root, target: 'linux-x64', formats: ['dir'], electron, toolsets: {},
    })
    assert.equal(runElectronBuilder(['--prepared', linuxManifest, '--native-deps', linuxNative, '--linux', '--x64', '--dir'],
      { spawn, preparedToolsDir }), 0)
    assert.equal(fs.readFileSync(path.join(stagedKit, 'signtool.exe'), 'utf8'), 'fresh')
  } finally {
    fs.rmSync(root, { recursive: true, force: true })
  }
})

test('source multiarch prepares isolated native and packaging inputs before each strict invocation', () => {
  const calls = []
  const spawn = (_node, args) => { calls.push(args); return { status: 0 } }
  assert.equal(runElectronBuilder(['--mac', '--x64', '--arm64', '--dir'], { spawn }), 0)
  for (const arch of ['x64', 'arm64']) {
    const native = calls.find(args => args[0].endsWith('stage-native-deps.mjs') && args.includes(arch))
    assert.ok(native)
    assert.equal(native[native.indexOf('--platform') + 1], 'darwin')
    const prepare = calls.find(args => args[0].endsWith('prepare-packaging-tools.mjs') && args.includes(`darwin-${arch}`))
    assert.ok(prepare)
    assert.equal(prepare.includes('--reuse'), process.platform === 'darwin' && process.arch === arch)
    const strict = calls.find(args => args[0].endsWith('run-electron-builder.mjs') && args.includes(`--${arch}`))
    assert.ok(strict)
    assert.equal(strict[strict.indexOf('--prepared') + 1], path.join(prepare[prepare.indexOf('--out') + 1], 'prepared.json'))
    assert.equal(strict[strict.indexOf('--native-deps') + 1], native[native.indexOf('--out') + 1])
    assert.equal(strict.filter(arg => ['--x64', '--arm64'].includes(arg)).length, 1)
  }
  assert.equal(calls.length, 6)
  assert.notEqual(calls[0][calls[0].indexOf('--out') + 1], calls[3][calls[3].indexOf('--out') + 1])
  // Each per-target native dir is one stage-native-deps.mjs may publish: its product guard admits
  // only generated homes in the tree (an arch flag on a source build failed there before staging).
  const source = path.resolve(import.meta.dirname, '../../..')
  for (const call of calls.filter(args => args[0].endsWith('stage-native-deps.mjs'))) {
    const out = call[call.indexOf('--out') + 1]
    assert.doesNotThrow(() => productOutput(source, out, ['node_modules', 'apps/desktop/node_modules', 'apps/desktop/src', 'apps/desktop/electron']), out)
  }
  calls.length = 0
  assert.equal(runElectronBuilder(['--dir'], { spawn }), 0)
  const preparations = calls.filter(args => args[0].endsWith('prepare-packaging-tools.mjs'))
  assert.equal(preparations.length, 1)
  assert.ok(preparations[0].includes('--reuse'))
  assert.equal(calls.filter(args => args[0].endsWith('run-electron-builder.mjs')).length, 1)
  assert.throws(() => runElectronBuilder(['--mac', '--universal'], { spawn }), /No prepared universal native payload/)
  assert.equal(runElectronBuilder(['--mac', '--x64', '--arm64'], { spawn: () => ({ status: 7 }) }), 7)
})

test('source release builds always prepare fresh packaging inputs', () => {
  for (const args of [[], ['--win', 'msix'], ['--mac', 'dmg', 'zip'], ['--linux', 'AppImage']]) {
    const calls = []
    const spawn = (_node, command) => { calls.push(command); return { status: 0 } }
    assert.equal(runElectronBuilder(args, { spawn }), 0)
    const prepare = calls.find(command => command[0].endsWith('prepare-packaging-tools.mjs'))
    assert.ok(prepare)
    assert.ok(!prepare.includes('--reuse'))
  }
})

test('strict builder refuses absent inputs before loading electron-builder', () => {
  const result = spawnSync(process.execPath, [path.join(import.meta.dirname, 'run-electron-builder.mjs'),
    '--prepared', path.join(import.meta.dirname, 'missing-prepared.json'), '--native-deps', 'missing', '--dir'], { encoding: 'utf8' })
  assert.notEqual(result.status, 0)
  assert.match(result.stderr, /run preparation again/)
  assert.doesNotMatch(result.stdout, /electron-builder\s+version/)
})

test('pnpm run builder forwards an apostrophe path to the wrapper verbatim', () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'builder-'))
  const manifest = path.join(root, "r'y'z", 'missing.json')
  try {
    // pnpm is a native executable (pnpm.exe on Windows): no shell joins argv here.
    const result = spawnSync('pnpm', ['--silent', 'run', 'builder',
      '--prepared', manifest, '--native-deps', 'missing', '--dir'],
    { cwd: path.join(import.meta.dirname, '..'), encoding: 'utf8' })
    assert.notEqual(result.status, 0)
    assert.ok(result.stderr.includes(manifest), result.stderr)
  } finally {
    fs.rmSync(root, { recursive: true, force: true })
  }
})

test('source builds hand every child the builder heap without rewriting inherited NODE_OPTIONS', () => {
  const calls = []
  const spawn = (_node, args, options) => { calls.push({ args, options }); return { status: 0 } }
  assert.equal(runElectronBuilder(['--dir'], { spawn }), 0)
  assert.ok(calls.length >= 2)
  const heap = /--max-old-space-size=16384$/
  for (const { options } of calls) assert.match(options.env.NODE_OPTIONS, heap)
  assert.match(builderNodeOptions(''), heap)
  assert.match(builderNodeOptions('--max-old-space-size=4096'), heap)
  const quoted = '--require "/tmp/sp  ace/p.cjs"'
  assert.ok(builderNodeOptions(quoted).startsWith(quoted))
  assert.match(builderNodeOptions('--max-old-space-size=16384 --max-old-space-size=4096'), heap)
})
