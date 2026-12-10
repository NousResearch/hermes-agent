import { createHash } from 'node:crypto'
import fs from 'node:fs'
import { createRequire } from 'node:module'
import os from 'node:os'
import path from 'node:path'
import zlib from 'node:zlib'

import { Arch, MacPackager, Packager, Platform, PublishManager } from 'app-builder-lib'
import { buildBlockMap, createBlockmap, validateConfiguration } from 'app-builder-lib/internal'
import jsYaml from 'js-yaml'
import { afterEach, expect, test, vi } from 'vitest'

import { createMacSigner } from './mac-sign.mjs'
import notarize, {
  COMBINED_NOTARY_BUDGET_MS,
  DMG_VERIFY_RESERVE_MS,
  clearDeferredAppNotarizations,
  isSinglePassNotarize,
  submitAndStaple,
  validateStapled
} from './notarize.mjs'
import notarizeDmg, { resolveDmgSigningIdentity } from './notarize-dmg.mjs'
import waitForAppStaple from './wait-for-app-staple.mjs'

const require = createRequire(import.meta.url)
const desktopDir = path.resolve(import.meta.dirname, '..')
const builderConfig = require(path.join(desktopDir, 'electron-builder.config.cjs'))

const IDENTITY_HASH = '0123456789ABCDEF0123456789ABCDEF01234567'
const SECOND_IDENTITY_HASH = 'FEDCBA9876543210FEDCBA9876543210FEDCBA98'
const IDENTITY_LIST = `  1) ${IDENTITY_HASH} "Developer ID Application: Nous Research (TEAM123456)"\n  1 valid identities found\n`
const TWO_IDENTITY_LIST =
  `  1) ${IDENTITY_HASH} "Developer ID Application: Other Org (OTHER12345)"\n` +
  `  2) ${SECOND_IDENTITY_HASH} "Developer ID Application: Nous Research (TEAM123456)"\n` +
  '  2 valid identities found\n'
const SUBMISSION_ID = '00000000-0000-4000-8000-000000000042'
const DMG_SUBMISSION_ID = '00000000-0000-4000-8000-000000000043'
const NOTARY_TIMEOUT = `Error: HTTPError(statusCode: nil, error: Error Domain=NSURLErrorDomain Code=-1001 "The request timed out." UserInfo={NSErrorFailingURLStringKey=https://appstoreconnect.apple.com/notary/v2/submissions/${SUBMISSION_ID}?})`
const SWIFT_CONNECT_TIMEOUT = 'Error: HTTPClientError.connectTimeout'
const CONNECTION_LOST = 'error is Error Domain=NSURLErrorDomain Code=-1005 "The network connection was lost."\nThe staple and validate action failed! Error 68.'
const MISSING_TICKET = Object.assign(
  new Error('CloudKit query for Hermes.dmg failed due to "Record not found".\nThe staple and validate action failed! Error 65.'),
  { code: 65 }
)

/** @type {string[]} */
const roots = []
afterEach(() => {
  clearDeferredAppNotarizations()
  for (const root of roots.splice(0)) fs.rmSync(root, { recursive: true, force: true })
})

function sha512Base64(bytes) {
  return createHash('sha512').update(bytes).digest('base64')
}

async function createBuilderFixture({
  keychainFile,
  platformOptions = { sign: () => {} },
  preStapleBytes = Buffer.from('udif-dmg-unsigned-payload-'.repeat(600))
} = {}) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-dmg-notarize-'))
  roots.push(root)
  const effectiveKeychain = keychainFile === undefined ? path.join(root, 'builder.keychain') : keychainFile
  const outDir = path.join(root, 'release')
  fs.mkdirSync(outDir, { recursive: true })
  fs.writeFileSync(
    path.join(root, 'package.json'),
    JSON.stringify({ name: 'hermes-fixture', version: '1.2.3', description: 'fixture', author: 'Test' })
  )

  const info = new Packager({
    projectDir: root,
    config: {
      appId: 'ai.hermes.fixture',
      productName: 'Hermes Fixture',
      directories: { output: outDir },
      mac: {
        publish: [{ provider: 'generic', url: 'https://updates.example/releases/darwin/stable/', channel: 'stable' }]
      }
    }
  })
  await info.validateConfig()
  info._appInfo = new (await import('app-builder-lib')).AppInfo(info, null)

  const publishManager = new PublishManager(info, { publish: 'never' })
  const packager = new MacPackager(info)
  Object.assign(packager.platformSpecificBuildOptions, platformOptions)
  packager.codeSigningInfo = { value: Promise.resolve({ keychainFile: effectiveKeychain }) }

  const dmgPath = path.join(outDir, 'HermesBundled-1.2.3-mac-arm64.dmg')
  const zipPath = path.join(outDir, 'HermesBundled-1.2.3-mac-arm64.zip')
  fs.writeFileSync(dmgPath, preStapleBytes)
  fs.writeFileSync(zipPath, Buffer.from('signed-app-zip-bytes'))

  const dmgTarget = { name: 'dmg', outDir, options: {} }
  const zipTarget = { name: 'zip', outDir, options: {} }
  const keyFile = path.join(root, 'api-key.p8')
  fs.writeFileSync(keyFile, 'test-key-file')

  return {
    root,
    outDir,
    keychainFile: effectiveKeychain,
    info,
    publishManager,
    packager,
    dmgPath,
    zipPath,
    dmgTarget,
    zipTarget,
    preStapleBytes,
    signedEnv: {
      APPLE_API_KEY: keyFile,
      APPLE_API_KEY_ID: 'KEY123',
      APPLE_API_ISSUER: 'ISSUER456'
    }
  }
}

/** Sign the fixture's app through createMacSigner, as electron-builder does before afterSign and the DMG hook. */
async function signAppWith(f, identity = IDENTITY_HASH) {
  const appPath = path.join(f.outDir, 'Hermes Fixture.app')
  fs.mkdirSync(path.join(appPath, 'Contents', 'Resources', 'agent-payload'), { recursive: true })
  const signer = createMacSigner(
    { hardenedRuntime: true, entitlements: 'ent.plist', entitlementsInherit: 'ent.plist', ignore: () => false },
    { env: {}, sign: vi.fn(async () => {}) }
  )
  await signer(
    { app: appPath, platform: 'darwin', type: 'distribution', identity, keychain: f.keychainFile },
    Object.assign(f.packager, { helper: { getOptionsForFile: async () => () => ({}) } })
  )
}

test('signed and notarized DMG signs with timestamp, retries notary/stapler/validate, verifies Gatekeeper, and updates blockmap and stable-mac.yml to post-staple bytes', async () => {
  const f = await createBuilderFixture()
  await signAppWith(f)
  const signedTrailer = Buffer.from('\n--CODESIGN-CMS-TIMESTAMP-SIGNATURE--')
  const ticketTrailer = Buffer.from('\n--APPLE-NOTARIZATION-STAPLED-TICKET--')
  const calls = []
  let waitCalls = 0
  let stapleCalls = 0
  let validateCalls = 0
  let elapsed = 0

  const run = vi.fn(async (command, args) => {
    calls.push([command, ...args])
    if (command === 'security') return { stdout: IDENTITY_LIST, stderr: '' }
    if (command === 'codesign' && args.includes('--sign')) {
      fs.appendFileSync(args.at(-1), signedTrailer)
      return { stdout: '', stderr: '' }
    }
    if (command === 'codesign' && args.includes('--verify')) {
      return { stdout: '', stderr: '' }
    }
    if (command === 'xcrun' && args[0] === 'notarytool' && args[1] === 'submit') {
      return { stdout: JSON.stringify({ id: SUBMISSION_ID, message: 'Successfully uploaded file' }), stderr: '' }
    }
    if (command === 'xcrun' && args[0] === 'notarytool' && args[1] === 'wait') {
      waitCalls += 1
      if (waitCalls === 1) {
        elapsed += 60_000
        throw Object.assign(new Error(NOTARY_TIMEOUT), { code: 1, stderr: NOTARY_TIMEOUT })
      }
      return { stdout: JSON.stringify({ id: SUBMISSION_ID, status: 'Accepted' }), stderr: '' }
    }
    if (command === 'xcrun' && args[0] === 'stapler' && args[1] === 'staple') {
      stapleCalls += 1
      if (stapleCalls === 1) throw MISSING_TICKET
      if (stapleCalls === 2) throw Object.assign(new Error(CONNECTION_LOST), { code: 68 })
      fs.appendFileSync(args.at(-1), ticketTrailer)
      return { stdout: 'The staple and validate action worked!', stderr: '' }
    }
    if (command === 'xcrun' && args[0] === 'stapler' && args[1] === 'validate') {
      validateCalls += 1
      if (validateCalls === 1) throw Object.assign(new Error(CONNECTION_LOST), { code: 68 })
      return { stdout: 'The validate action worked!', stderr: '' }
    }
    if (command === 'spctl') {
      return { stdout: '', stderr: `${f.dmgPath}: accepted\nsource=Notarized Developer ID\n` }
    }
    throw new Error(`Unexpected command: ${command} ${args.join(' ')}`)
  })
  const sleep = vi.fn(async ms => {
    elapsed += ms
  })
  const log = vi.fn()

  f.info.eventEmitter.on(
    'artifactBuildCompleted',
    event => notarizeDmg(event, { run, env: f.signedEnv, sleep, log, now: () => elapsed }),
    'user'
  )

  const preStapleUpdateInfo = await createBlockmap(f.dmgPath, f.dmgTarget, f.packager, path.basename(f.dmgPath))
  expect(preStapleUpdateInfo.size).toBe(f.preStapleBytes.length)

  await f.packager.emitArtifactBuildCompleted({
    file: f.dmgPath,
    safeArtifactName: path.basename(f.dmgPath),
    target: f.dmgTarget,
    arch: Arch.arm64,
    packager: f.packager,
    isWriteUpdateInfo: true,
    updateInfo: preStapleUpdateInfo
  })
  const zipUpdateInfo = await createBlockmap(f.zipPath, f.zipTarget, f.packager, path.basename(f.zipPath))
  await f.packager.emitArtifactBuildCompleted({
    file: f.zipPath,
    safeArtifactName: path.basename(f.zipPath),
    target: f.zipTarget,
    arch: Arch.arm64,
    packager: f.packager,
    isWriteUpdateInfo: true,
    updateInfo: zipUpdateInfo
  })
  await f.publishManager.awaitTasks()

  const finalBytes = fs.readFileSync(f.dmgPath)
  expect(finalBytes.equals(Buffer.concat([f.preStapleBytes, signedTrailer, ticketTrailer]))).toBe(true)

  expect(calls.filter(c => c[0] === 'ditto')).toHaveLength(0)
  expect(calls).toContainEqual([
    'codesign', '--force', '--sign', IDENTITY_HASH, '--timestamp', '--verbose', '--keychain', f.keychainFile, f.dmgPath
  ])
  expect(calls.filter(c => c[0] === 'codesign' && c[1] === '--verify' && c[2] === '--verbose=2' && c[3] === f.dmgPath)).toHaveLength(2)
  const submitCalls = calls.filter(c => c[0] === 'xcrun' && c[1] === 'notarytool' && c[2] === 'submit')
  expect(submitCalls).toHaveLength(1)
  expect(submitCalls[0]).not.toContain('--wait')
  expect(submitCalls[0]).not.toContain('--timeout')
  expect(calls.filter(c => c[0] === 'xcrun' && c[1] === 'notarytool' && c[2] === 'wait' && c[3] === SUBMISSION_ID)).toHaveLength(2)
  expect(stapleCalls).toBe(3)
  expect(validateCalls).toBe(2)
  expect(calls).toContainEqual(['spctl', '-a', '-vv', '-t', 'open', '--context', 'context:primary-signature', f.dmgPath])

  const blockmap = JSON.parse(zlib.gunzipSync(fs.readFileSync(`${f.dmgPath}.blockmap`)).toString('utf8'))
  const coveredBytes = blockmap.files[0].sizes.reduce((sum, n) => sum + n, 0)
  expect(coveredBytes).toBe(finalBytes.length)
  expect(coveredBytes).not.toBe(f.preStapleBytes.length)
  const freshBlockmapPath = path.join(f.root, 'fresh.blockmap')
  const fresh = await buildBlockMap(f.dmgPath, 'gzip', freshBlockmapPath)
  expect(fs.readFileSync(`${f.dmgPath}.blockmap`).equals(fs.readFileSync(freshBlockmapPath))).toBe(true)

  const feed = jsYaml.load(fs.readFileSync(path.join(f.outDir, 'stable-mac.yml'), 'utf8'))
  const dmgEntry = feed.files.find(entry => entry.url === path.basename(f.dmgPath))
  expect(dmgEntry).toBeDefined()
  expect(dmgEntry.size).toBe(finalBytes.length)
  expect(dmgEntry.sha512).toBe(sha512Base64(finalBytes))
  expect(dmgEntry.sha512).toBe(fresh.sha512)
  expect(dmgEntry.sha512).not.toBe(sha512Base64(f.preStapleBytes))
  expect(feed.files[0].url).toBe(path.basename(f.zipPath))
})

test('signed local build without Apple notary credentials signs DMG and refreshes blockmap/updateInfo without notarizing', async () => {
  const f = await createBuilderFixture()
  await signAppWith(f)
  const signedTrailer = Buffer.from('\n--LOCAL-SIGN-ONLY--')
  const calls = []
  const run = vi.fn(async (command, args) => {
    calls.push([command, ...args])
    if (command === 'security') return { stdout: IDENTITY_LIST, stderr: '' }
    if (command === 'codesign' && args.includes('--sign')) {
      fs.appendFileSync(args.at(-1), signedTrailer)
    }
    return { stdout: '', stderr: '' }
  })
  const updateInfo = await createBlockmap(f.dmgPath, f.dmgTarget, f.packager, path.basename(f.dmgPath))
  await notarizeDmg(
    {
      file: f.dmgPath,
      target: f.dmgTarget,
      packager: f.packager,
      isWriteUpdateInfo: true,
      updateInfo
    },
    { run, env: {}, sleep: vi.fn(), log: vi.fn() }
  )
  const signedBytes = fs.readFileSync(f.dmgPath)
  expect(signedBytes.equals(Buffer.concat([f.preStapleBytes, signedTrailer]))).toBe(true)
  expect(calls.some(c => c[0] === 'xcrun')).toBe(false)
  expect(calls.some(c => c[0] === 'spctl')).toBe(false)
  expect(updateInfo.size).toBe(signedBytes.length)
  expect(updateInfo.sha512).toBe(sha512Base64(signedBytes))
  const blockmap = JSON.parse(zlib.gunzipSync(fs.readFileSync(`${f.dmgPath}.blockmap`)).toString('utf8'))
  expect(blockmap.files[0].sizes.reduce((sum, n) => sum + n, 0)).toBe(signedBytes.length)
})

test('unsigned local builds skip outer DMG signing even when valid Developer ID certificates exist in the keychain', async () => {
  const cases = [
    { name: 'CSC_IDENTITY_AUTO_DISCOVERY=false', env: { CSC_IDENTITY_AUTO_DISCOVERY: 'false' }, platformOptions: {}, keychainFile: null, stdout: TWO_IDENTITY_LIST },
    { name: 'mac.sign=null', env: {}, platformOptions: { sign: null }, keychainFile: null, stdout: TWO_IDENTITY_LIST },
    { name: 'mac.sign.identity=null', env: {}, platformOptions: { sign: { identity: null } }, keychainFile: null, stdout: TWO_IDENTITY_LIST },
    { name: 'ad-hoc CSC_NAME=-', env: { CSC_NAME: '-' }, platformOptions: {}, keychainFile: null, stdout: TWO_IDENTITY_LIST },
    { name: 'no Developer ID in default keychain', env: {}, platformOptions: {}, keychainFile: null, stdout: '  0 valid identities found\n' }
  ]
  for (const scenario of cases) {
    const f = await createBuilderFixture({ keychainFile: scenario.keychainFile, platformOptions: scenario.platformOptions })
    const run = vi.fn(async command => {
      if (command === 'security') return { stdout: scenario.stdout, stderr: '' }
      throw new Error(`Unexpected command for ${scenario.name}: ${command}`)
    })
    await notarizeDmg(
      { file: f.dmgPath, target: f.dmgTarget, packager: f.packager, isWriteUpdateInfo: true, updateInfo: { size: f.preStapleBytes.length, sha512: sha512Base64(f.preStapleBytes) } },
      { run, env: scenario.env, sleep: vi.fn(), log: vi.fn() }
    )
    expect(fs.readFileSync(f.dmgPath).equals(f.preStapleBytes), scenario.name).toBe(true)
    if (scenario.stdout === TWO_IDENTITY_LIST) {
      expect(run, scenario.name).not.toHaveBeenCalled()
    } else {
      expect(run.mock.calls.every(([cmd]) => cmd === 'security'), scenario.name).toBe(true)
    }
  }
})

test('DMG reuses the exact identity and keychain recorded by createMacSigner when multiple certificates exist', async () => {
  const f = await createBuilderFixture()
  const appPath = path.join(f.outDir, 'Hermes Fixture.app')
  fs.mkdirSync(path.join(appPath, 'Contents', 'Resources', 'agent-payload'), { recursive: true })
  const signer = createMacSigner(
    { hardenedRuntime: true, entitlements: 'ent.plist', entitlementsInherit: 'ent.plist', ignore: () => false },
    { env: {}, sign: vi.fn(async () => {}) }
  )
  await signer(
    { app: appPath, platform: 'darwin', type: 'distribution', identity: SECOND_IDENTITY_HASH, keychain: f.keychainFile },
    Object.assign(f.packager, { helper: { getOptionsForFile: async () => () => ({}) } })
  )

  const calls = []
  const run = vi.fn(async (command, args) => {
    calls.push([command, ...args])
    if (command === 'security') throw new Error('DMG hook must not re-query security find-identity after app signing')
    if (command === 'xcrun' && args[0] === 'notarytool') {
      return { stdout: JSON.stringify({ id: SUBMISSION_ID, status: 'Accepted' }), stderr: '' }
    }
    return { stdout: '', stderr: '' }
  })

  await notarizeDmg(
    { file: f.dmgPath, target: f.dmgTarget, packager: f.packager },
    { run, env: f.signedEnv, sleep: vi.fn(), log: vi.fn() }
  )
  expect(calls.some(c => c[0] === 'security')).toBe(false)
  expect(calls).toContainEqual([
    'codesign', '--force', '--sign', SECOND_IDENTITY_HASH, '--timestamp', '--verbose', '--keychain', f.keychainFile, f.dmgPath
  ])
})

test('DMG notarization shares the remaining combined budget after app notarization and reserves verify headroom', async () => {
  const f = await createBuilderFixture()
  await signAppWith(f)
  const appOutDir = path.join(f.root, 'mac-arm64')
  fs.mkdirSync(path.join(appOutDir, `${f.packager.appInfo.productFilename}.app`), { recursive: true })
  let elapsed = 0
  const calls = []
  const run = vi.fn(async (command, args) => {
    calls.push([command, ...args])
    if (command === 'security') return { stdout: IDENTITY_LIST, stderr: '' }
    if (command === 'xcrun' && args[0] === 'notarytool' && args[1] === 'submit') {
      const id = args[2].endsWith('.zip') ? SUBMISSION_ID : DMG_SUBMISSION_ID
      return { stdout: JSON.stringify({ id, message: 'Successfully uploaded file' }), stderr: '' }
    }
    if (command === 'xcrun' && args[0] === 'notarytool' && args[1] === 'wait') {
      if (args[2] === SUBMISSION_ID) {
        elapsed += 210 * 60 * 1000
      }
      return { stdout: JSON.stringify({ id: args[2], status: 'Accepted' }), stderr: '' }
    }
    return { stdout: '', stderr: '' }
  })

  await notarize(
    { electronPlatformName: 'darwin', appOutDir, packager: f.packager },
    { run, env: f.signedEnv, sleep: vi.fn(), log: vi.fn(), now: () => elapsed }
  )
  await notarizeDmg(
    { file: f.dmgPath, target: f.dmgTarget, packager: f.packager },
    { run, env: f.signedEnv, sleep: vi.fn(), log: vi.fn(), now: () => elapsed }
  )

  const dmgSubmit = calls.find(c => c[0] === 'xcrun' && c[1] === 'notarytool' && c[2] === 'submit' && c[3] === f.dmgPath)
  const dmgWait = calls.find(c => c[0] === 'xcrun' && c[1] === 'notarytool' && c[2] === 'wait' && c[3] === DMG_SUBMISSION_ID)
  const expectedSeconds = Math.ceil((COMBINED_NOTARY_BUDGET_MS - 210 * 60 * 1000 - DMG_VERIFY_RESERVE_MS) / 1000)
  expect(dmgSubmit).not.toContain('--wait')
  expect(dmgSubmit).not.toContain('--timeout')
  expect(dmgWait[dmgWait.indexOf('--timeout') + 1]).toBe(`${expectedSeconds}s`)

  elapsed = COMBINED_NOTARY_BUDGET_MS - DMG_VERIFY_RESERVE_MS
  const exhaustedRun = vi.fn(async command => {
    if (command === 'security') return { stdout: IDENTITY_LIST, stderr: '' }
    if (command === 'xcrun') throw new Error('notarytool must not run when combined budget is exhausted')
    return { stdout: '', stderr: '' }
  })
  await expect(
    notarizeDmg(
      { file: f.dmgPath, target: f.dmgTarget, packager: f.packager },
      { run: exhaustedRun, env: f.signedEnv, sleep: vi.fn(), log: vi.fn(), now: () => elapsed }
    )
  ).rejects.toThrow(/exceeded the wait budget/)
})

test('a build electron-builder left unsigned never signs its DMG with another keychain certificate', async () => {
  const cases = [
    { name: 'default keychain, no notary credentials', keychainFile: null, env: {}, expected: 'unsigned' },
    { name: 'default keychain, notary credentials', keychainFile: null, env: 'signed', expected: /without a Developer ID Application signing identity/ },
    { name: 'CSC_LINK keychain', keychainFile: undefined, env: {}, expected: /electron-builder did not sign the app/ }
  ]
  for (const scenario of cases) {
    const f = await createBuilderFixture({ keychainFile: scenario.keychainFile })
    const run = vi.fn(async command => {
      if (command === 'security') return { stdout: TWO_IDENTITY_LIST, stderr: '' }
      return { stdout: '', stderr: '' }
    })
    const done = notarizeDmg(
      { file: f.dmgPath, target: f.dmgTarget, packager: f.packager },
      { run, env: scenario.env === 'signed' ? f.signedEnv : scenario.env, sleep: vi.fn(), log: vi.fn() }
    )
    if (scenario.expected === 'unsigned') {
      await done
    } else {
      await expect(done, scenario.name).rejects.toThrow(scenario.expected)
    }
    expect(run.mock.calls.some(([command]) => command === 'codesign'), scenario.name).toBe(false)
    expect(fs.readFileSync(f.dmgPath).equals(f.preStapleBytes), scenario.name).toBe(true)
  }
})

test('a recorded app signature signs the DMG even when the signing settings would skip an unsigned build', async () => {
  for (const env of [{ CSC_IDENTITY_AUTO_DISCOVERY: 'false' }, { CSC_NAME: '-' }]) {
    const name = JSON.stringify(env)
    const f = await createBuilderFixture()
    await signAppWith(f)
    const calls = []
    const run = vi.fn(async (command, args) => {
      calls.push([command, ...args])
      if (command === 'xcrun' && args[0] === 'notarytool') {
        return { stdout: JSON.stringify({ id: SUBMISSION_ID, status: 'Accepted' }), stderr: '' }
      }
      return { stdout: '', stderr: '' }
    })
    await notarizeDmg(
      { file: f.dmgPath, target: f.dmgTarget, packager: f.packager },
      { run, env: { ...f.signedEnv, ...env }, sleep: vi.fn(), log: vi.fn() }
    )
    expect(calls, name).toContainEqual([
      'codesign', '--force', '--sign', IDENTITY_HASH, '--timestamp', '--verbose', '--keychain', f.keychainFile, f.dmgPath
    ])
    expect(calls.some(c => c[0] === 'xcrun' && c[1] === 'notarytool' && c[2] === 'submit'), name).toBe(true)
  }
})

test('the DMG notary budget also counts the packing and signing time before afterSign', async () => {
  const f = await createBuilderFixture()
  await signAppWith(f)
  const appOutDir = path.join(f.root, 'mac-arm64')
  fs.mkdirSync(path.join(appOutDir, `${f.packager.appInfo.productFilename}.app`), { recursive: true })
  let elapsed = 40 * 60 * 1000
  const calls = []
  const run = vi.fn(async (command, args) => {
    calls.push([command, ...args])
    if (command === 'xcrun' && args[0] === 'notarytool' && args[1] === 'submit') {
      const id = args[2].endsWith('.zip') ? SUBMISSION_ID : DMG_SUBMISSION_ID
      return { stdout: JSON.stringify({ id, message: 'Successfully uploaded file' }), stderr: '' }
    }
    if (command === 'xcrun' && args[0] === 'notarytool' && args[1] === 'wait') {
      if (args[2] === SUBMISSION_ID) elapsed += 210 * 60 * 1000
      return { stdout: JSON.stringify({ id: args[2], status: 'Accepted' }), stderr: '' }
    }
    return { stdout: '', stderr: '' }
  })
  const deps = { run, env: f.signedEnv, sleep: vi.fn(), log: vi.fn(), now: () => elapsed }

  await notarize({ electronPlatformName: 'darwin', appOutDir, packager: f.packager }, deps)
  await notarizeDmg({ file: f.dmgPath, target: f.dmgTarget, packager: f.packager }, deps)

  const dmgSubmit = calls.find(c => c[0] === 'xcrun' && c[1] === 'notarytool' && c[2] === 'submit' && c[3] === f.dmgPath)
  const dmgWait = calls.find(c => c[0] === 'xcrun' && c[1] === 'notarytool' && c[2] === 'wait' && c[3] === DMG_SUBMISSION_ID)
  const expectedSeconds = Math.ceil((COMBINED_NOTARY_BUDGET_MS - 250 * 60 * 1000 - DMG_VERIFY_RESERVE_MS) / 1000)
  expect(dmgSubmit).not.toContain('--wait')
  expect(dmgSubmit).not.toContain('--timeout')
  expect(dmgWait[dmgWait.indexOf('--timeout') + 1]).toBe(`${expectedSeconds}s`)
})

test('non-DMG artifacts and non-darwin packagers are ignored', async () => {
  const f = await createBuilderFixture()
  const run = vi.fn()
  await notarizeDmg({ file: `${f.dmgPath}.blockmap`, target: f.dmgTarget, packager: f.packager }, { run, env: f.signedEnv })
  await notarizeDmg({ file: f.zipPath, target: f.zipTarget, packager: f.packager }, { run, env: f.signedEnv })
  await notarizeDmg(
    { file: f.dmgPath, target: f.dmgTarget, packager: { ...f.packager, platform: Platform.LINUX } },
    { run, env: f.signedEnv }
  )
  expect(run).not.toHaveBeenCalled()
})

test('APPLE_NOTARY_PROFILE auth signs, notarizes, staples, and verifies DMG with --keychain-profile', async () => {
  const f = await createBuilderFixture()
  await signAppWith(f)
  const calls = []
  const run = vi.fn(async (command, args) => {
    calls.push([command, ...args])
    if (command === 'security') return { stdout: IDENTITY_LIST, stderr: '' }
    if (command === 'xcrun' && args[0] === 'notarytool') {
      return { stdout: JSON.stringify({ id: SUBMISSION_ID, status: 'Accepted' }), stderr: '' }
    }
    return { stdout: '', stderr: '' }
  })
  await notarizeDmg(
    { file: f.dmgPath, target: f.dmgTarget, packager: f.packager },
    { run, env: { APPLE_NOTARY_PROFILE: 'release-notary-profile' }, sleep: vi.fn(), log: vi.fn() }
  )
  const submitCall = calls.find(c => c[0] === 'xcrun' && c[1] === 'notarytool' && c[2] === 'submit')
  const waitCall = calls.find(c => c[0] === 'xcrun' && c[1] === 'notarytool' && c[2] === 'wait')
  expect(submitCall).toEqual(expect.arrayContaining(['--keychain-profile', 'release-notary-profile', '--output-format', 'json']))
  expect(submitCall).not.toContain('--wait')
  expect(submitCall).not.toContain('--timeout')
  expect(waitCall).toEqual(expect.arrayContaining(['wait', SUBMISSION_ID, '--keychain-profile', 'release-notary-profile', '--timeout', '--output-format', 'json']))
  expect(calls).toContainEqual(['spctl', '-a', '-vv', '-t', 'open', '--context', 'context:primary-signature', f.dmgPath])
})

test('misconfigured signing or Gatekeeper/stapler validation failures fail loudly', async () => {
  const f = await createBuilderFixture({ keychainFile: null })
  const noIdentityRun = vi.fn(async () => ({ stdout: '  0 valid identities found\n', stderr: '' }))
  const inlineKey = '-----BEGIN PRIVATE KEY-----\ntest-inline-fixture\n-----END PRIVATE KEY-----'
  const beforeTempKeys = new Set(fs.readdirSync(os.tmpdir()).filter(n => n.startsWith('hermes-notary-')))
  await expect(
    notarizeDmg(
      { file: f.dmgPath, target: f.dmgTarget, packager: f.packager },
      {
        run: noIdentityRun,
        env: {
          APPLE_API_KEY: inlineKey,
          APPLE_API_KEY_ID: 'KEY123',
          APPLE_API_ISSUER: 'ISSUER456',
          CSC_IDENTITY_AUTO_DISCOVERY: 'false'
        },
        sleep: vi.fn(),
        log: vi.fn()
      }
    )
  ).rejects.toThrow(/without a Developer ID Application signing identity/)
  const afterTempKeys = new Set(fs.readdirSync(os.tmpdir()).filter(n => n.startsWith('hermes-notary-')))
  expect([...afterTempKeys].filter(n => !beforeTempKeys.has(n))).toEqual([])

  await expect(
    resolveDmgSigningIdentity(
      { codeSigningInfo: { value: Promise.resolve({ keychainFile: path.join(f.root, 'missing.keychain') }) } },
      { env: {} }
    )
  ).rejects.toThrow(/electron-builder did not sign the app/)

  for (const failAt of ['codesign-verify', 'stapler-validate-permanent', 'spctl']) {
    const f2 = await createBuilderFixture()
    await signAppWith(f2)
    const sleep = vi.fn()
    const run = vi.fn(async (command, args) => {
      if (command === 'security') return { stdout: IDENTITY_LIST, stderr: '' }
      if (command === 'codesign' && args.includes('--verify') && failAt === 'codesign-verify') {
        throw new Error('code object is not signed at all')
      }
      if (command === 'xcrun' && args[0] === 'notarytool') {
        return { stdout: JSON.stringify({ id: SUBMISSION_ID, status: 'Accepted' }), stderr: '' }
      }
      if (command === 'xcrun' && args[0] === 'stapler' && args[1] === 'validate' && failAt === 'stapler-validate-permanent') {
        throw Object.assign(new Error('The validate action failed! Error 65.'), { code: 65 })
      }
      if (command === 'spctl' && failAt === 'spctl') {
        throw Object.assign(new Error(`${f2.dmgPath}: rejected`), { code: 3 })
      }
      return { stdout: '', stderr: '' }
    })
    await expect(
      notarizeDmg(
        { file: f2.dmgPath, target: f2.dmgTarget, packager: f2.packager },
        { run, env: f2.signedEnv, sleep, log: vi.fn() }
      ),
      failAt
    ).rejects.toThrow()
    expect(sleep, failAt).not.toHaveBeenCalled()
  }
})

test('electron-builder config keeps dmg.sign off and validates artifactBuildCompleted against app-builder-lib schema', async () => {
  expect(builderConfig.dmg?.sign).not.toBe(true)
  await expect(
    validateConfiguration({
      ...builderConfig,
      afterSign: 'scripts/notarize.mjs',
      artifactBuildStarted: 'scripts/wait-for-app-staple.mjs',
      artifactBuildCompleted: 'scripts/notarize-dmg.mjs'
    })
  ).resolves.toBeUndefined()
})

test.runIf(process.platform === 'darwin')('macOS builder config wires afterSign, zip wait, and outer DMG hooks', () => {
  expect(builderConfig.afterSign).toBe('scripts/notarize.mjs')
  expect(builderConfig.artifactBuildStarted).toBe('scripts/wait-for-app-staple.mjs')
  expect(builderConfig.artifactBuildCompleted).toBe('scripts/notarize-dmg.mjs')
})

test('pre-connect HTTPClientError.connectTimeout and NSURLError connect/DNS failures on submit retry and then run wait <id>', async () => {
  const f = await createBuilderFixture()
  await signAppWith(f)
  const calls = []
  let submitAttempts = 0
  let elapsed = 0
  const run = vi.fn(async (command, args) => {
    calls.push([command, ...args])
    if (command === 'xcrun' && args[0] === 'notarytool' && args[1] === 'submit') {
      submitAttempts += 1
      if (submitAttempts === 1) {
        elapsed += 13_000
        throw Object.assign(new Error(SWIFT_CONNECT_TIMEOUT), { code: 1, stderr: SWIFT_CONNECT_TIMEOUT })
      }
      if (submitAttempts === 2) {
        throw Object.assign(new Error('Error Domain=NSURLErrorDomain Code=-1004 "Could not connect to the server."'), { code: 1 })
      }
      return { stdout: JSON.stringify({ id: SUBMISSION_ID, message: 'Successfully uploaded file' }), stderr: '' }
    }
    if (command === 'xcrun' && args[0] === 'notarytool' && args[1] === 'wait') {
      return { stdout: JSON.stringify({ id: SUBMISSION_ID, status: 'Accepted' }), stderr: '' }
    }
    return { stdout: '', stderr: '' }
  })
  const sleep = vi.fn(async ms => {
    elapsed += ms
  })

  await notarizeDmg(
    { file: f.dmgPath, target: f.dmgTarget, packager: f.packager },
    { run, env: f.signedEnv, sleep, log: vi.fn(), now: () => elapsed }
  )

  const submitCalls = calls.filter(c => c[0] === 'xcrun' && c[1] === 'notarytool' && c[2] === 'submit')
  const waitCalls = calls.filter(c => c[0] === 'xcrun' && c[1] === 'notarytool' && c[2] === 'wait')
  expect(submitCalls).toHaveLength(3)
  for (const call of submitCalls) {
    expect(call).not.toContain('--wait')
    expect(call).not.toContain('--timeout')
    expect(call).toEqual(expect.arrayContaining(['--output-format', 'json']))
  }
  expect(waitCalls).toHaveLength(1)
  expect(waitCalls[0][3]).toBe(SUBMISSION_ID)
  expect(waitCalls[0]).toEqual(expect.arrayContaining(['--timeout', '--output-format', 'json']))
  expect(sleep.mock.calls.map(([ms]) => ms)).toEqual([15000, 30000])

  const preconnectErrors = [
    SWIFT_CONNECT_TIMEOUT,
    'AsyncHTTPClient.HTTPClientError.cannotConnectToHost',
    'Error: HTTPClientError.notConnectedToInternet',
    'Error: HTTPClientError.dnsLookupFailed',
    'Error: HTTPClientError.getConnectionFromPoolTimeout',
    'Error Domain=NSURLErrorDomain Code=-1003 "A server with the specified hostname could not be found."',
    'Error Domain=NSURLErrorDomain Code=-1004 "Could not connect to the server."',
    'Error Domain=NSURLErrorDomain Code=-1006 "The DNS lookup failed."',
    'Error Domain=NSURLErrorDomain Code=-1009 "The Internet connection appears to be offline."'
  ]
  for (const message of preconnectErrors) {
    let attempts = 0
    const seen = []
    const retryRun = vi.fn(async (command, args) => {
      seen.push([command, ...args])
      if (command === 'xcrun' && args[0] === 'notarytool' && args[1] === 'submit') {
        if (++attempts === 1) throw Object.assign(new Error(message), { code: 1, stderr: message })
        return { stdout: JSON.stringify({ id: SUBMISSION_ID, message: 'Successfully uploaded file' }), stderr: '' }
      }
      if (command === 'xcrun' && args[0] === 'notarytool' && args[1] === 'wait') {
        return { stdout: JSON.stringify({ id: SUBMISSION_ID, status: 'Accepted' }), stderr: '' }
      }
      return { stdout: '', stderr: '' }
    })
    const retrySleep = vi.fn(async () => {})
    await submitAndStaple('archive.dmg', 'archive.dmg', ['--keychain-profile', 'p'], {
      run: retryRun,
      sleep: retrySleep,
      log: vi.fn(),
      now: () => 0
    })
    expect(seen.filter(c => c[2] === 'submit'), message).toHaveLength(2)
    expect(seen.filter(c => c[2] === 'wait' && c[3] === SUBMISSION_ID), message).toHaveLength(1)
    expect(retrySleep.mock.calls.map(([ms]) => ms), message).toEqual([15000])
  }
})

test('transient Swift HTTPClientError drops during wait, staple, and validate resume without re-submitting', async () => {
  const waitDrops = [
    'Error: HTTPClientError.connectTimeout',
    'Error: HTTPClientError.readTimeout',
    'Error: HTTPClientError.deadlineExceeded',
    'Error: HTTPClientError.remoteConnectionClosed',
    'Error: HTTPClientError.networkConnectionLost',
    'Error: HTTPClientError.cannotConnectToHost',
    'Error: HTTPClientError.notConnectedToInternet',
    'Error: HTTPClientError.dnsLookupFailed',
    'Error: HTTPClientError.timedOut',
    'Error: HTTPClientError.getConnectionFromPoolTimeout'
  ]
  const calls = []
  let waitIndex = 0
  let stapleAttempts = 0
  let validateAttempts = 0
  let elapsed = 0
  const run = vi.fn(async (command, args) => {
    calls.push([command, ...args])
    if (command === 'xcrun' && args[0] === 'notarytool' && args[1] === 'submit') {
      return { stdout: JSON.stringify({ id: SUBMISSION_ID, message: 'Successfully uploaded file' }), stderr: '' }
    }
    if (command === 'xcrun' && args[0] === 'notarytool' && args[1] === 'wait') {
      if (waitIndex < waitDrops.length) {
        elapsed += 30_000
        const errText = waitDrops[waitIndex++]
        throw Object.assign(new Error(errText), { code: 1, stderr: errText })
      }
      return { stdout: JSON.stringify({ id: SUBMISSION_ID, status: 'Accepted' }), stderr: '' }
    }
    if (command === 'xcrun' && args[0] === 'stapler' && args[1] === 'staple') {
      if (++stapleAttempts === 1) throw Object.assign(new Error('Error: HTTPClientError.connectTimeout'), { code: 68 })
      if (stapleAttempts === 2) throw Object.assign(new Error('Error: HTTPClientError.readTimeout'), { code: 68 })
      return { stdout: 'The staple and validate action worked!', stderr: '' }
    }
    if (command === 'xcrun' && args[0] === 'stapler' && args[1] === 'validate') {
      if (++validateAttempts === 1) throw Object.assign(new Error('Error: HTTPClientError.networkConnectionLost'), { code: 68 })
      return { stdout: 'The validate action worked!', stderr: '' }
    }
    throw new Error(`Unexpected command: ${command} ${args.join(' ')}`)
  })
  const sleep = vi.fn(async ms => {
    elapsed += ms
  })

  const { id, deadline } = await submitAndStaple('archive.dmg', 'archive.dmg', ['--keychain-profile', 'p'], {
    run,
    sleep,
    log: vi.fn(),
    now: () => elapsed
  })
  await validateStapled('archive.dmg', { run, sleep, log: vi.fn(), now: () => elapsed, deadline })

  expect(id).toBe(SUBMISSION_ID)
  expect(calls.filter(c => c[2] === 'submit')).toHaveLength(1)
  const waitCalls = calls.filter(c => c[2] === 'wait')
  expect(waitCalls).toHaveLength(waitDrops.length + 1)
  expect(waitCalls.every(c => c[3] === SUBMISSION_ID)).toBe(true)
  const timeouts = waitCalls.map(c => Number.parseInt(c[c.indexOf('--timeout') + 1], 10))
  for (let i = 1; i < timeouts.length; i++) {
    expect(timeouts[i]).toBeLessThan(timeouts[i - 1])
  }
  expect(stapleAttempts).toBe(3)
  expect(validateAttempts).toBe(2)
})

test('non-transient errors and mid-upload NSURLError/HTTPClientError failures on submit fail fast without re-submitting', async () => {
  const submitFailFast = [
    'Error: HTTPClientError.invalidURL',
    'Error: authentication failed (401)',
    'Error: HTTPClientError.readTimeout',
    'Error: HTTPClientError.deadlineExceeded',
    'Error: HTTPClientError.remoteConnectionClosed',
    'Error: HTTPClientError.networkConnectionLost',
    'Error: HTTPClientError.timedOut',
    'Error Domain=NSURLErrorDomain Code=-1005 "The network connection was lost."',
    'Error Domain=NSURLErrorDomain Code=-1001 "The request timed out."'
  ]
  for (const message of submitFailFast) {
    const calls = []
    const run = vi.fn(async (command, args) => {
      calls.push([command, ...args])
      throw Object.assign(new Error(message), { code: 1, stderr: message })
    })
    const sleep = vi.fn(async () => {})
    await expect(
      submitAndStaple('archive.dmg', 'archive.dmg', ['--keychain-profile', 'p'], {
        run,
        sleep,
        log: vi.fn(),
        now: () => 0
      }),
      message
    ).rejects.toThrow(message)
    expect(calls.filter(c => c[2] === 'submit'), message).toHaveLength(1)
    expect(calls.filter(c => c[2] === 'wait'), message).toHaveLength(0)
    expect(calls.filter(c => c[1] === 'stapler'), message).toHaveLength(0)
    expect(sleep, message).not.toHaveBeenCalled()
  }

  for (const waitCase of ['invalid-url', 'auth', 'rejected-zero', 'rejected-nonzero']) {
    const calls = []
    const run = vi.fn(async (command, args) => {
      calls.push([command, ...args])
      if (command === 'xcrun' && args[0] === 'notarytool' && args[1] === 'submit') {
        return { stdout: JSON.stringify({ id: SUBMISSION_ID, message: 'Successfully uploaded file' }), stderr: '' }
      }
      if (command === 'xcrun' && args[0] === 'notarytool' && args[1] === 'log') {
        return { stdout: '{"issues":[{"message":"unsigned binary"}]}', stderr: '' }
      }
      if (command === 'xcrun' && args[0] === 'notarytool' && args[1] === 'wait') {
        if (waitCase === 'invalid-url') throw Object.assign(new Error('Error: HTTPClientError.invalidURL'), { code: 1 })
        if (waitCase === 'auth') throw Object.assign(new Error('Error: Unable to authenticate'), { code: 1 })
        const stdout = JSON.stringify({ id: SUBMISSION_ID, status: 'Invalid' })
        if (waitCase === 'rejected-nonzero') throw Object.assign(new Error('wait failed'), { code: 1, stdout })
        return { stdout, stderr: '' }
      }
      throw new Error(`Unexpected command: ${command} ${args.join(' ')}`)
    })
    const sleep = vi.fn(async () => {})
    const err = await submitAndStaple('archive.dmg', 'archive.dmg', ['--keychain-profile', 'p'], {
      run,
      sleep,
      log: vi.fn(),
      now: () => 0
    }).catch(e => e)
    expect(err, waitCase).toBeInstanceOf(Error)
    expect(calls.filter(c => c[2] === 'submit'), waitCase).toHaveLength(1)
    expect(calls.filter(c => c[2] === 'wait'), waitCase).toHaveLength(1)
    expect(calls.filter(c => c[2] === 'log'), waitCase).toHaveLength(waitCase.startsWith('rejected') ? 1 : 0)
    expect(calls.filter(c => c[1] === 'stapler'), waitCase).toHaveLength(0)
    expect(sleep, waitCase).not.toHaveBeenCalled()
    if (waitCase.startsWith('rejected')) {
      expect(err.message, waitCase).toContain('unsigned binary')
    }
  }
})

test('pre-connect retry cap and overall deadline exhaustion fail cleanly', async () => {
  const capCalls = []
  let capElapsed = 0
  const capRun = vi.fn(async (command, args) => {
    capCalls.push([command, ...args])
    throw Object.assign(new Error(SWIFT_CONNECT_TIMEOUT), { code: 1, stderr: SWIFT_CONNECT_TIMEOUT })
  })
  const capSleep = vi.fn(async ms => {
    capElapsed += ms
  })
  await expect(
    submitAndStaple('archive.dmg', 'archive.dmg', ['--keychain-profile', 'p'], {
      run: capRun,
      sleep: capSleep,
      log: vi.fn(),
      now: () => capElapsed,
      waitBudgetMs: 60 * 60 * 1000
    })
  ).rejects.toThrow(/HTTPClientError\.connectTimeout/)
  expect(capCalls.filter(c => c[2] === 'submit')).toHaveLength(3)
  expect(capCalls.filter(c => c[2] === 'wait')).toHaveLength(0)
  expect(capSleep.mock.calls.map(([ms]) => ms)).toEqual([15000, 30000])

  const tightCalls = []
  const tightSleep = vi.fn(async () => {})
  await expect(
    submitAndStaple('archive.dmg', 'archive.dmg', ['--keychain-profile', 'p'], {
      run: vi.fn(async (command, args) => {
        tightCalls.push([command, ...args])
        throw Object.assign(new Error(SWIFT_CONNECT_TIMEOUT), { code: 1, stderr: SWIFT_CONNECT_TIMEOUT })
      }),
      sleep: tightSleep,
      log: vi.fn(),
      now: () => 0,
      waitBudgetMs: 10_000
    })
  ).rejects.toThrow(/HTTPClientError\.connectTimeout/)
  expect(tightCalls.filter(c => c[2] === 'submit')).toHaveLength(1)
  expect(tightSleep).not.toHaveBeenCalled()

  let sleepOverrun = 0
  await expect(
    submitAndStaple('archive.dmg', 'archive.dmg', ['--keychain-profile', 'p'], {
      run: vi.fn(async () => {
        throw Object.assign(new Error(SWIFT_CONNECT_TIMEOUT), { code: 1, stderr: SWIFT_CONNECT_TIMEOUT })
      }),
      sleep: vi.fn(async () => {
        sleepOverrun += 120_000
      }),
      log: vi.fn(),
      now: () => sleepOverrun,
      waitBudgetMs: 60_000
    })
  ).rejects.toThrow(/exceeded the wait budget/)

  let postSubmitElapsed = 0
  const postSubmitCalls = []
  await expect(
    submitAndStaple('archive.dmg', 'archive.dmg', ['--keychain-profile', 'p'], {
      run: vi.fn(async (command, args) => {
        postSubmitCalls.push([command, ...args])
        postSubmitElapsed += 60_000
        return { stdout: JSON.stringify({ id: SUBMISSION_ID, message: 'Successfully uploaded file' }), stderr: '' }
      }),
      sleep: vi.fn(),
      log: vi.fn(),
      now: () => postSubmitElapsed,
      waitBudgetMs: 60_000
    })
  ).rejects.toThrow(new RegExp(`Notarization ${SUBMISSION_ID} exceeded the wait budget`))
  expect(postSubmitCalls.filter(c => c[2] === 'submit')).toHaveLength(1)
  expect(postSubmitCalls.filter(c => c[2] === 'wait')).toHaveLength(0)

  let waitElapsed = 0
  const waitExhaustCalls = []
  const waitExhaustSleep = vi.fn(async ms => {
    waitElapsed += ms
  })
  await expect(
    submitAndStaple('archive.dmg', 'archive.dmg', ['--keychain-profile', 'p'], {
      run: vi.fn(async (command, args) => {
        waitExhaustCalls.push([command, ...args])
        if (args[1] === 'submit') {
          return { stdout: JSON.stringify({ id: SUBMISSION_ID, message: 'Successfully uploaded file' }), stderr: '' }
        }
        throw Object.assign(new Error('Error: HTTPClientError.readTimeout'), { code: 1 })
      }),
      sleep: waitExhaustSleep,
      log: vi.fn(),
      now: () => waitElapsed,
      waitBudgetMs: 50_000
    })
  ).rejects.toThrow(/HTTPClientError\.readTimeout/)
  expect(waitExhaustCalls.filter(c => c[2] === 'submit')).toHaveLength(1)
  expect(waitExhaustCalls.filter(c => c[2] === 'wait')).toHaveLength(3)
  expect(waitExhaustSleep.mock.calls.map(([ms]) => ms)).toEqual([15000, 30000])
})

test('empty, whitespace, non-string, or malformed JSON id from submit fails loudly without entering wait', async () => {
  const badOutputs = [
    { name: 'malformed JSON', stdout: 'not JSON', pattern: /Invalid notarytool submit response/ },
    { name: 'empty stdout', stdout: '', pattern: /Invalid notarytool submit response/ },
    { name: 'null JSON', stdout: 'null', pattern: /Incomplete notarytool submit response/ },
    { name: 'missing id', stdout: JSON.stringify({ message: 'Successfully uploaded file' }), pattern: /Incomplete notarytool submit response/ },
    { name: 'empty id', stdout: JSON.stringify({ id: '' }), pattern: /Incomplete notarytool submit response/ },
    { name: 'whitespace id', stdout: JSON.stringify({ id: '   ' }), pattern: /Incomplete notarytool submit response/ },
    { name: 'numeric id', stdout: JSON.stringify({ id: 12345 }), pattern: /Incomplete notarytool submit response/ }
  ]
  for (const { name, stdout, pattern } of badOutputs) {
    const calls = []
    const sleep = vi.fn(async () => {})
    const run = vi.fn(async (command, args) => {
      calls.push([command, ...args])
      if (command === 'xcrun' && args[0] === 'notarytool' && args[1] === 'submit') {
        return { stdout, stderr: '' }
      }
      throw new Error(`Unexpected command for ${name}: ${command} ${args.join(' ')}`)
    })
    await expect(
      submitAndStaple('archive.dmg', 'archive.dmg', ['--keychain-profile', 'p'], {
        run,
        sleep,
        log: vi.fn(),
        now: () => 0
      }),
      name
    ).rejects.toThrow(pattern)
    expect(calls.filter(c => c[2] === 'submit'), name).toHaveLength(1)
    expect(calls.filter(c => c[2] === 'wait'), name).toHaveLength(0)
    expect(calls.filter(c => c[1] === 'stapler'), name).toHaveLength(0)
    expect(sleep, name).not.toHaveBeenCalled()
  }
})

test('single-pass notarization activates only for canary DMG builds without channel or two-pass override', () => {
  const dmgAndZip = [{ name: 'dmg' }, { name: 'zip' }]
  const canaryTag = 'canary.20261210T022429Z-v1.0.0'
  expect(isSinglePassNotarize({ HERMES_PAYLOAD_TAG: canaryTag }, dmgAndZip)).toBe(true)
  expect(isSinglePassNotarize({ HERMES_PAYLOAD_TAG: canaryTag, HERMES_MAC_NOTARIZE_MODE: 'two-pass' }, dmgAndZip)).toBe(false)
  expect(isSinglePassNotarize({ HERMES_PAYLOAD_TAG: canaryTag, HERMES_CHANNEL_BUILD: '1' }, dmgAndZip)).toBe(false)
  expect(isSinglePassNotarize({ HERMES_PAYLOAD_TAG: canaryTag, _HERMES_CHANNEL_REQUEST_JSON: '{}' }, dmgAndZip)).toBe(false)
  expect(isSinglePassNotarize({ HERMES_PAYLOAD_TAG: canaryTag }, [{ name: 'zip' }])).toBe(false)
  expect(isSinglePassNotarize({ HERMES_PAYLOAD_TAG: 'v1.0.0' }, dmgAndZip)).toBe(false)
  expect(isSinglePassNotarize({ HERMES_PAYLOAD_TAG: 'rc.1-v1.0.0' }, dmgAndZip)).toBe(false)
  expect(isSinglePassNotarize({}, dmgAndZip)).toBe(false)
})

test('canary single-pass defers afterSign notarization, holds zip until DMG staples the app, and verifies both artifacts', async () => {
  const f = await createBuilderFixture()
  await signAppWith(f)
  const appOutDir = path.join(f.outDir, 'mac-arm64')
  const appPath = path.join(appOutDir, `${f.packager.appInfo.productFilename}.app`)
  fs.mkdirSync(appPath, { recursive: true })

  const env = { ...f.signedEnv, HERMES_PAYLOAD_TAG: 'canary.20261210T022429Z-v1.0.0' }
  const events = []
  const run = vi.fn(async (command, args) => {
    events.push(`${command} ${args.join(' ')}`)
    if (command === 'xcrun' && args[0] === 'notarytool' && args[1] === 'submit') {
      return { stdout: JSON.stringify({ id: DMG_SUBMISSION_ID, message: 'Successfully uploaded file' }), stderr: '' }
    }
    if (command === 'xcrun' && args[0] === 'notarytool' && args[1] === 'wait') {
      return { stdout: JSON.stringify({ id: DMG_SUBMISSION_ID, status: 'Accepted' }), stderr: '' }
    }
    return { stdout: '', stderr: '' }
  })
  const buildBlockMap = vi.fn(async () => {
    events.push('refresh-dmg-blockmap')
    return { size: 42, sha512: 'stub' }
  })

  await notarize(
    {
      electronPlatformName: 'darwin',
      appOutDir,
      outDir: f.outDir,
      targets: [{ name: 'dmg' }, { name: 'zip' }],
      packager: f.packager
    },
    { run, env, sleep: vi.fn(), log: vi.fn(), now: () => 0 }
  )
  expect(events).toEqual([])

  let zipReleased = false
  const zipHold = waitForAppStaple(
    { targetPresentableName: 'macOS zip', file: path.join(f.outDir, 'HermesBundled-mac-arm64.zip') },
    { log: vi.fn() }
  ).then(() => {
    zipReleased = true
    events.push('zip-released')
  })
  await Promise.resolve()
  expect(zipReleased).toBe(false)

  const dmgEvent = {
    file: f.dmgPath,
    target: f.dmgTarget,
    arch: Arch.arm64,
    packager: f.packager,
    isWriteUpdateInfo: true
  }
  await notarizeDmg(dmgEvent, {
    run,
    env,
    sleep: vi.fn(),
    log: vi.fn(),
    now: () => 0,
    buildBlockMap
  })
  await zipHold
  expect(zipReleased).toBe(true)

  expect(events.filter(line => line.includes('notarytool submit'))).toHaveLength(1)
  expect(events).toContain(`xcrun stapler staple -v ${f.dmgPath}`)
  expect(events).toContain(`xcrun stapler staple -v ${appPath}`)
  expect(events).toContain(`codesign --verify --strict --verbose=2 ${appPath}`)
  expect(events).toContain(`xcrun stapler validate ${appPath}`)
  expect(events).toContain(`spctl -a -vv -t exec ${appPath}`)
  const appVerifiedIdx = events.indexOf(`spctl -a -vv -t exec ${appPath}`)
  const zipReleasedIdx = events.indexOf('zip-released')
  expect(appVerifiedIdx).toBeGreaterThan(-1)
  expect(zipReleasedIdx).toBeGreaterThan(appVerifiedIdx)
})

test('canary single-pass propagates DMG notarization failures to the waiting zip target instead of deadlocking', async () => {
  const f = await createBuilderFixture()
  await signAppWith(f)
  const appOutDir = path.join(f.outDir, 'mac-arm64')
  const appPath = path.join(appOutDir, `${f.packager.appInfo.productFilename}.app`)
  fs.mkdirSync(appPath, { recursive: true })

  const env = { ...f.signedEnv, HERMES_PAYLOAD_TAG: 'canary.20261210T022429Z-v1.0.0' }
  await notarize(
    {
      electronPlatformName: 'darwin',
      appOutDir,
      outDir: f.outDir,
      targets: [{ name: 'dmg' }, { name: 'zip' }],
      packager: f.packager
    },
    { run: vi.fn(), env, sleep: vi.fn(), log: vi.fn(), now: () => 0 }
  )

  const zipHold = waitForAppStaple(
    { targetPresentableName: 'macOS zip', file: path.join(f.outDir, 'HermesBundled-mac-arm64.zip') },
    { log: vi.fn() }
  )

  const failingRun = vi.fn(async (command, args) => {
    if (command === 'xcrun' && args[0] === 'notarytool' && args[1] === 'submit') {
      throw Object.assign(new Error('notary rejected'), { code: 1 })
    }
    return { stdout: '', stderr: '' }
  })
  const dmgEvent = {
    file: f.dmgPath,
    target: f.dmgTarget,
    arch: Arch.arm64,
    packager: f.packager,
    isWriteUpdateInfo: true
  }
  await expect(
    notarizeDmg(dmgEvent, { run: failingRun, env, sleep: vi.fn(), log: vi.fn(), now: () => 0 })
  ).rejects.toThrow(/notary rejected/)
  await expect(zipHold).rejects.toThrow(/notary rejected/)
})

test('canary single-pass rejects waiting zip target if build cancels before DMG finishes', async () => {
  const f = await createBuilderFixture()
  const appOutDir = path.join(f.outDir, 'mac-arm64')
  const appPath = path.join(appOutDir, `${f.packager.appInfo.productFilename}.app`)
  fs.mkdirSync(appPath, { recursive: true })

  const env = { ...f.signedEnv, HERMES_PAYLOAD_TAG: 'canary.20261210T022429Z-v1.0.0' }
  await notarize(
    {
      electronPlatformName: 'darwin',
      appOutDir,
      outDir: f.outDir,
      targets: [{ name: 'dmg' }, { name: 'zip' }],
      packager: f.packager
    },
    { run: vi.fn(), env, sleep: vi.fn(), log: vi.fn(), now: () => 0 }
  )

  const zipHold = waitForAppStaple(
    { targetPresentableName: 'macOS zip', file: path.join(f.outDir, 'HermesBundled-mac-arm64.zip') },
    { log: vi.fn() }
  )
  f.info.cancellationToken.cancel()
  await expect(zipHold).rejects.toThrow(/Build cancelled before single-pass DMG notarization stapled/)
})
