import fs from 'node:fs'
import path from 'node:path'

import { Arch, Target } from 'app-builder-lib'
import { afterEach, expect, test, vi } from 'vitest'

import notarize, { clearDeferredAppNotarizations, isSinglePassNotarize } from './notarize.mjs'
import notarizeDmg from './notarize-dmg.mjs'
import { createBuilderFixture, DMG_SUBMISSION_ID, signAppWith } from './notarize-test-helpers.mjs'
import waitForAppStaple from './wait-for-app-staple.mjs'

const AsyncTaskManager = new Target('probe').buildQueueManager.constructor
const CANARY_TAG = 'canary.20261210T022429Z-v1.0.0'

/** @type {string[]} */
const roots = []
afterEach(() => {
  clearDeferredAppNotarizations()
  for (const root of roots.splice(0)) fs.rmSync(root, { recursive: true, force: true })
})

/**
 * Drive electron-builder's real MacPackager.packageInDistributableFormat +
 * AsyncTaskManager + Packager.eventEmitter scheduling for macOS zip + dmg targets.
 */
async function runScheduledBuild(f, { env, run, dmgBehavior = 'emit', includeZip = true, buildBlockMap }) {
  const appOutDir = path.join(f.outDir, 'mac-arm64')
  const appPath = path.join(appOutDir, `${f.packager.appInfo.productFilename}.app`)
  const ticketFile = path.join(appPath, 'Contents', 'CodeResources')
  fs.mkdirSync(path.join(appPath, 'Contents'), { recursive: true })

  const events = []
  let zipSawStapledTicket = false

  f.info.eventEmitter.on('afterSign', ctx => notarize(ctx, { run, env, sleep: vi.fn(), log: vi.fn(), now: () => 0 }))
  f.info.eventEmitter.on('artifactBuildStarted', ev => waitForAppStaple(ev, { log: vi.fn() }))
  f.info.eventEmitter.on('artifactBuildCompleted', ev =>
    notarizeDmg(ev, { run, env, sleep: vi.fn(), log: vi.fn(), now: () => 0, buildBlockMap })
  )

  class StubZipTarget extends Target {
    constructor(outDir) {
      super('zip', true)
      this.outDir = outDir
    }
    async build(_appOutDir, arch) {
      this.buildQueueManager.add(async () => {
        events.push('zip-start')
        await f.packager.emitArtifactBuildStarted({
          targetPresentableName: 'macOS zip',
          file: f.zipPath,
          arch
        })
        zipSawStapledTicket = fs.existsSync(ticketFile)
        events.push('zip-read-app')
      })
    }
  }

  class StubDmgTarget extends Target {
    constructor(outDir) {
      super('dmg', false)
      this.outDir = outDir
    }
    async build(_appOutDir, arch) {
      events.push('dmg-start')
      await f.packager.emitArtifactBuildStarted({
        targetPresentableName: 'DMG',
        file: f.dmgPath,
        arch
      })
      if (dmgBehavior === 'throw-before-complete') {
        throw new Error('hdiutil create failed')
      }
      if (dmgBehavior === 'return-early') {
        return
      }
      await f.packager.emitArtifactBuildCompleted({
        file: f.dmgPath,
        target: this,
        arch,
        packager: f.packager,
        isWriteUpdateInfo: true
      })
      events.push('dmg-done')
    }
  }

  const zipTarget = includeZip ? new StubZipTarget(f.outDir) : null
  const dmgTarget = new StubDmgTarget(f.outDir)
  const targets = zipTarget ? [dmgTarget, zipTarget] : [dmgTarget]

  await f.info.emitAfterSign({
    electronPlatformName: 'darwin',
    appOutDir,
    outDir: f.outDir,
    arch: Arch.arm64,
    targets,
    packager: f.packager
  })

  const taskManager = new AsyncTaskManager(f.info.cancellationToken)
  f.packager.packageInDistributableFormat(appOutDir, Arch.arm64, targets, taskManager)
  // Mirrors packager.js:382-391: async targets' finishBuild() runs in the same taskManager.
  if (zipTarget) {
    taskManager.addTask(zipTarget.finishBuild())
  }

  const bounded = Promise.race([
    taskManager.awaitTasks(),
    new Promise((_, reject) => setTimeout(() => reject(new Error('builder scheduling deadlocked')), 2000))
  ])
  await bounded
  return { appPath, ticketFile, events, zipSawStapledTicket }
}

test('single-pass notarization activates only for canary DMG builds without a channel request', () => {
  const dmgAndZip = [{ name: 'dmg' }, { name: 'zip' }]
  expect(isSinglePassNotarize({ HERMES_PAYLOAD_TAG: CANARY_TAG }, dmgAndZip)).toBe(true)
  expect(isSinglePassNotarize({ HERMES_PAYLOAD_TAG: CANARY_TAG, _HERMES_CHANNEL_REQUEST_JSON: '{}' }, dmgAndZip)).toBe(false)
  expect(isSinglePassNotarize({ HERMES_PAYLOAD_TAG: CANARY_TAG }, [{ name: 'zip' }])).toBe(false)
  expect(isSinglePassNotarize({ HERMES_PAYLOAD_TAG: 'v1.0.0' }, dmgAndZip)).toBe(false)
  expect(isSinglePassNotarize({ HERMES_PAYLOAD_TAG: 'rc.1-v1.0.0' }, dmgAndZip)).toBe(false)
  expect(isSinglePassNotarize({}, dmgAndZip)).toBe(false)
})

test('real electron-builder scheduling holds macOS zip until single-pass DMG notarization staples and verifies the app', async () => {
  const f = await createBuilderFixture(roots)
  await signAppWith(f)
  const appPath = path.join(f.outDir, 'mac-arm64', `${f.packager.appInfo.productFilename}.app`)
  const ticketFile = path.join(appPath, 'Contents', 'CodeResources')

  const env = { ...f.signedEnv, HERMES_PAYLOAD_TAG: CANARY_TAG }
  const calls = []
  const run = vi.fn(async (command, args) => {
    calls.push(`${command} ${args.join(' ')}`)
    if (command === 'xcrun' && args[0] === 'notarytool' && args[1] === 'submit') {
      return { stdout: JSON.stringify({ id: DMG_SUBMISSION_ID, message: 'Successfully uploaded file' }), stderr: '' }
    }
    if (command === 'xcrun' && args[0] === 'notarytool' && args[1] === 'wait') {
      return { stdout: JSON.stringify({ id: DMG_SUBMISSION_ID, status: 'Accepted' }), stderr: '' }
    }
    if (command === 'xcrun' && args[0] === 'stapler' && args[1] === 'staple' && args[3] === appPath) {
      fs.writeFileSync(ticketFile, 'stapled-ticket')
    }
    return { stdout: '', stderr: '' }
  })
  const buildBlockMap = vi.fn(async () => ({ size: 42, sha512: 'stub' }))

  const result = await runScheduledBuild(f, { env, run, buildBlockMap })

  expect(result.zipSawStapledTicket).toBe(true)
  expect(result.events.indexOf('zip-start')).toBeGreaterThan(-1)
  expect(result.events.indexOf('dmg-start')).toBeGreaterThan(-1)
  expect(result.events.indexOf('zip-read-app')).toBeGreaterThan(result.events.indexOf('dmg-start'))
  expect(calls.filter(line => line.includes('notarytool submit'))).toHaveLength(1)
  expect(calls).toContain(`xcrun stapler staple -v ${f.dmgPath}`)
  expect(calls).toContain(`xcrun stapler staple -v ${appPath}`)
  expect(calls).toContain(`codesign --verify --strict --verbose=2 ${appPath}`)
  expect(calls).toContain(`xcrun stapler validate ${appPath}`)
  expect(calls).toContain(`spctl -a -vv -t exec ${appPath}`)
})

test('real electron-builder scheduling fails promptly without deadlocking zip when DMG fails before artifactBuildCompleted', async () => {
  const f = await createBuilderFixture(roots)
  await signAppWith(f)
  const env = { ...f.signedEnv, HERMES_PAYLOAD_TAG: CANARY_TAG }

  await expect(
    runScheduledBuild(f, { env, run: vi.fn(), dmgBehavior: 'throw-before-complete' })
  ).rejects.toThrow(/hdiutil create failed/)
})

test('real electron-builder scheduling fails promptly without deadlocking zip when DMG returns early without artifactBuildCompleted', async () => {
  const f = await createBuilderFixture(roots)
  await signAppWith(f)
  const env = { ...f.signedEnv, HERMES_PAYLOAD_TAG: CANARY_TAG }

  await expect(
    runScheduledBuild(f, { env, run: vi.fn(), dmgBehavior: 'return-early' })
  ).rejects.toThrow(/DMG target finished without stapling/)
})

test('real electron-builder scheduling fails on a canary DMG-only build when DMG returns early without artifactBuildCompleted', async () => {
  const f = await createBuilderFixture(roots)
  await signAppWith(f)
  const env = { ...f.signedEnv, HERMES_PAYLOAD_TAG: CANARY_TAG }

  await expect(
    runScheduledBuild(f, { env, run: vi.fn(), dmgBehavior: 'return-early', includeZip: false })
  ).rejects.toThrow(/DMG target finished without stapling/)
})

test('real electron-builder scheduling propagates DMG notarization failures to waiting zip without deadlocking', async () => {
  const f = await createBuilderFixture(roots)
  await signAppWith(f)
  const env = { ...f.signedEnv, HERMES_PAYLOAD_TAG: CANARY_TAG }
  const failingRun = vi.fn(async (command, args) => {
    if (command === 'xcrun' && args[0] === 'notarytool' && args[1] === 'submit') {
      throw Object.assign(new Error('notary rejected'), { code: 1 })
    }
    return { stdout: '', stderr: '' }
  })

  await expect(
    runScheduledBuild(f, { env, run: failingRun })
  ).rejects.toThrow(/notary rejected/)
})

test('canary single-pass rejects waiting zip target if cancellationToken cancels before DMG finishes', async () => {
  const f = await createBuilderFixture(roots)
  const appOutDir = path.join(f.outDir, 'mac-arm64')
  const appPath = path.join(appOutDir, `${f.packager.appInfo.productFilename}.app`)
  fs.mkdirSync(appPath, { recursive: true })

  const env = { ...f.signedEnv, HERMES_PAYLOAD_TAG: CANARY_TAG }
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
