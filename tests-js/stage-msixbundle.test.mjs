import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { expect, test } from 'vitest'

import { buildBundlePlan, stageAndSignBundles } from '../scripts/stage-msixbundle.mjs'

const VERSION = '2026.7988.2224.0'
const UNIVERSAL = `HermesBundled-${VERSION}-win.msixbundle`
const X64 = 'HermesBundled-0.23.6-win-x64.msixbundle'
const ARM64 = 'HermesBundled-0.23.6-win-arm64.msixbundle'

function release(inputs) {
  const releaseDir = fs.mkdtempSync(path.join(os.tmpdir(), 'stage-msixbundle-'))

  for (const name of inputs) {
    fs.writeFileSync(path.join(releaseDir, name), name)
  }

  const plan = buildBundlePlan({ releaseDir, name: 'HermesBundled', version: VERSION, fileVersion: '0.23.6' })

  return { releaseDir, plan }
}

test('each bundle is assembled at the feed version from its own inputs, then signed, then verified', async () => {
  const { releaseDir, plan } = release([
    'HermesBundled-0.23.6-win-x64.msix',
    'HermesBundled-0.23.6-win-arm64.msix',
    'Store-HermesBundled-0.23.6-win-x64.msix'
  ])

  try {
    const eventsByTarget = {}
    const staged = {}
    let signAttempts = 0

    const outputs = await stageAndSignBundles({
      plan,
      version: VERSION,
      makeappx: 'makeappx.exe',
      signtool: 'signtool.exe',
      dlib: 'dlib.dll',
      metaPath: path.join(releaseDir, 'msixbundle-sign.json'),
      signing: true,
      signEnv: {},
      execFile: async (command, args) => {
        const target = path.basename(args.at(-1))
        eventsByTarget[target] ??= []

        if (command === 'makeappx.exe') {
          staged[target] = fs.readdirSync(args[args.indexOf('/d') + 1]).sort()
          fs.writeFileSync(args.at(-1), 'bundle')
          eventsByTarget[target].push(`bundle /bv ${args[args.indexOf('/bv') + 1]}`)

          return { stdout: '', stderr: '' }
        }

        if (args[0] === 'sign') {
          signAttempts += 1

          // A transient timestamp failure is retried, not fatal.
          if (signAttempts === 1) {
            throw new Error('transient timestamp error')
          }
        }

        eventsByTarget[target].push(args[0])
        return { stdout: '', stderr: '' }
      }
    })

    expect(outputs.map(file => path.basename(file))).toEqual([UNIVERSAL, X64, ARM64])
    for (const name of [UNIVERSAL, X64, ARM64]) {
      expect(eventsByTarget[name]).toEqual([`bundle /bv ${VERSION}`, 'sign', 'verify'])
    }
    expect(signAttempts).toBe(4)
    // Store packages never ride inside an out-of-store bundle.
    expect(staged).toEqual({
      [UNIVERSAL]: ['HermesBundled-0.23.6-win-arm64.msix', 'HermesBundled-0.23.6-win-x64.msix'],
      [X64]: ['HermesBundled-0.23.6-win-x64.msix'],
      [ARM64]: ['HermesBundled-0.23.6-win-arm64.msix']
    })
    expect(plan.filter(spec => fs.existsSync(spec.stagingDir))).toEqual([])
  } finally {
    fs.rmSync(releaseDir, { recursive: true, force: true })
  }
})

test('a missing input .msix is refused before any tool runs', async () => {
  const { releaseDir, plan } = release(['HermesBundled-0.23.6-win-x64.msix'])

  try {
    const calls = []

    // apps/desktop/scripts/commit-bundles.windows.test.mjs matches this text in the CLI's stderr.
    await expect(
      stageAndSignBundles({ plan, version: VERSION, signing: false, execFile: async (...call) => { calls.push(call) } })
    ).rejects.toThrow(/need both per-arch msix/)
    expect(calls).toEqual([])
  } finally {
    fs.rmSync(releaseDir, { recursive: true, force: true })
  }
})

test('canary bundle plans use underscore per-arch filenames and native quad universal filename', () => {
  const releaseDir = fs.mkdtempSync(path.join(os.tmpdir(), 'stage-msixbundle-canary-'))
  try {
    const fileVersion = '0.23.6_canary.20261208T031250Z'
    const plan = buildBundlePlan({ releaseDir, name: 'HermesBundled', version: '26.1208.3.1250', fileVersion })
    expect(plan.map(spec => path.basename(spec.out))).toEqual([
      'HermesBundled-26.1208.3.1250-win.msixbundle',
      `HermesBundled-${fileVersion}-win-x64.msixbundle`,
      `HermesBundled-${fileVersion}-win-arm64.msixbundle`
    ])
    expect(plan.every(spec => !path.basename(spec.out).includes('+'))).toBe(true)
    expect(plan[0].inputs.map(file => path.basename(file))).toEqual([
      `HermesBundled-${fileVersion}-win-x64.msix`,
      `HermesBundled-${fileVersion}-win-arm64.msix`
    ])
  } finally {
    fs.rmSync(releaseDir, { recursive: true, force: true })
  }
})

test('commit claims accept legacy + inputs on the controller while canary stays strict on _', async () => {
  const commitDir = fs.mkdtempSync(path.join(os.tmpdir(), 'stage-msixbundle-legacy-commit-'))
  const canaryDir = fs.mkdtempSync(path.join(os.tmpdir(), 'stage-msixbundle-legacy-canary-'))
  try {
    const commitTag = 'commit.20261208T031250Z-v0.23.6'
    const commitLegacy = '0.23.6+commit.20261208T031250Z'
    const commitFileVersion = '0.23.6_commit.20261208T031250Z'
    for (const arch of ['x64', 'arm64']) {
      fs.writeFileSync(path.join(commitDir, `HermesBundled-${commitLegacy}-win-${arch}.msix`), arch)
    }

    const commitPlan = buildBundlePlan({
      releaseDir: commitDir,
      name: 'HermesBundled',
      version: '26.1208.3.1250',
      fileVersion: commitFileVersion,
      tag: commitTag
    })
    expect(commitPlan[0].inputs.map(file => path.basename(file))).toEqual([
      `HermesBundled-${commitLegacy}-win-x64.msix`,
      `HermesBundled-${commitLegacy}-win-arm64.msix`
    ])
    expect(commitPlan.map(spec => path.basename(spec.out))).toEqual([
      'HermesBundled-26.1208.3.1250-win.msixbundle',
      `HermesBundled-${commitFileVersion}-win-x64.msixbundle`,
      `HermesBundled-${commitFileVersion}-win-arm64.msixbundle`
    ])
    const built = await stageAndSignBundles({
      plan: commitPlan,
      version: '26.1208.3.1250',
      makeappx: 'makeappx.exe',
      signing: false,
      execFile: async (_cmd, args) => {
        fs.writeFileSync(args.at(-1), 'bundle')
        return { stdout: '', stderr: '' }
      }
    })
    expect(built.map(file => path.basename(file))).toEqual([
      'HermesBundled-26.1208.3.1250-win.msixbundle',
      `HermesBundled-${commitFileVersion}-win-x64.msixbundle`,
      `HermesBundled-${commitFileVersion}-win-arm64.msixbundle`
    ])

    const canaryTag = 'canary.20261208T031250Z-v0.23.6'
    for (const arch of ['x64', 'arm64']) {
      fs.writeFileSync(path.join(canaryDir, `HermesBundled-0.23.6+canary.20261208T031250Z-win-${arch}.msix`), arch)
    }
    const canaryPlan = buildBundlePlan({
      releaseDir: canaryDir,
      name: 'HermesBundled',
      version: '26.1208.3.1250',
      fileVersion: '0.23.6_canary.20261208T031250Z',
      tag: canaryTag
    })
    await expect(
      stageAndSignBundles({ plan: canaryPlan, version: '26.1208.3.1250', signing: false, execFile: async () => ({}) })
    ).rejects.toThrow(/need both per-arch msix/)

    // When canonical '_' commit-claim inputs exist, they take precedence over legacy '+'.
    for (const arch of ['x64', 'arm64']) {
      fs.writeFileSync(path.join(commitDir, `HermesBundled-${commitFileVersion}-win-${arch}.msix`), arch)
    }
    const canonicalCommitPlan = buildBundlePlan({
      releaseDir: commitDir,
      name: 'HermesBundled',
      version: '26.1208.3.1250',
      fileVersion: commitFileVersion,
      tag: commitTag
    })
    expect(canonicalCommitPlan[0].inputs.map(file => path.basename(file))).toEqual([
      `HermesBundled-${commitFileVersion}-win-x64.msix`,
      `HermesBundled-${commitFileVersion}-win-arm64.msix`
    ])
  } finally {
    fs.rmSync(commitDir, { recursive: true, force: true })
    fs.rmSync(canaryDir, { recursive: true, force: true })
  }
})

test('stageAndSignBundles runs all planned bundles concurrently, retries signing, and cleans staging dirs', async () => {
  const { releaseDir, plan } = release([
    'HermesBundled-0.23.6-win-x64.msix',
    'HermesBundled-0.23.6-win-arm64.msix',
  ])

  try {
    let arrived = 0
    let releaseBarrier
    const allStarted = new Promise(resolve => { releaseBarrier = resolve })
    const failedOnce = new Set()
    const verified = new Set()

    const outputs = await stageAndSignBundles({
      plan,
      version: VERSION,
      makeappx: 'makeappx.exe',
      signtool: 'signtool.exe',
      dlib: 'dlib.dll',
      metaPath: path.join(releaseDir, 'msixbundle-sign.json'),
      signing: true,
      signEnv: {},
      execFile: async (command, args) => {
        const target = path.basename(args.at(-1))
        if (command === 'makeappx.exe') {
          arrived += 1
          if (arrived === plan.length) releaseBarrier()
          // Serial execution would deadlock here and fail the timeout.
          await Promise.race([
            allStarted,
            new Promise((_, reject) => setTimeout(() => reject(new Error('serial makeappx execution')), 2000)),
          ])
          fs.writeFileSync(args.at(-1), 'bundle')
          return { stdout: '', stderr: '' }
        }
        if (args[0] === 'sign') {
          if (!failedOnce.has(target)) {
            failedOnce.add(target)
            throw new Error('transient timestamp error')
          }
          return { stdout: '', stderr: '' }
        }
        if (args[0] === 'verify') {
          verified.add(target)
          return { stdout: '', stderr: '' }
        }
        throw new Error(`unexpected command: ${command}`)
      },
    })

    expect(outputs.map(file => path.basename(file))).toEqual([UNIVERSAL, X64, ARM64])
    expect([...verified].sort()).toEqual([ARM64, UNIVERSAL, X64].sort())
    for (const spec of plan) {
      expect(fs.existsSync(spec.stagingDir)).toBe(false)
    }
  } finally {
    fs.rmSync(releaseDir, { recursive: true, force: true })
  }
})
