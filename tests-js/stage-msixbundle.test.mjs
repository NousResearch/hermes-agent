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

test('each bundle is assembled at the feed version from its own inputs, then signed, then verified', () => {
  const { releaseDir, plan } = release([
    'HermesBundled-0.23.6-win-x64.msix',
    'HermesBundled-0.23.6-win-arm64.msix',
    'Store-HermesBundled-0.23.6-win-x64.msix'
  ])

  try {
    const events = []
    const staged = {}
    let signAttempts = 0

    const outputs = stageAndSignBundles({
      plan,
      version: VERSION,
      makeappx: 'makeappx.exe',
      signtool: 'signtool.exe',
      dlib: 'dlib.dll',
      metaPath: path.join(releaseDir, 'msixbundle-sign.json'),
      signing: true,
      signEnv: {},
      execFile: (command, args) => {
        const target = path.basename(args.at(-1))

        if (command === 'makeappx.exe') {
          staged[target] = fs.readdirSync(args[args.indexOf('/d') + 1]).sort()
          fs.writeFileSync(args.at(-1), 'bundle')
          events.push(`bundle /bv ${args[args.indexOf('/bv') + 1]} ${target}`)

          return
        }

        if (args[0] === 'sign') {
          signAttempts += 1

          // A transient timestamp failure is retried, not fatal.
          if (signAttempts === 1) {
            throw new Error('transient timestamp error')
          }
        }

        events.push(`${args[0]} ${target}`)
      }
    })

    expect(outputs.map(file => path.basename(file))).toEqual([UNIVERSAL, X64, ARM64])
    expect(events).toEqual(
      [UNIVERSAL, X64, ARM64].flatMap(name => [`bundle /bv ${VERSION} ${name}`, `sign ${name}`, `verify ${name}`])
    )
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

test('a missing input .msix is refused before any tool runs', () => {
  const { releaseDir, plan } = release(['HermesBundled-0.23.6-win-x64.msix'])

  try {
    const calls = []

    // apps/desktop/scripts/commit-bundles.windows.test.mjs matches this text in the CLI's stderr.
    expect(() =>
      stageAndSignBundles({ plan, version: VERSION, signing: false, execFile: (...call) => calls.push(call) })
    ).toThrow(/need both per-arch msix/)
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
