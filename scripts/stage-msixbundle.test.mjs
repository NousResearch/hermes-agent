import assert from 'node:assert/strict'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import test from 'node:test'

import { buildBundlePlan, stageAndSignBundles } from './stage-msixbundle.mjs'

test('buildBundlePlan emits universal plus x64 and arm64 single-arch msixbundle targets', () => {
  const dir = '/tmp/release'
  const plan = buildBundlePlan({
    releaseDir: dir,
    name: 'HermesBundled',
    version: '2026.7988.2224.0',
    fileVersion: '0.23.6',
  })
  assert.deepEqual(
    plan.map(spec => ({ kind: spec.kind, out: path.basename(spec.out), inputs: spec.inputs.map(p => path.basename(p)) })),
    [
      {
        kind: 'universal',
        out: 'HermesBundled-2026.7988.2224.0-win.msixbundle',
        inputs: ['HermesBundled-0.23.6-win-x64.msix', 'HermesBundled-0.23.6-win-arm64.msix'],
      },
      {
        kind: 'x64',
        out: 'HermesBundled-0.23.6-win-x64.msixbundle',
        inputs: ['HermesBundled-0.23.6-win-x64.msix'],
      },
      {
        kind: 'arm64',
        out: 'HermesBundled-0.23.6-win-arm64.msixbundle',
        inputs: ['HermesBundled-0.23.6-win-arm64.msix'],
      },
    ],
  )
})

test('stageAndSignBundles stages isolated inputs, cleans staging dirs, signs and verifies all 3 bundles', () => {
  const releaseDir = fs.mkdtempSync(path.join(os.tmpdir(), 'stage-msixbundle-'))
  try {
    const x64 = path.join(releaseDir, 'HermesBundled-0.23.6-win-x64.msix')
    const arm64 = path.join(releaseDir, 'HermesBundled-0.23.6-win-arm64.msix')
    const store = path.join(releaseDir, 'Store-HermesBundled-0.23.6-win-x64.msix')
    fs.writeFileSync(x64, 'x64-msix')
    fs.writeFileSync(arm64, 'arm64-msix')
    fs.writeFileSync(store, 'store-msix')

    const plan = buildBundlePlan({
      releaseDir,
      name: 'HermesBundled',
      version: '2026.7988.2224.0',
      fileVersion: '0.23.6',
    })
    const calls = []
    const stagedSnapshots = {}
    let signAttempts = 0

    const outputs = stageAndSignBundles({
      plan,
      version: '2026.7988.2224.0',
      makeappx: 'makeappx.exe',
      signtool: 'signtool.exe',
      dlib: 'Azure.CodeSigning.Dlib.dll',
      metaPath: path.join(releaseDir, 'msixbundle-sign.json'),
      signing: true,
      signEnv: { ...process.env },
      execFile: (cmd, args) => {
        calls.push([cmd, args])
        if (cmd === 'makeappx.exe') {
          const dirIdx = args.indexOf('/d')
          const outIdx = args.indexOf('/p')
          const dir = args[dirIdx + 1]
          const out = args[outIdx + 1]
          stagedSnapshots[path.basename(out)] = fs.readdirSync(dir).sort()
          fs.writeFileSync(out, 'bundle-bytes')
        }
        if (cmd === 'signtool.exe' && args[0] === 'sign') {
          signAttempts += 1
          if (signAttempts === 1) throw new Error('transient acs timestamp error')
        }
      },
    })

    assert.deepEqual(outputs.map(p => path.basename(p)), [
      'HermesBundled-2026.7988.2224.0-win.msixbundle',
      'HermesBundled-0.23.6-win-x64.msixbundle',
      'HermesBundled-0.23.6-win-arm64.msixbundle',
    ])
    assert.deepEqual(stagedSnapshots, {
      'HermesBundled-2026.7988.2224.0-win.msixbundle': [
        'HermesBundled-0.23.6-win-arm64.msix',
        'HermesBundled-0.23.6-win-x64.msix',
      ],
      'HermesBundled-0.23.6-win-x64.msixbundle': ['HermesBundled-0.23.6-win-x64.msix'],
      'HermesBundled-0.23.6-win-arm64.msixbundle': ['HermesBundled-0.23.6-win-arm64.msix'],
    })
    // Every temporary staging directory was removed after bundling.
    for (const spec of plan) {
      assert.equal(fs.existsSync(spec.stagingDir), false)
    }
    const verified = calls.filter(([cmd, args]) => cmd === 'signtool.exe' && args[0] === 'verify').map(([, args]) => path.basename(args.at(-1)))
    assert.deepEqual(verified, [
      'HermesBundled-2026.7988.2224.0-win.msixbundle',
      'HermesBundled-0.23.6-win-x64.msixbundle',
      'HermesBundled-0.23.6-win-arm64.msixbundle',
    ])
  } finally {
    fs.rmSync(releaseDir, { recursive: true, force: true })
  }
})

test('stageAndSignBundles fails loudly if either input .msix is missing', () => {
  const releaseDir = fs.mkdtempSync(path.join(os.tmpdir(), 'stage-msixbundle-missing-'))
  try {
    fs.writeFileSync(path.join(releaseDir, 'HermesBundled-0.23.6-win-x64.msix'), 'x64-only')
    const plan = buildBundlePlan({
      releaseDir,
      name: 'HermesBundled',
      version: '2026.7988.2224.0',
      fileVersion: '0.23.6',
    })
    // apps/desktop/scripts/commit-bundles.windows.test.mjs matches this text in the CLI's stderr.
    assert.throws(
      () => stageAndSignBundles({ plan, version: '2026.7988.2224.0', makeappx: 'makeappx.exe', signing: false }),
      /need both per-arch msix/,
    )
  } finally {
    fs.rmSync(releaseDir, { recursive: true, force: true })
  }
})
