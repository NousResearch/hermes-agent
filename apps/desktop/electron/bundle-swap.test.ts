import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { beforeEach, describe, expect, it } from 'vitest'

import {
  BUNDLE_SWAP_RELAUNCH_FLAG,
  type BundleSwapRelaunchHost,
  detectBundleSwap,
  readBundleSwapStamp,
  relaunchIntoSwappedBundle,
  resetBundleSwapRelaunchLatchForTests
} from './bundle-swap'

const RUNNING = { builtAt: '2026-08-29T04:00:00.000Z', commit: 'a'.repeat(40), source: 'local' }

it('reads only the installed stamp for swap detection, without schema conversion', () => {
  const resources = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-swap-'))

  try {
    expect(readBundleSwapStamp(resources)).toBeNull()

    const file = path.join(resources, 'install-stamp.json')

    fs.writeFileSync(file, JSON.stringify(RUNNING))
    expect(readBundleSwapStamp(resources)).toEqual(RUNNING)

    const replaced = { ...RUNNING, commit: 'b'.repeat(40) }

    fs.writeFileSync(file, JSON.stringify(replaced))
    expect(detectBundleSwap(RUNNING, readBundleSwapStamp(resources))).toBe(true)
  } finally {
    fs.rmSync(resources, { recursive: true, force: true })
  }
})

describe('detectBundleSwap', () => {
  it('reports a swap when the on-disk stamp carries a different commit', () => {
    const onDisk = { ...RUNNING, commit: 'b'.repeat(40) }

    expect(detectBundleSwap(RUNNING, onDisk)).toBe(true)
  })

  it('reports a swap when the same commit was rebuilt (builtAt moved)', () => {
    const onDisk = { ...RUNNING, builtAt: '2026-08-31T23:55:41.149Z' }

    expect(detectBundleSwap(RUNNING, onDisk)).toBe(true)
  })

  // The Windows locked-binary case (#92233): the swap leg failed, so the
  // bundle on disk is still the one we are running. A relaunch would repair
  // nothing and cost the user their window.
  it('is quiet when the on-disk stamp matches the running one', () => {
    expect(detectBundleSwap(RUNNING, { ...RUNNING })).toBe(false)
  })

  it('is quiet without a running stamp (dev runs)', () => {
    expect(detectBundleSwap(null, { ...RUNNING })).toBe(false)
  })

  it('is quiet without an on-disk stamp (unreadable resources)', () => {
    expect(detectBundleSwap(RUNNING, null)).toBe(false)
  })

  it('is quiet on a fallback stamp on either side (non-git build)', () => {
    const fallbackTagged = { ...RUNNING, source: 'fallback' }
    const fallbackCommit = { ...RUNNING, commit: '0'.repeat(40) }

    expect(detectBundleSwap(fallbackTagged, { ...RUNNING, commit: 'b'.repeat(40) })).toBe(false)
    expect(detectBundleSwap(RUNNING, fallbackCommit)).toBe(false)
  })
})

describe('relaunchIntoSwappedBundle', () => {
  const OLD = { builtAt: '2026-12-12T19:00:00.000Z', commit: 'a'.repeat(40), source: 'local' }
  const NEW = { ...OLD, commit: 'b'.repeat(40) }

  function hostOn(
    resources: string,
    calls: string[],
    overrides: Partial<BundleSwapRelaunchHost> = {}
  ): BundleSwapRelaunchHost {
    return {
      isPackaged: true,
      argv: ['Hermes'],
      running: OLD,
      resourcesPath: resources,
      relaunch: extra => calls.push('relaunch ' + extra.join(' ')),
      exit: () => calls.push('exit'),
      log: () => {},
      ...overrides
    }
  }

  function swappedResources() {
    const resources = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-swap-relaunch-'))

    fs.writeFileSync(path.join(resources, 'install-stamp.json'), JSON.stringify(NEW))

    return resources
  }

  beforeEach(() => resetBundleSwapRelaunchLatchForTests())

  it('relaunches once however many parked starts reach it', () => {
    const resources = swappedResources()
    const calls: string[] = []

    try {
      const results = [1, 2, 3].map(() => relaunchIntoSwappedBundle(hostOn(resources, calls)))

      // Every caller parks (true); only the first schedules a relaunch and an exit.
      expect(results).toEqual([true, true, true])
      expect(calls).toEqual(['relaunch ' + BUNDLE_SWAP_RELAUNCH_FLAG, 'exit'])
    } finally {
      fs.rmSync(resources, { recursive: true, force: true })
    }
  })

  it('a relaunch that failed to schedule can be tried again', () => {
    const resources = swappedResources()
    const calls: string[] = []
    let first = true

    const flaky = (extra: string[]) => {
      if (first) {
        first = false

        throw new Error('spawn failed')
      }

      calls.push('relaunch ' + extra.join(' '))
    }

    try {
      expect(relaunchIntoSwappedBundle(hostOn(resources, calls, { relaunch: flaky }))).toBe(false)
      expect(relaunchIntoSwappedBundle(hostOn(resources, calls, { relaunch: flaky }))).toBe(true)
      expect(calls).toEqual(['relaunch ' + BUNDLE_SWAP_RELAUNCH_FLAG, 'exit'])
    } finally {
      fs.rmSync(resources, { recursive: true, force: true })
    }
  })

  it('never relaunches without a swap, outside a packaged app, or from an already-relaunched process', () => {
    const resources = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-swap-noop-'))
    const calls: string[] = []

    fs.writeFileSync(path.join(resources, 'install-stamp.json'), JSON.stringify(OLD))

    try {
      expect(relaunchIntoSwappedBundle(hostOn(resources, calls))).toBe(false)
      fs.writeFileSync(path.join(resources, 'install-stamp.json'), JSON.stringify(NEW))
      expect(relaunchIntoSwappedBundle(hostOn(resources, calls, { isPackaged: false }))).toBe(false)
      expect(relaunchIntoSwappedBundle(hostOn(resources, calls, { argv: ['Hermes', BUNDLE_SWAP_RELAUNCH_FLAG] }))).toBe(
        false
      )
      expect(calls).toEqual([])
    } finally {
      fs.rmSync(resources, { recursive: true, force: true })
    }
  })
})
