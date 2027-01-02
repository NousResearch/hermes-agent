import * as fs from 'node:fs'
import * as os from 'node:os'
import * as path from 'node:path'

import { afterEach, describe, expect, it, vi } from 'vitest'

import {
  createDesktopPrestageController,
  PrestageController,
  type PrestageIpcHost,
  type PrestageStatusPatch,
  registerPrestageIpc
} from './prestage-controller'

import type { UpdaterStatusWire, UpdaterStrategy } from './index'

const tempDirs: string[] = []

function makeConfigPath(): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-prestage-'))
  tempDirs.push(dir)

  return path.join(dir, 'updates.json')
}

afterEach(() => {
  while (tempDirs.length > 0) {
    fs.rmSync(tempDirs.pop()!, { recursive: true, force: true })
  }
})

function makeStrategy(overrides: Partial<UpdaterStrategy> = {}): UpdaterStrategy {
  let prepared: string | undefined

  return {
    mechanism: 'electron-updater',
    canPrestage: true,
    check: vi.fn(async () => ({ supported: true, mechanism: 'electron-updater' as const, updateAvailable: true })),
    apply: vi.fn(async () => ({ ok: true, mechanism: 'electron-updater' as const, handedOff: true })),
    prepare: vi.fn(async () => {
      prepared = '0.24.0'

      return { version: '0.24.0' }
    }),
    preparedVersion: () => prepared,
    ...overrides
  }
}

describe('PrestageController', () => {
  it('sends staging and ready only to live recipients after a window and a renderer close', async () => {
    const invalid = vi.fn()
    const sent: string[] = []
    const windows = [
      {
        isDestroyed: () => true,
        get webContents() {
          invalid()
          return { isDestroyed: () => false, send: invalid }
        }
      },
      { isDestroyed: () => false, webContents: { isDestroyed: () => true, send: invalid } },
      {
        isDestroyed: () => false,
        webContents: {
          isDestroyed: () => false,
          send: (_channel: string, patch: PrestageStatusPatch) => sent.push(patch.prestageStatus)
        }
      }
    ]
    const controller = createDesktopPrestageController(makeConfigPath(), { getAllWindows: () => windows }, vi.fn())
    controller.observeCheck(
      { supported: true, mechanism: 'electron-updater', latestTag: 'v0.24.0', updateAvailable: true },
      makeStrategy()
    )
    await controller.waitForIdle()
    expect(sent).toEqual(['staging', 'ready'])
    expect(invalid).not.toHaveBeenCalled()
  })

  it('defaults to enabled, pre-stages an available update silently, and emits staging -> ready patches', async () => {
    const patches: PrestageStatusPatch[] = []

    const controller = new PrestageController({
      configPath: makeConfigPath(),
      emitStatusPatch: patch => patches.push(patch),
      log: () => undefined
    })

    const strategy = makeStrategy()

    const status: UpdaterStatusWire = {
      supported: true,
      mechanism: 'electron-updater',
      channel: 'canary',
      latestTag: 'v0.24.0',
      updateAvailable: true
    }

    const returned = controller.observeCheck(status, strategy)
    expect(returned.prestageSupported).toBe(true)
    expect(returned.prestageStatus).toBe('staging')

    await controller.waitForIdle()

    expect(strategy.prepare).toHaveBeenCalledTimes(1)
    expect(patches).toEqual([
      { prestageStatus: 'staging', prestageSupported: true },
      { preparedVersion: '0.24.0', prestageStatus: 'ready', prestageSupported: true }
    ])

    // Subsequent check reports ready immediately without calling prepare() again.
    const next = controller.observeCheck(status, strategy)
    expect(next.preparedVersion).toBe('0.24.0')
    expect(next.prestageStatus).toBe('ready')
    expect(strategy.prepare).toHaveBeenCalledTimes(1)
  })

  it('persists opt-out in updates.json while preserving existing keys, and skips pre-staging when disabled', async () => {
    const configPath = makeConfigPath()
    fs.writeFileSync(configPath, JSON.stringify({ branch: 'main' }), 'utf8')

    const controller = new PrestageController({
      configPath,
      emitStatusPatch: () => undefined,
      log: () => undefined
    })

    const strategy = makeStrategy()

    expect(controller.getPreference(strategy)).toEqual({ enabled: true, supported: true })
    expect(controller.setPreference(false, strategy)).toEqual({ enabled: false, supported: true })

    expect(JSON.parse(fs.readFileSync(configPath, 'utf8'))).toEqual({
      branch: 'main',
      backgroundPrestage: false
    })

    const observed = controller.observeCheck(
      { supported: true, mechanism: 'electron-updater', updateAvailable: true },
      strategy
    )

    await controller.waitForIdle()

    expect(observed.prestageSupported).toBe(true)
    expect(observed.prestageStatus).toBeUndefined()
    expect(strategy.prepare).not.toHaveBeenCalled()

    // Turning pre-staging back on kicks off preparation for the already-checked update.
    controller.setPreference(true, strategy)
    await controller.waitForIdle()
    expect(strategy.prepare).toHaveBeenCalledTimes(1)
  })

  it('does not retry a failed version on passive checks, but retries on explicit force check', async () => {
    const patches: PrestageStatusPatch[] = []

    const controller = new PrestageController({
      configPath: makeConfigPath(),
      emitStatusPatch: patch => patches.push(patch),
      log: () => undefined
    })

    const prepare = vi
      .fn<() => Promise<{ version: string } | null>>()
      .mockRejectedValueOnce(new Error('network down'))
      .mockResolvedValueOnce({ version: '0.24.0' })

    const strategy = makeStrategy({ prepare, preparedVersion: () => undefined })

    const status: UpdaterStatusWire = {
      supported: true,
      mechanism: 'electron-updater',
      channel: 'stable',
      latestTag: 'v0.24.0',
      updateAvailable: true
    }

    controller.observeCheck(status, strategy)
    await controller.waitForIdle()
    expect(patches.at(-1)).toEqual({ prestageStatus: 'failed', prestageSupported: true })

    // Passive re-check does not spin in a retry loop.
    controller.observeCheck(status, strategy)
    await controller.waitForIdle()
    expect(prepare).toHaveBeenCalledTimes(1)

    // Explicit force check clears the failure latch and succeeds.
    controller.observeCheck(status, strategy, { force: true })
    await controller.waitForIdle()
    expect(prepare).toHaveBeenCalledTimes(2)
    expect(patches.at(-1)).toEqual({
      preparedVersion: '0.24.0',
      prestageStatus: 'ready',
      prestageSupported: true
    })
  })

  it('skips pre-staging for retired builds, errored checks, active applies, or unsupported strategies', async () => {
    const controller = new PrestageController({
      configPath: makeConfigPath(),
      emitStatusPatch: () => undefined,
      log: () => undefined
    })

    const strategy = makeStrategy()

    controller.observeCheck(
      {
        supported: true,
        updateAvailable: true,
        retirement: { state: 'discontinued', destination: 'stable', version: '0.24.0' }
      },
      strategy
    )
    controller.observeCheck({ supported: true, updateAvailable: true, error: 'check-failed' }, strategy)
    controller.markApplying(true)
    controller.observeCheck({ supported: true, updateAvailable: true }, strategy)
    controller.markApplying(false)

    const unsupported = controller.observeCheck({ supported: true, updateAvailable: true }, null)
    expect(unsupported.prestageSupported).toBe(false)
    expect(strategy.prepare).not.toHaveBeenCalled()
  })

  it('remembers a version that did not start across restarts, and prepares only a different one', async () => {
    const deps = { configPath: makeConfigPath(), emitStatusPatch: () => undefined, log: () => undefined }
    new PrestageController(deps).holdFailedStart('0.24.0')

    const strategy = makeStrategy()
    const restarted = new PrestageController(deps)
    const offer = (latestTag: string) => ({ supported: true, updateAvailable: true, latestTag })

    expect(restarted.observeCheck(offer('v0.24.0'), strategy, { force: true })).toMatchObject({
      updateAvailable: true,
      failedStart: true
    })
    expect(strategy.prepare).not.toHaveBeenCalled()

    expect(restarted.observeCheck(offer('v0.24.1'), strategy).failedStart).toBeUndefined()
    expect(strategy.prepare).toHaveBeenCalledOnce()
  })

  it('exposes get/set preference via registerPrestageIpc', async () => {
    const handlers = new Map<string, (_event: unknown, ...args: unknown[]) => unknown>()

    const ipc: PrestageIpcHost = {
      handle: (channel, listener) => {
        handlers.set(channel, listener)
      }
    }

    const controller = new PrestageController({
      configPath: makeConfigPath(),
      emitStatusPatch: () => undefined,
      log: () => undefined
    })

    const strategy = makeStrategy()
    registerPrestageIpc(ipc, controller, async () => strategy)

    expect(await handlers.get('hermes:updates:prestage:get')!(null)).toEqual({ enabled: true, supported: true })
    expect(await handlers.get('hermes:updates:prestage:set')!(null, false)).toEqual({
      enabled: false,
      supported: true
    })
  })

  it('ignores an older prepared version when the feed advances and prepares the newer release instead', async () => {
    const patches: PrestageStatusPatch[] = []

    const controller = new PrestageController({
      configPath: makeConfigPath(),
      emitStatusPatch: patch => patches.push(patch),
      log: () => undefined
    })

    let prepared = '0.24.0'
    let resolveNext!: (value: { version: string }) => void

    const prepare = vi
      .fn<() => Promise<{ version: string } | null>>()
      .mockImplementationOnce(
        () =>
          new Promise(resolve => {
            resolveNext = resolve
          })
      )
      .mockResolvedValueOnce({ version: '0.25.0' })

    const strategy = makeStrategy({
      prepare,
      preparedVersion: () => prepared
    })

    // Feed has moved from 0.24.0 to 0.25.0; strategy still reports older 0.24.0 cached.
    const statusB: UpdaterStatusWire = {
      supported: true,
      mechanism: 'electron-updater',
      channel: 'canary',
      latestTag: 'v0.25.0',
      updateAvailable: true
    }

    const observed = controller.observeCheck(statusB, strategy)
    expect(observed.preparedVersion).toBeUndefined()
    expect(observed.prestageStatus).toBe('staging')
    expect(prepare).toHaveBeenCalledTimes(1)

    // Suppose that in-flight prepare() finished with stale 0.24.0 while 0.25.0 is current:
    // it must not emit ready for 0.24.0, and must trigger preparation of 0.25.0.
    prepared = '0.25.0'
    resolveNext({ version: '0.24.0' })
    await controller.waitForIdle()
    await controller.waitForIdle()

    expect(patches.some(p => p.preparedVersion === '0.24.0')).toBe(false)
    expect(patches.at(-1)).toEqual({
      preparedVersion: '0.25.0',
      prestageStatus: 'ready',
      prestageSupported: true
    })
  })

  it('publishes ready when prepare() discovers a newer release than the initial check, and clears staging if a retry still mismatches', async () => {
    const patches: PrestageStatusPatch[] = []

    const controller = new PrestageController({
      configPath: makeConfigPath(),
      emitStatusPatch: patch => patches.push(patch),
      log: () => undefined
    })

    // Initial check saw A (nothing staged yet), then strategy.prepare() fetched newer B directly from the feed.
    let prepared: string | undefined

    const strategy = makeStrategy({
      prepare: vi.fn(async () => {
        prepared = '0.25.0'

        return { version: '0.25.0' }
      }),
      preparedVersion: () => prepared
    })

    controller.observeCheck(
      {
        supported: true,
        mechanism: 'electron-updater',
        channel: 'canary',
        latestTag: 'v0.24.0',
        updateAvailable: true
      },
      strategy
    )
    await controller.waitForIdle()

    expect(patches.at(-1)).toEqual({
      preparedVersion: '0.25.0',
      prestageStatus: 'ready',
      prestageSupported: true
    })

    // Now test the retry-exhausted path: check advances to C mid-flight, both prepare calls return stale A -> must finish at idle, never stuck at staging.
    const patches2: PrestageStatusPatch[] = []

    const controller2 = new PrestageController({
      configPath: makeConfigPath(),
      emitStatusPatch: patch => patches2.push(patch),
      log: () => undefined
    })

    let finishFirst!: (value: { version: string }) => void

    const strategy2 = makeStrategy({
      prepare: vi
        .fn<() => Promise<{ version: string } | null>>()
        .mockImplementationOnce(
          () =>
            new Promise(resolve => {
              finishFirst = resolve
            })
        )
        .mockResolvedValueOnce({ version: '0.24.0' }),
      preparedVersion: () => '0.24.0'
    })

    controller2.observeCheck(
      { supported: true, mechanism: 'electron-updater', latestTag: 'v0.24.0', updateAvailable: true },
      strategy2
    )
    controller2.observeCheck(
      { supported: true, mechanism: 'electron-updater', latestTag: 'v0.26.0', updateAvailable: true },
      strategy2
    )
    finishFirst({ version: '0.24.0' })
    await controller2.waitForIdle()
    await controller2.waitForIdle()

    expect(patches2.at(-1)).toEqual({ prestageStatus: 'idle', prestageSupported: true })
  })

  it('orders release, prerelease, canary metadata, and Windows four-part versions consistently with bundle rules', async () => {
    const cases: Array<[prepared: string, target: string, expectReady: boolean]> = [
      ['0.24.0', 'v0.24.0-rc.1', true],
      ['0.24.0-rc.1', 'v0.24.0', false],
      ['0.24.0-rc.10', 'v0.24.0-rc.2', true],
      ['0.24.0-rc.2', 'v0.24.0-rc.10', false],
      ['0.24.0+canary.20261125T001400Z', 'v0.24.0+canary.20261124T001400Z', true],
      ['0.24.0+canary.20261124T001400Z', 'v0.24.0+canary.20261125T001400Z', false],
      ['26.1202.9.1000', '26.1201.2.4413', true],
      ['26.1201.2.4413', '26.1202.9.1000', false]
    ]

    for (const [prepared, target, expectReady] of cases) {
      const controller = new PrestageController({
        configPath: makeConfigPath(),
        emitStatusPatch: () => undefined,
        log: () => undefined
      })

      const strategy = makeStrategy({
        prepare: vi.fn(async () => ({ version: target.replace(/^v/, '') })),
        preparedVersion: () => prepared
      })

      const observed = controller.observeCheck(
        { supported: true, mechanism: 'electron-updater', latestTag: target, updateAvailable: true },
        strategy
      )

      await controller.waitForIdle()

      if (expectReady) {
        expect(observed.prestageStatus, `${prepared} >= ${target}`).toBe('ready')
        expect(observed.preparedVersion, `${prepared} >= ${target}`).toBe(prepared)
      } else {
        expect(observed.preparedVersion, `${prepared} < ${target}`).toBeUndefined()
      }
    }
  })
})
