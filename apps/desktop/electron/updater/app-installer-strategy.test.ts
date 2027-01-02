// updater/app-installer-strategy.test.ts — the apply-flow contract: the
// relaunch registration (marker + detached waiter) completes BEFORE the OS
// hand-off. Teardown finishes before the descriptor opens.

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { AppInstallerStrategy, parseCheckOutput } from './app-installer'
import type { AppInstallerStrategyDeps } from './app-installer'
import { createAppInstallerStrategy } from './app-installer-client'

interface StrategyFixture {
  deps: AppInstallerStrategyDeps
  calls: string[]
}

function makeDeps(over: Partial<AppInstallerStrategyDeps> = {}): StrategyFixture {
  const calls: string[] = []

  const deps: AppInstallerStrategyDeps = {
    checkPackage: async () => ({ available: true }),
    channel: 'stable',
    light: false,
    feedBaseUrl: 'https://updates.example/hermes-desktop',
    installer: {
      prepare: async () => {
        calls.push('prepare')

        return 'update.appinstaller'
      },
      open: async () => {
        calls.push('open')

        return ''
      }
    },
    teardownBundledBackend: async () => {
      calls.push('teardown')
    },
    restoreBundledBackend: async () => {
      calls.push('restore')
    },
    emitUpdateProgress: () => {},
    appVersion: '0.18.2',
    quit: () => {
      calls.push('quit')
    },
    registerPendingRelaunch: async () => {
      calls.push('relaunch-marker')

      return { automatic: true, cancel: async () => {} }
    },
    ...over
  }

  return { deps, calls }
}

describe('AppInstallerStrategy.apply', () => {
  it('fails open: a marker-write failure never blocks the update', async () => {
    const progress: string[] = []

    const { deps, calls } = makeDeps({
      registerPendingRelaunch: async () => ({ automatic: false, cancel: async () => {} }),
      emitUpdateProgress: event => {
        progress.push(event.message)
      }
    })

    const result = await new AppInstallerStrategy(deps).apply()
    expect(result.ok).toBe(true)
    expect(calls).toContain('quit')
    expect(progress.some(message => message.includes('Reopen Hermes'))).toBe(true)
  })

  it('marks the pinned download before it starts and the install only once Hermes has stopped', async () => {
    const { deps, calls } = makeDeps({
      feedBaseUrl: 'https://updates.example',
      appVersion: '0.0.1.0',
      emitUpdateProgress: event => {
        calls.push(`ui:${event.stage}`)
      },
      feed: {
        url: 'https://updates.example/releases/channel-builds/abc/win32/update.appinstaller',
        version: '0.0.2.0',
        verifyPrepared: async () => {
          calls.push('verify')
        }
      }
    })

    await new AppInstallerStrategy(deps).apply({ onStep: step => calls.push(`step:${step}`) })

    const order = ['step:fetch', 'prepare', 'verify', 'ui:restart', 'teardown', 'step:install', 'open']
    expect(calls.filter(call => order.includes(call))).toEqual(order)
  })

  it.each([
    [true, 'relaunch-marker'],
    [false, 'teardown']
  ])('a staged package is marked for install once its waiter is armed (automatic: %s)', async (automatic, before) => {
    const { deps, calls } = makeDeps({
      stagePackage: async () => ({ stagedFullName: 'Hermes_2_x64__p', version: '2' }),
      registerPendingRelaunch: async () => {
        calls.push('relaunch-marker')

        return { automatic, cancel: async () => {} }
      }
    })

    await new AppInstallerStrategy(deps).apply({ onStep: step => calls.push(`step:${step}`) })
    expect(calls[calls.indexOf('step:install') - 1]).toBe(before)
  })

  it('counts everything before the hand-off as the download step, from reading the registered feed on', async () => {
    const checked = Promise.withResolvers<{ available: boolean; sourceUri: string }>()
    const { deps, calls } = makeDeps({ feedBaseUrl: '', checkPackage: () => checked.promise })
    const steps: string[] = []

    const applied = new AppInstallerStrategy(deps).apply({ onStep: step => steps.push(step) })
    expect(steps).toEqual(['fetch'])
    expect(calls).not.toContain('prepare')
    checked.resolve({ available: true, sourceUri: 'https://registered.example/channel.appinstaller' })
    await applied
    expect(steps).toEqual(['fetch', 'install'])
  })

  it('uses the package registered source when no feed override is configured', async () => {
    const prepared: string[] = []

    const { deps, calls } = makeDeps({
      feedBaseUrl: '',
      checkPackage: async () => ({ available: true, sourceUri: 'https://registered.example/channel.appinstaller' }),
      installer: {
        prepare: async url => {
          prepared.push(url)

          return 'registered.appinstaller'
        },
        open: async () => ''
      }
    })

    expect((await new AppInstallerStrategy(deps).apply()).manual).toBe(false)
    expect(prepared).toEqual(['https://registered.example/channel.appinstaller'])
    expect(calls).toEqual(['relaunch-marker', 'teardown', 'quit'])
  })

  it.each([
    'http://external.example/update.appinstaller',
    'https://user:pass@registered.example/update.appinstaller',
    'https://registered.example/../update.appinstaller'
  ])('rejects an unsafe registered source URI before staging: %s', async (sourceUri: string): Promise<void> => {
    const { deps, calls } = makeDeps({
      feedBaseUrl: '',
      checkPackage: async () => ({ available: true, sourceUri })
    })

    await expect(new AppInstallerStrategy(deps).apply()).rejects.toThrow()
    expect(calls).toEqual([])
  })

  it('uses an exact descriptor without a Python check, and rejects unverified prepared packages before teardown', async (): Promise<void> => {
    const { deps, calls } = makeDeps({
      checkPackage: async (): Promise<never> => {
        throw new Error('Dynamic channels do not query the registered moving feed')
      },
      feed: {
        url: 'https://updates.example/releases/channel-builds/abc/win32/update.appinstaller',
        version: '0.0.2.0',
        verifyPrepared: async (): Promise<void> => {
          calls.push('verify')
          throw new Error('wrong signature')
        }
      },
      appVersion: '0.0.1.0',
      feedBaseUrl: 'https://updates.example',
      installer: {
        prepare: async (url: string): Promise<string> => {
          calls.push(url)

          return 'pinned.appinstaller'
        },
        open: async (): Promise<string> => {
          calls.push('open')

          return ''
        }
      }
    })

    const strategy = new AppInstallerStrategy(deps)
    expect(await strategy.check()).toMatchObject({ updateAvailable: true })
    await expect(strategy.apply()).rejects.toThrow('wrong signature')
    expect(calls).toContain('https://updates.example/releases/channel-builds/abc/win32/update.appinstaller')
    expect(calls).not.toContain('teardown')
    expect(calls).not.toContain('open')
  })

  it('no feed URL → manual card, no teardown, no quit', async () => {
    const { deps, calls } = makeDeps({ feedBaseUrl: '' })
    const result = await new AppInstallerStrategy(deps).apply()
    expect(result).toEqual({ ok: true, manual: true, bundled: true, mechanism: 'app-installer' })
    expect(calls).toEqual([])
  })

  it('stages the MSIX before stopping the backend and hands stagedFullName to the detached waiter without opening App Installer UI', async () => {
    const handoffs: unknown[] = []
    const stages: string[] = []
    let backendRunning = true

    const { deps, calls } = makeDeps({
      stagePackage: async (file, url, onProgress) => {
        expect(backendRunning).toBe(true)
        expect(file).toBe('update.appinstaller')
        expect(url).toBe('https://updates.example/hermes-desktop/win32/stable/stable.appinstaller')
        calls.push('stage')
        onProgress({ stage: 'fetch', message: 'Staging package', percent: 50 })

        return {
          stagedFullName: 'NousResearch.HermesBundled_26.1201.2.4413_x64__e60prshbsznhj',
          version: '26.1201.2.4413'
        }
      },
      registerPendingRelaunch: async (_fromVersion, handoff) => {
        calls.push('relaunch-marker')
        handoffs.push(handoff)

        return { automatic: true, cancel: async () => {} }
      },
      teardownBundledBackend: async () => {
        backendRunning = false
        calls.push('teardown')
      },
      emitUpdateProgress: event => {
        stages.push(event.stage)
      }
    })

    const result = await new AppInstallerStrategy(deps).apply()
    expect(result).toEqual({
      ok: true,
      manual: false,
      bundled: true,
      handedOff: true,
      mechanism: 'app-installer'
    })
    expect(calls).toEqual(['prepare', 'stage', 'relaunch-marker', 'teardown', 'quit'])
    expect(calls).not.toContain('open')
    expect(handoffs).toEqual([
      {
        stagedPackageFullName: 'NousResearch.HermesBundled_26.1201.2.4413_x64__e60prshbsznhj',
        fallbackInstallerFile: 'update.appinstaller'
      }
    ])
    expect(stages).toEqual(['fetch', 'fetch', 'restart'])
  })

  it('keeps the backend alive when pre-stop staging fails', async () => {
    const stages: string[] = []

    const { deps, calls } = makeDeps({
      stagePackage: async () => {
        calls.push('stage')
        throw new Error('Network unreachable (0x80072EE7)')
      },
      emitUpdateProgress: event => {
        stages.push(event.stage)
      }
    })

    await expect(new AppInstallerStrategy(deps).apply()).rejects.toThrow('Network unreachable')
    expect(calls).toEqual(['prepare', 'stage'])
    expect(stages.at(-1)).toBe('error')
  })

  it('returns updateAvailable=false without teardown when staging reports alreadyCurrent', async () => {
    const { deps, calls } = makeDeps({
      stagePackage: async () => {
        calls.push('stage')

        return { alreadyCurrent: true, version: '26.1201.2.4413' }
      }
    })

    const result = await new AppInstallerStrategy(deps).apply()
    expect(result).toEqual({ ok: true, updateAvailable: false, bundled: true, mechanism: 'app-installer' })
    expect(calls).toEqual(['prepare', 'stage'])
  })

  it('falls back to opening App Installer UI when the detached waiter cannot start after staging', async () => {
    const { deps, calls } = makeDeps({
      stagePackage: async () => {
        calls.push('stage')

        return {
          stagedFullName: 'NousResearch.HermesBundled_26.1201.2.4413_x64__e60prshbsznhj',
          version: '26.1201.2.4413'
        }
      },
      registerPendingRelaunch: async () => {
        calls.push('relaunch-marker')

        return { automatic: false, cancel: async () => {} }
      }
    })

    const result = await new AppInstallerStrategy(deps).apply()
    expect(result.ok).toBe(true)
    expect(calls).toEqual(['prepare', 'stage', 'relaunch-marker', 'teardown', 'open', 'quit'])
  })

  it('falls back to App Installer UI when stagePackage returns null', async () => {
    const { deps, calls } = makeDeps({
      stagePackage: async () => {
        calls.push('stage')

        return null
      }
    })

    const result = await new AppInstallerStrategy(deps).apply()
    expect(result.ok).toBe(true)
    expect(calls).toEqual(['prepare', 'stage', 'relaunch-marker', 'teardown', 'open', 'quit'])
  })
})

it.each([
  [0, '{"available":true,"availability":"Available"}', true, undefined],
  [0, '{"available":false}', false, undefined],
  [2, '{"available":null,"error":"winrt missing"}', undefined, 'winrt missing'],
  [0, '', undefined, 'checker returned no availability'],
  [1, 'boom', undefined, 'checker exited 1'],
  [0, '{"available":"yes"}', undefined, 'checker returned no availability']
] as const)(
  'checker %s %s → available=%s error=%s',
  async (code: number, stdout: string, available: boolean | undefined, error: string | undefined): Promise<void> => {
    const { deps }: ReturnType<typeof makeDeps> = makeDeps({
      checkPackage: async () => parseCheckOutput(code, stdout)
    })

    expect(await new AppInstallerStrategy(deps).check()).toMatchObject({
      supported: true,
      mechanism: 'app-installer',
      currentVersion: '0.18.2',
      updateAvailable: available,
      error
    })
  }
)

it.each([
  ['stable', false, 'win32/stable/stable.appinstaller'],
  ['canary', true, 'win32/light/canary/canary.appinstaller']
] as const)(
  'stages %s light=%s from its feed and reports open errors',
  async (channel: 'stable' | 'canary', light: boolean, suffix: string): Promise<void> => {
    const { deps, calls }: ReturnType<typeof makeDeps> = makeDeps({
      channel,
      light,
      installer: {
        prepare: async (url: string): Promise<string> => {
          expect(url).toBe(`https://updates.example/hermes-desktop/${suffix}`)

          return 'update.appinstaller'
        },
        open: async (file: string): Promise<string> => {
          expect(file).toBe('update.appinstaller')

          return 'No file association'
        }
      }
    })

    await expect(new AppInstallerStrategy(deps).apply()).rejects.toThrow('No file association')
    expect(calls).toEqual(['relaunch-marker', 'teardown', 'restore'])
  }
)

it('pinned channel feeds skip pre-stop staging and preserve verified App Installer handoff', async (): Promise<void> => {
  const events: string[] = []

  const { deps } = makeDeps({
    appVersion: '26.1130.23.2922',
    feed: {
      url: 'https://updates.example/hermes-desktop/win32/channel/channel.appinstaller',
      version: '26.1201.2.4413',
      verifyPrepared: async (): Promise<void> => {
        events.push('verify-prepared')
      }
    },
    stagePackage: async () => {
      events.push('stage-package')

      return { stagedFullName: 'NousResearch.HermesBundledCanary_26.1201.2.4413_x64__e60prshbsznhj' }
    },
    installer: {
      prepare: async (): Promise<string> => {
        events.push('prepare')

        return 'C:\\temp\\channel.appinstaller'
      },
      open: async (): Promise<string> => {
        events.push('open')

        return ''
      }
    },
    teardownBundledBackend: (): void => {
      events.push('teardown')
    },
    quit: (): void => {
      events.push('quit')
    }
  })

  const result = await new AppInstallerStrategy(deps).apply()

  expect(result.handedOff).toBe(true)
  expect(events).toEqual(['prepare', 'verify-prepared', 'teardown', 'open', 'quit'])
})

it('pre-stages MSIX in the background while Hermes runs so apply skips staging and restarts immediately', async (): Promise<void> => {
  const events: string[] = []
  let registeredHandoff: unknown

  const { deps } = makeDeps({
    appVersion: '26.1130.23.2922',
    checkPackage: async () => ({ available: true }),
    installer: {
      prepare: async (): Promise<string> => {
        events.push('prepare-descriptor')

        return 'C:\\temp\\canary.appinstaller'
      },
      open: async (): Promise<string> => {
        events.push('open-appinstaller')

        return ''
      }
    },
    stagePackage: async () => {
      events.push('stage-msix')

      return {
        stagedFullName: 'NousResearch.HermesBundledCanary_26.1201.2.4413_x64__e60prshbsznhj',
        version: '26.1201.2.4413'
      }
    },
    teardownBundledBackend: (): void => {
      events.push('teardown')
    },
    registerPendingRelaunch: async (_from, handoff) => {
      events.push('register-relaunch')
      registeredHandoff = handoff

      return { automatic: true, cancel: async () => undefined }
    },
    quit: (): void => {
      events.push('quit')
    }
  })

  const strategy = new AppInstallerStrategy(deps)
  expect(strategy.canPrestage).toBe(true)
  expect(await strategy.prepare()).toEqual({ version: '26.1201.2.4413' })
  expect(events).toEqual(['prepare-descriptor', 'stage-msix'])
  expect(await strategy.check()).toMatchObject({
    updateAvailable: true,
    preparedVersion: '26.1201.2.4413',
    prestageStatus: 'ready',
    prestageSupported: true
  })

  events.length = 0
  const result = await strategy.apply()
  expect(result.handedOff).toBe(true)
  expect(events).toEqual(['register-relaunch', 'teardown', 'quit'])
  expect(registeredHandoff).toEqual({
    stagedPackageFullName: 'NousResearch.HermesBundledCanary_26.1201.2.4413_x64__e60prshbsznhj',
    fallbackInstallerFile: 'C:\\temp\\canary.appinstaller'
  })
})

it('invalidates a pre-staged MSIX and stages the newer release when the feed advances from A to B', async (): Promise<void> => {
  let feedVersion = '26.1201.2.4413'
  const stagedVersions: string[] = []
  let registeredHandoff: unknown

  const { deps } = makeDeps({
    appVersion: '26.1130.23.2922',
    checkPackage: async () => ({ available: true }),
    installer: {
      prepare: async () => `C:\\temp\\canary-${feedVersion}.appinstaller`,
      open: async () => ''
    },
    readDescriptorVersion: async () => feedVersion,
    stagePackage: async () => {
      stagedVersions.push(feedVersion)

      return {
        stagedFullName: `NousResearch.HermesBundledCanary_${feedVersion}_x64__e60prshbsznhj`,
        version: feedVersion
      }
    },
    registerPendingRelaunch: async (_from, handoff) => {
      registeredHandoff = handoff

      return { automatic: true, cancel: async () => undefined }
    }
  })

  const strategy = new AppInstallerStrategy(deps)
  expect(await strategy.prepare()).toEqual({ version: '26.1201.2.4413' })
  expect(await strategy.check()).toMatchObject({
    updateAvailable: true,
    latestTag: '26.1201.2.4413',
    preparedVersion: '26.1201.2.4413',
    prestageStatus: 'ready'
  })

  // Publisher advances feed to B before the user restarts.
  feedVersion = '26.1202.9.1000'
  const afterAdvance = await strategy.check()
  expect(afterAdvance.latestTag).toBe('26.1202.9.1000')
  expect(afterAdvance.preparedVersion).toBeUndefined()
  expect(afterAdvance.prestageStatus).toBeUndefined()

  // Re-stage A and advance directly to B before apply() without an intervening check().
  feedVersion = '26.1201.2.4413'
  await strategy.prepare()
  feedVersion = '26.1202.9.1000'

  const result = await strategy.apply()
  expect(result.handedOff).toBe(true)
  expect(stagedVersions).toEqual(['26.1201.2.4413', '26.1201.2.4413', '26.1202.9.1000'])
  expect(registeredHandoff).toEqual({
    stagedPackageFullName: 'NousResearch.HermesBundledCanary_26.1202.9.1000_x64__e60prshbsznhj',
    fallbackInstallerFile: 'C:\\temp\\canary-26.1202.9.1000.appinstaller'
  })
})

it('falls back to the already-staged MSIX when offline during apply and serializes concurrent descriptor reads', async (): Promise<void> => {
  let feedVersion = '26.1201.2.4413'
  let offline = false
  let activePrepares = 0
  let maxConcurrentPrepares = 0
  let registeredHandoff: unknown

  const { deps } = makeDeps({
    appVersion: '26.1130.23.2922',
    checkPackage: async () => ({ available: true }),
    installer: {
      prepare: async () => {
        if (offline) {
          throw new Error('ENETUNREACH')
        }

        activePrepares += 1
        maxConcurrentPrepares = Math.max(maxConcurrentPrepares, activePrepares)
        await new Promise(resolve => setTimeout(resolve, 10))
        activePrepares -= 1

        return `C:\\temp\\canary-${feedVersion}.appinstaller`
      },
      open: async () => ''
    },
    readDescriptorVersion: async () => feedVersion,
    stagePackage: async () => ({
      stagedFullName: `NousResearch.HermesBundledCanary_${feedVersion}_x64__e60prshbsznhj`,
      version: feedVersion
    }),
    registerPendingRelaunch: async (_from, handoff) => {
      registeredHandoff = handoff

      return { automatic: true, cancel: async () => undefined }
    }
  })

  const strategy = new AppInstallerStrategy(deps)
  // Concurrent check() + prepare() must never overlap installer.prepare() on the shared temp file.
  await Promise.all([strategy.check(), strategy.prepare()])
  expect(maxConcurrentPrepares).toBe(1)

  // Lose connectivity after staging succeeded: Restart to update must still hand off the staged package.
  offline = true
  const result = await strategy.apply()
  expect(result.handedOff).toBe(true)
  expect(registeredHandoff).toEqual({
    stagedPackageFullName: 'NousResearch.HermesBundledCanary_26.1201.2.4413_x64__e60prshbsznhj',
    fallbackInstallerFile: 'C:\\temp\\canary-26.1201.2.4413.appinstaller'
  })
})

it('installs the pre-staged MSIX when the package check stops naming its source before apply', async (): Promise<void> => {
  let sourceKnown = true
  let registeredHandoff: unknown
  const events: string[] = []

  const { deps, calls } = makeDeps({
    appVersion: '26.1130.23.2922',
    feedBaseUrl: '',
    checkPackage: async () =>
      sourceKnown
        ? { available: true, sourceUri: 'https://registered.example/channel.appinstaller' }
        : { available: null, error: 'availability unknown: UNKNOWN' },
    emitUpdateProgress: event => void events.push(event.stage),
    stagePackage: async () => ({
      stagedFullName: 'NousResearch.HermesBundled_26.1201.2.4413_x64__e60prshbsznhj',
      version: '26.1201.2.4413'
    }),
    registerPendingRelaunch: async (_from, handoff) => {
      registeredHandoff = handoff

      return { automatic: true, cancel: async () => undefined }
    }
  })

  const strategy = new AppInstallerStrategy(deps)
  expect(await strategy.prepare()).toEqual({ version: '26.1201.2.4413' })

  sourceKnown = false
  const result = await strategy.apply()
  expect(result).toMatchObject({ ok: true, manual: false, handedOff: true })
  expect(events).not.toContain('manual')
  expect(calls).toContain('quit')
  expect(registeredHandoff).toEqual({
    stagedPackageFullName: 'NousResearch.HermesBundled_26.1201.2.4413_x64__e60prshbsznhj',
    fallbackInstallerFile: 'update.appinstaller'
  })
})

describe('work that starts while the update downloads', () => {
  const chat = { kind: 'chat', title: 'Long report' }
  let now = 0

  beforeEach(() => {
    now = 1_000
    vi.spyOn(performance, 'now').mockImplementation(() => now)
  })

  afterEach(() => void vi.restoreAllMocks())

  const asks = (calls: string[], work: readonly unknown[]) => async () => {
    calls.push('ask')

    return work
  }

  const downloading = (calls: string[], takes = 60_000) => async () => {
    calls.push('stage')
    await Promise.resolve()
    now += takes

    return { stagedFullName: 'Hermes_2', version: '2.0.0.0' }
  }

  it.each([
    ['this press started', 60_000, async () => null],
    ['this press started and finished at once', 0, async () => null],
    ['was already under way', 60_000, (strategy: AppInstallerStrategy) => strategy.prepare()],
    ['was almost done', 500, (strategy: AppInstallerStrategy) => strategy.prepare()]
  ])('stops the install before anything is torn down, and the confirmed one does not download again: a download %s', async (_case, takes, begin) => {
    const stages: string[] = []
    const { deps, calls } = makeDeps({ emitUpdateProgress: event => void stages.push(event.stage) })
    const strategy = new AppInstallerStrategy({ ...deps, activeWork: asks(calls, [chat]), stagePackage: downloading(calls, takes) })
    const background = begin(strategy)

    await expect(strategy.apply()).resolves.toEqual({
      ok: false,
      mechanism: 'app-installer',
      error: 'active-work',
      activeWork: [chat]
    })
    await background
    expect(calls).toEqual(['prepare', 'stage', 'ask'])
    // Every window followed the download; this one takes them all back.
    expect(stages.at(-1)).toBe('activeWork')

    calls.length = 0
    await expect(strategy.apply({ confirmActiveWork: true })).resolves.toMatchObject({ handedOff: true })
    expect(calls).toEqual(['relaunch-marker', 'teardown', 'quit'])
  })

  it('stops one downloaded before when looking for a newer one took a while', async () => {
    const { deps, calls } = makeDeps()

    const strategy = new AppInstallerStrategy({
      ...deps,
      activeWork: asks(calls, [chat]),
      readDescriptorVersion: async () => {
        now += 10_000

        return '2.0.0.0'
      },
      stagePackage: downloading(calls)
    })

    await strategy.prepare()

    await expect(strategy.apply()).resolves.toMatchObject({ error: 'active-work' })
    expect(calls.filter(call => call === 'stage')).toHaveLength(1)
    expect(calls).not.toContain('teardown')
  })

  it('stops a channel update too', async () => {
    const { deps, calls } = makeDeps({
      appVersion: '1.0.0.0',
      feed: {
        url: 'https://updates.example/hermes-desktop/channel-builds/abc/win32/update.appinstaller',
        version: '2.0.0.0',
        verifyPrepared: async () => {
          calls.push('verify')
          now += 60_000
        }
      }
    })

    await expect(new AppInstallerStrategy({ ...deps, activeWork: asks(calls, [chat]) }).apply()).resolves.toMatchObject({
      error: 'active-work'
    })
    expect(calls).toEqual(['prepare', 'verify', 'ask'])
  })

  it('does not stop it when nothing runs, and is not asked about when it was downloaded before or the user confirmed', async () => {
    const idle = makeDeps()
    const slow = { ...idle.deps, activeWork: asks(idle.calls, []), stagePackage: downloading(idle.calls) }
    await expect(new AppInstallerStrategy(slow).apply()).resolves.toMatchObject({ handedOff: true })
    expect(idle.calls).toEqual(['prepare', 'stage', 'ask', 'relaunch-marker', 'teardown', 'quit'])

    const quick = makeDeps()
    const staged = new AppInstallerStrategy({ ...quick.deps, activeWork: asks(quick.calls, [chat]), stagePackage: downloading(quick.calls) })
    await staged.prepare()
    await expect(staged.apply()).resolves.toMatchObject({ handedOff: true })
    expect(quick.calls).not.toContain('ask')

    const confirmed = makeDeps()
    const sure = { ...confirmed.deps, activeWork: asks(confirmed.calls, [chat]), stagePackage: downloading(confirmed.calls) }
    await expect(new AppInstallerStrategy(sure).apply({ confirmActiveWork: true })).resolves.toMatchObject({ handedOff: true })
    expect(confirmed.calls).not.toContain('ask')
  })
})

describe('AppInstallerStrategy.activeWork', () => {
  const client = (activeWork?: AppInstallerStrategyDeps['activeWork']) =>
    createAppInstallerStrategy({
      ...makeDeps().deps, activeWork, app: { getPath: () => '', quit: () => {} }, openPath: async () => '',
      identityName: 'Hermes', resourcesPath: '', log: () => {}
    })

  it('names what the package gateways are doing, and nothing for Light, which runs none', async () => {
    await expect(client(async () => [{ kind: 'chat' }]).activeWork()).resolves.toEqual([{ kind: 'chat' }])
    await expect(client().activeWork()).resolves.toEqual([])
  })
})

describe('AppInstallerStrategy.check releaseTag', () => {
  it('emits channel, preserves raw quad in latestTag for prestage, and attaches resolved releaseTag', async () => {
    const resolveReleaseTag = vi.fn(async () => 'v0.28.0-canary.1')

    const { deps } = makeDeps({
      channel: 'canary',
      appVersion: '26.1130.23.2922',
      checkPackage: async () => ({ available: true }),
      readDescriptorVersion: async () => '26.1201.2.4413',
      resolveReleaseTag,
      stagePackage: async () => ({
        stagedFullName: 'NousResearch.HermesBundledCanary_26.1201.2.4413_x64__e60prshbsznhj',
        version: '26.1201.2.4413'
      })
    })

    const strategy = new AppInstallerStrategy(deps)
    expect(await strategy.prepare()).toEqual({ version: '26.1201.2.4413' })
    expect(await strategy.check()).toMatchObject({
      updateAvailable: true,
      channel: 'canary',
      latestTag: '26.1201.2.4413',
      releaseTag: 'v0.28.0-canary.1',
      prestageSupported: true,
      preparedVersion: '26.1201.2.4413',
      prestageStatus: 'ready'
    })
    expect(resolveReleaseTag).toHaveBeenCalledTimes(1)
    expect(resolveReleaseTag).toHaveBeenCalledWith('26.1201.2.4413')
  })

  it.each([
    ['returns null', async (): Promise<string | null> => null],
    [
      'rejects',
      async (): Promise<string | null> => {
        throw new Error('network error')
      }
    ]
  ])('succeeds with channel and no releaseTag when resolveReleaseTag %s', async (_label, resolveReleaseTag) => {
    const { deps } = makeDeps({
      channel: 'canary',
      checkPackage: async () => ({ available: true }),
      readDescriptorVersion: async () => '26.1201.2.4413',
      resolveReleaseTag,
      stagePackage: async () => ({
        stagedFullName: 'NousResearch.HermesBundledCanary_26.1201.2.4413_x64__e60prshbsznhj',
        version: '26.1201.2.4413'
      })
    })

    const status = await new AppInstallerStrategy(deps).check()
    expect(status).toMatchObject({
      updateAvailable: true,
      channel: 'canary',
      latestTag: '26.1201.2.4413',
      error: undefined
    })
    expect(status.releaseTag).toBeUndefined()
    expect('releaseTag' in status).toBe(false)
  })

  it('does not invoke resolveReleaseTag when available is false', async () => {
    const resolveReleaseTag = vi.fn(async () => 'v0.28.0')

    const { deps } = makeDeps({
      channel: 'stable',
      checkPackage: async () => ({ available: false }),
      readDescriptorVersion: async () => '26.1201.2.4413',
      resolveReleaseTag,
      stagePackage: async () => ({
        stagedFullName: 'NousResearch.HermesBundled_26.1201.2.4413_x64__e60prshbsznhj',
        version: '26.1201.2.4413'
      })
    })

    const status = await new AppInstallerStrategy(deps).check()
    expect(status).toMatchObject({ updateAvailable: false, channel: 'stable' })
    expect(status.releaseTag).toBeUndefined()
    expect(resolveReleaseTag).not.toHaveBeenCalled()
  })
})
