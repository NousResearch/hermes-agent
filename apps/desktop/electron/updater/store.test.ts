import { describe, expect, it, vi } from 'vitest'

import { StoreStrategy, type StoreStrategyDeps } from './store'

function dependencies(failAt?: string): { deps: StoreStrategyDeps; calls: string[] } {
  const calls: string[] = []

  const record = async (name: string): Promise<void> => {
    calls.push(name)

    if (name === failAt) {
      throw new Error(`${name} failed`)
    }
  }

  return {
    calls,
    deps: {
      run: async mode => {
        await record(mode)

        return { available: true, packages: ['package-v2'], ok: true }
      },
      appVersion: '1.0.0',
      registerPendingRelaunch: async () => {
        await record('register')

        return { automatic: true, cancel: () => record('cancel') }
      },
      teardown: () => record('teardown'),
      restore: () => record('restore'),
      quit: () => {
        calls.push('quit')
      },
      emitProgress: () => {}
    }
  }
}

describe('Microsoft Store update lifecycle', () => {
  it('requires automatic relaunch and cancels registration without stopping the backend', async (): Promise<void> => {
    const { deps, calls } = dependencies()
    deps.registerPendingRelaunch = async (): Promise<
      Awaited<ReturnType<StoreStrategyDeps['registerPendingRelaunch']>>
    > => ({
      automatic: false,
      cancel: async (): Promise<void> => {
        calls.push('cancel')
      }
    })
    await expect(new StoreStrategy(deps).apply()).rejects.toThrow('Could not register automatic relaunch')
    expect(calls).toEqual(['download', 'cancel'])
  })

  it('downloads before shutdown, owns relaunch before install, and keeps no-update non-destructive', async () => {
    const { deps, calls } = dependencies()
    const strategy = new StoreStrategy(deps)
    expect((await strategy.check()).updateAvailable).toBe(true)
    calls.length = 0
    expect(await strategy.apply()).toMatchObject({ ok: true, handedOff: true, mechanism: 'microsoft-store' })
    expect(calls).toEqual(['download', 'register', 'teardown', 'install', 'quit'])

    const idle = new StoreStrategy({ ...deps, run: async () => ({ available: false, packages: [], ok: true }) })
    calls.length = 0
    expect(await idle.apply()).toMatchObject({ ok: true, updateAvailable: false })
    expect(calls).toEqual([])
  })

  it.each(['download', 'register', 'teardown', 'install'])(
    'a %s failure never quits and restores only after shutdown began',
    async failAt => {
      const { deps, calls } = dependencies(failAt)
      await expect(new StoreStrategy(deps).apply()).rejects.toThrow(`${failAt} failed`)
      expect(calls).not.toContain('quit')
      expect(calls.includes('restore')).toBe(['teardown', 'install'].includes(failAt))
      expect(calls.includes('cancel')).toBe(['teardown', 'install'].includes(failAt))
    }
  )

  it('refuses unknown availability and preserves cancellation plus restore errors', async () => {
    const { deps, calls } = dependencies('install')

    const unknown = new StoreStrategy({
      ...deps,
      run: async () => ({ available: null, packages: [], ok: false, error: 'not Store acquired' })
    })

    expect(await unknown.check()).toMatchObject({ error: 'not Store acquired', updateAvailable: false })
    await expect(unknown.apply()).rejects.toThrow('not Store acquired')
    expect(calls).toEqual([])

    const broken = new StoreStrategy({
      ...deps,
      registerPendingRelaunch: async () => ({
        automatic: true,
        cancel: async () => {
          throw new Error('cancel failed')
        }
      }),
      restore: async () => {
        throw new Error('restore failed')
      }
    })

    await expect(broken.apply()).rejects.toThrow('install failed; cancel failed; restore failed')
  })

  it('says it is waiting for background work while the gateways drain before the install', async () => {
    const { deps, calls } = dependencies()
    deps.emitProgress = progress => {
      calls.push(`progress:${progress.stage}`)
    }
    await new StoreStrategy(deps).apply()
    expect(calls).toEqual(['progress:fetch', 'download', 'progress:prepare', 'register', 'teardown', 'progress:restart', 'install', 'quit'])
  })

  it('forwards channel and resolves releaseTag from the main package matching identityName', async () => {
    const { deps } = dependencies()
    const resolveReleaseTag = vi.fn(async () => 'v0.28.0')

    const strategy = new StoreStrategy({
      ...deps,
      channel: 'stable',
      identityName: 'NousResearchInc.HermesAgent',
      resolveReleaseTag,
      run: async () => ({
        ok: true,
        available: true,
        packages: [
          'NousResearchInc.HermesAgent.Optional_1.0.0.0_x64__e60prshbsznhj',
          'NousResearchInc.HermesAgent_26.1201.2.4_x64__e60prshbsznhj'
        ]
      })
    })

    expect(await strategy.check()).toMatchObject({
      supported: true,
      mechanism: 'microsoft-store',
      channel: 'stable',
      currentVersion: '1.0.0',
      updateAvailable: true,
      releaseTag: 'v0.28.0',
      error: undefined
    })
    expect(resolveReleaseTag).toHaveBeenCalledTimes(1)
    expect(resolveReleaseTag).toHaveBeenCalledWith('26.1201.2.4')
  })

  it.each([
    ['returns null', async (): Promise<string | null> => null],
    [
      'rejects',
      async (): Promise<string | null> => {
        throw new Error('network error')
      }
    ]
  ])('keeps check succeeding without releaseTag when resolveReleaseTag %s', async (_label, resolveReleaseTag) => {
    const { deps } = dependencies()

    const strategy = new StoreStrategy({
      ...deps,
      channel: 'canary',
      identityName: 'NousResearchInc.HermesAgentCanary',
      resolveReleaseTag,
      run: async () => ({
        ok: true,
        available: true,
        packages: ['NousResearchInc.HermesAgentCanary_26.1201.2.4_x64__e60prshbsznhj']
      })
    })

    const status = await strategy.check()
    expect(status).toMatchObject({
      channel: 'canary',
      updateAvailable: true,
      error: undefined
    })
    expect(status.releaseTag).toBeUndefined()
    expect('releaseTag' in status).toBe(false)
  })

  it.each([
    { available: false, ok: true },
    { available: null, ok: false, error: 'not Store acquired' }
  ])('does not invoke resolveReleaseTag when available is $available', async reply => {
    const { deps } = dependencies()
    const resolveReleaseTag = vi.fn(async () => 'v0.28.0')

    const strategy = new StoreStrategy({
      ...deps,
      channel: 'stable',
      identityName: 'NousResearchInc.HermesAgent',
      resolveReleaseTag,
      run: async () => ({ ...reply, packages: ['NousResearchInc.HermesAgent_26.1201.2.4_x64__e60prshbsznhj'] })
    })

    const status = await strategy.check()
    expect(status.channel).toBe('stable')
    expect(status.updateAvailable).toBe(false)
    expect(status.releaseTag).toBeUndefined()
    expect(resolveReleaseTag).not.toHaveBeenCalled()
  })
})
