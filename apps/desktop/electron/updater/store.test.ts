import { describe, expect, it } from 'vitest'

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
    expect(calls).toEqual([
      'progress:fetch',
      'download',
      'progress:prepare',
      'register',
      'teardown',
      'progress:restart',
      'install',
      'quit'
    ])
  })

  it('forwards channel when configured and omits it otherwise without setting releaseTag', async () => {
    const { deps } = dependencies()
    const withChannel = new StoreStrategy({
      ...deps,
      channel: 'stable',
      run: async () => ({
        ok: true,
        available: true,
        packages: ['NousResearchInc.HermesAgent_2026.8429.1051.3_x64__e60prshbsznhj']
      })
    })

    const configured = await withChannel.check()
    expect(configured).toMatchObject({
      supported: true,
      mechanism: 'microsoft-store',
      channel: 'stable',
      currentVersion: '1.0.0',
      updateAvailable: true,
      error: undefined
    })
    expect(configured.releaseTag).toBeUndefined()
    expect('releaseTag' in configured).toBe(false)
    expect(configured.latestTag).toBeUndefined()

    const withoutChannel = await new StoreStrategy(deps).check()
    expect(withoutChannel.channel).toBeUndefined()
    expect('channel' in withoutChannel).toBe(false)
  })
})
