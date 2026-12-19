import { describe, expect, it } from 'vitest'

import { STORE_GATEWAY_EXIT_WAIT_SECONDS } from './package-update-gateways'
import {
  createStoreStrategy,
  STORE_INSTALL_TIMEOUT_MS,
  STORE_RELAUNCH_WAITER_BASE_TIMEOUT_SECONDS,
  storeRelaunchWaiterTimeoutSeconds
} from './store-client'

it('the production runner passes modes, full HWND and isolated payload imports', async () => {
  const calls: {
    python: string
    args: readonly string[]
    env?: NodeJS.ProcessEnv
    timeout?: number
    waitForExit?: boolean
  }[] = []

  const handle = Buffer.alloc(8)
  handle.writeBigUInt64LE(0x1234567887654321n)

  const strategy = createStoreStrategy({
    python: 'packaged-python.exe',
    module: 'hermes_cli.windows_store_update',
    pythonPath: 'payload-core;payload-deps',
    env: { PYTHONHOME: 'foreign', VIRTUAL_ENV: 'foreign', PYTHONPATH: 'foreign' },
    windowHandle: () => handle,
    appVersion: '1.0.0',
    teardown: async () => {},
    restore: async () => {},
    quit: () => {},
    emitProgress: () => {},
    registerPendingRelaunch: async () => ({ automatic: true, cancel: async () => {} }),
    run: async (python, script, deps) => {
      calls.push({
        python,
        args: [script, ...(deps?.args ?? [])],
        env: deps?.env,
        timeout: deps?.timeoutMs,
        waitForExit: deps?.waitForExit
      })

      return {
        code: deps?.args?.includes('check') ? 2 : 0,
        stdout: JSON.stringify({ ok: true, available: true, packages: ['package-v2'] })
      }
    }
  })

  await strategy.check()
  await strategy.apply()
  expect(calls.map(call => call.args)).toEqual(
    ['check', 'download', 'install'].map(mode => [
      'hermes_cli.windows_store_update',
      '--mode',
      mode,
      '--hwnd',
      '1311768467139281697'
    ])
  )
  expect(calls.every(call => call.python === 'packaged-python.exe')).toBe(true)
  expect(
    calls.every(
      call => call.env?.PYTHONPATH === 'payload-core;payload-deps' && !call.env.PYTHONHOME && !call.env.VIRTUAL_ENV
    )
  ).toBe(true)
  expect(calls[1].timeout).toBeGreaterThan(calls[0].timeout!)
  expect(calls.map(call => call.waitForExit)).toEqual([false, true, true])
})

describe('Store runner refuses unusable replies', () => {
  it.each([
    { code: 1, stdout: '{"ok":true,"available":false}' },
    { code: 0, stdout: '{"ok":true,"available":null}' },
    { code: 0, stdout: 'not-json' }
  ])('does not turn $stdout into a current-version verdict', async response => {
    const strategy = createStoreStrategy({
      python: 'python',
      module: 'checker',
      pythonPath: 'deps',
      env: {},
      windowHandle: () => Buffer.alloc(8, 1),
      appVersion: '1',
      teardown: async () => {},
      restore: async () => {},
      quit: () => {},
      emitProgress: () => {},
      registerPendingRelaunch: async () => ({ automatic: true, cancel: async () => {} }),
      run: async () => response
    })

    const status = await strategy.check()
    expect(status.error).toBeTruthy()
    expect(status.updateAvailable).toBe(false)
    await expect(strategy.apply()).rejects.toThrow()
  })
})

describe('Store relaunch waiter timeout budget', () => {
  it('adds STORE_GATEWAY_EXIT_WAIT_SECONDS while preserving the prior margin over the Store install timeout', () => {
    const priorMarginSeconds = STORE_RELAUNCH_WAITER_BASE_TIMEOUT_SECONDS - STORE_INSTALL_TIMEOUT_MS / 1000
    const budgetSeconds = storeRelaunchWaiterTimeoutSeconds(STORE_GATEWAY_EXIT_WAIT_SECONDS)

    expect(priorMarginSeconds).toBe(30)
    expect(budgetSeconds).toBe(STORE_RELAUNCH_WAITER_BASE_TIMEOUT_SECONDS + STORE_GATEWAY_EXIT_WAIT_SECONDS)
    expect(budgetSeconds - (STORE_INSTALL_TIMEOUT_MS / 1000 + STORE_GATEWAY_EXIT_WAIT_SECONDS)).toBe(priorMarginSeconds)
  })

  it('keeps the relaunch waiter alive through a delayed gateway drain followed by a late successful install', async () => {
    let virtualNowSeconds = 0
    let registeredAtSeconds = -1
    let registeredTimeoutSeconds = -1
    let quitAtSeconds = -1

    const strategy = createStoreStrategy({
      python: 'packaged-python.exe',
      module: 'hermes_cli.windows_store_update',
      pythonPath: 'payload',
      env: {},
      windowHandle: () => Buffer.alloc(8, 1),
      appVersion: '1.0.0',
      registerPendingRelaunch: async () => {
        registeredAtSeconds = virtualNowSeconds
        registeredTimeoutSeconds = storeRelaunchWaiterTimeoutSeconds(STORE_GATEWAY_EXIT_WAIT_SECONDS)

        return { automatic: true, cancel: async () => {} }
      },
      teardown: async () => {
        // Simulated 55 s gateway drain during prepare.
        virtualNowSeconds += 55
      },
      restore: async () => {},
      quit: () => {
        quitAtSeconds = virtualNowSeconds
      },
      emitProgress: () => {},
      run: async (_python, _module, opts) => {
        if (opts?.args?.includes('install')) {
          // Simulated 15 s query + 1,795 s consent/install = 1,810 s.
          virtualNowSeconds += 1810
        }

        return { code: 0, stdout: JSON.stringify({ ok: true, available: true, packages: ['package-v2'] }) }
      }
    })

    const result = await strategy.apply()

    expect(result).toMatchObject({ ok: true, handedOff: true, mechanism: 'microsoft-store' })
    const elapsedSinceWaiterStart = quitAtSeconds - registeredAtSeconds
    // Exceeds the old 1,860 s waiter budget, but finishes within the extended budget.
    expect(elapsedSinceWaiterStart).toBeGreaterThan(STORE_RELAUNCH_WAITER_BASE_TIMEOUT_SECONDS)
    expect(elapsedSinceWaiterStart).toBeLessThan(registeredTimeoutSeconds)
  })
})
