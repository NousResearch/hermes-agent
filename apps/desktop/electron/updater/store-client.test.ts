import { createHash } from 'node:crypto'

import { afterEach, describe, expect, it, vi } from 'vitest'

import { DEFAULT_CHANNEL_PUBLIC_BASE } from './channel-release-tag'
import { createStoreStrategy } from './store-client'
import { updateFailureClass } from './update-failure'

afterEach(() => {
  vi.unstubAllGlobals()
})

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

it('does not resolve releaseTag or fetch channel manifests from installed Store package entries', async () => {
  const buildId = 'c'.repeat(32)
  const manifestKey = `releases/channel-builds/${buildId}/build.json`
  const identity = {
    token: '1234567890abcdef',
    displayName: 'Hermes',
    appId: 'chat.nous.hermes',
    appNamePascal: 'Hermes',
    artifactNamePascal: 'Hermes',
    cliName: 'hermes',
    windowsExecutableName: 'Hermes.exe',
    msixAppIdWithOrg: 'NousResearchInc.HermesAgent'
  }
  const manifestBody = JSON.stringify({
    schema: 1,
    request: {
      schema: 1,
      buildId,
      channel: 'stable',
      sequence: 2,
      repository: 'NousResearch/hermes-agent',
      commit: 'b'.repeat(40),
      sourceVersion: '1.0.7',
      version: '1.0.7',
      windowsVersion: '2026.8429.1051.0',
      releaseTag: 'v1.0.7',
      publicBase: DEFAULT_CHANNEL_PUBLIC_BASE,
      bundleEnv: {},
      identity
    },
    packages: [
      {
        platform: 'win32',
        arch: 'x64',
        variant: 'bundled',
        version: '2026.8429.1051.0',
        identity: identity.msixAppIdWithOrg,
        publisher: 'CN=Nous Research',
        artifact: {
          key: `releases/channel-builds/${buildId}/win32/Hermes.msixbundle`,
          sha256: 'd'.repeat(64),
          size: 100
        },
        feed: { key: `releases/channel-builds/${buildId}/win32/stable.appinstaller`, channel: 'stable' }
      }
    ]
  })
  const recordBody = JSON.stringify({
    schema: 1,
    name: 'stable',
    repository: 'NousResearch/hermes-agent',
    policy: 'stable-release',
    state: 'active',
    revision: 2,
    nextSequence: 3,
    identity,
    head: {
      buildId,
      sequence: 2,
      manifestKey,
      sha256: createHash('sha256').update(manifestBody).digest('hex')
    }
  })
  const responses = new Map<string, string>([
    [`${DEFAULT_CHANNEL_PUBLIC_BASE}/releases/channels/stable.json`, recordBody],
    [`${DEFAULT_CHANNEL_PUBLIC_BASE}/${manifestKey}`, manifestBody]
  ])
  const fetchMock = vi.fn<typeof fetch>(async input => {
    const url = typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url
    const body = responses.get(url)
    const response = new Response(body ?? 'missing', {
      status: body ? 200 : 404,
      headers: { 'Content-Type': 'application/json' }
    })
    Object.defineProperty(response, 'url', { value: url })

    return response
  })
  vi.stubGlobal('fetch', fetchMock)

  const strategy = createStoreStrategy({
    python: 'packaged-python.exe',
    module: 'hermes_cli.windows_store_update',
    pythonPath: 'payload-core;payload-deps',
    env: {},
    channel: 'stable',
    windowHandle: () => Buffer.alloc(8, 1),
    appVersion: '1.0.7',
    teardown: async () => {},
    restore: async () => {},
    quit: () => {},
    emitProgress: () => {},
    registerPendingRelaunch: async () => ({ automatic: true, cancel: async () => {} }),
    run: async () => ({
      code: 2,
      stdout: JSON.stringify({
        ok: true,
        available: true,
        packages: ['NousResearchInc.HermesAgent_2026.8429.1051.3_x64__e60prshbsznhj']
      })
    })
  })

  const status = await strategy.check()
  expect(status.updateAvailable).toBe(true)
  expect(status.channel).toBe('stable')
  expect(status.releaseTag).toBeUndefined()
  expect(status.latestTag).toBeUndefined()
  expect(fetchMock).toHaveBeenCalledTimes(0)
})

it.each([
  [{ state: 'CANCELED' }, 'canceled'],
  [{ state: 'OTHER_ERROR' }, 'store_refused'],
  [{}, 'unknown']
])("the helper's Store state %j reaches the failure class", async (extra, failureClass) => {
  for (const failing of ['download', 'install']) {
    const strategy = createStoreStrategy({
      python: 'python.exe',
      module: 'hermes_cli.windows_store_update',
      pythonPath: 'payload',
      env: {},
      windowHandle: () => Buffer.alloc(8),
      appVersion: '1.0.0',
      teardown: async () => {},
      restore: async () => {},
      quit: () => {},
      emitProgress: () => {},
      registerPendingRelaunch: async () => ({ automatic: true, cancel: async () => {} }),
      run: async (_python, _module, deps) =>
        deps?.args?.includes(failing)
          ? {
              code: 1,
              stdout: JSON.stringify({ ok: false, available: true, packages: ['p'], error: 'Store', ...extra })
            }
          : { code: 0, stdout: JSON.stringify({ ok: true, available: true, packages: ['p'] }) }
    })

    const error: unknown = await strategy.apply().catch((reason: unknown) => reason)
    expect(error).toBeInstanceOf(Error)
    expect(updateFailureClass(error)).toBe(failureClass)
  }
})
