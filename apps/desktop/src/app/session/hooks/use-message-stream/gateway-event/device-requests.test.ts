// @vitest-environment jsdom
import { DEVICE_NOT_THIS, type UserDeviceAnswer } from '@hermes/shared'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { createClientSessionState } from '@/lib/chat-runtime'
import { forgetServerRequest, resetServerRequestsForTests } from '@/store/server-requests'
import { $deviceConsents, $userDevice, answerDeviceConsent } from '@/store/user-device'

import { UserDeviceAuthority } from '../../../../../../electron/user-device/authority'
import type { UserDeviceBridge } from '../../../../../../electron/user-device/bridge-types'

import type { ServerRequestContext } from './server-request-context'
import { handleServerRequest } from './server-requests'

const DEVICE_ID = 'this-device-1'

let interrupted = false

const deps = {
  activeSessionIdRef: { current: null },
  sessionInterrupted: () => interrupted,
  sessionStateByRuntimeIdRef: { current: new Map() },
  updateSessionState: (_sessionId, update) => update(createClientSessionState('stored-session')),
  upsertToolCall: () => undefined
} as ServerRequestContext['deps']

let nextId = 0

function deliver(method: string, params: Record<string, unknown>) {
  let settle: (value: { error?: [number, string]; result?: Record<string, unknown> }) => void = () => undefined
  const settled = new Promise<{ error?: [number, string]; result?: Record<string, unknown> }>(r => (settle = r))
  const request = {
    fail: (code: number, message: string) => settle({ error: [code, message] }),
    id: `srq-${++nextId}`,
    method,
    params: { session_id: 's1', ...params },
    profile: 'default',
    respond: (result: Record<string, unknown>) => settle({ result })
  }

  expect(handleServerRequest(request, deps, 's1')).toBe(true)

  return { id: request.id, settled }
}

/** The preload bridge over a real main-process authority (commands echo instead of spawning). */
function installBridge(mode: 'always' | 'ask') {
  const run = vi.fn(spec => ({
    cancel: () => undefined,
    done: Promise.resolve({ exit_code: 0, output: `ran: ${spec.command}`, truncated: false })
  }))

  const authority = new UserDeviceAuthority({
    deviceId: DEVICE_ID,
    execHost: () => ({ env: {}, isWindows: false, spawnCwd: '/' }),
    mode,
    run,
    shell: () => '/bin/bash'
  })

  const answer = <T>(value: T) => Promise.resolve(value)

  const bridge: UserDeviceBridge = {
    authorize: params => answer(authority.authorize(params)),
    cancel: params => answer(authority.cancel(params)),
    exec: params => authority.exec(params),
    grant: (sessionId, scope) => answer(authority.grant(sessionId, scope)) as Promise<UserDeviceAnswer<never>>,
    onChanged: () => () => undefined,
    release: params => answer(authority.release(params)),
    setMode: async () => ({ descriptor: $userDevice.get()!.descriptor, mode }),
    state: async () => $userDevice.get()!
  }

  ;(window as unknown as { hermesDesktop: { userDevice: UserDeviceBridge } }).hermesDesktop = { userDevice: bridge }
  $userDevice.set({
    descriptor: {
      arch: 'x64',
      cwd: '/',
      device_id: DEVICE_ID,
      home: '/',
      hostname: 'h',
      os: 'linux',
      os_version: 'Linux',
      shell: '/bin/bash',
      shell_available: true,
      temp_dir: '/tmp',
      username: 'u'
    },
    mode
  })

  return { bridge, run }
}

const exec = (grant: unknown, device_id = DEVICE_ID) =>
  deliver('device.exec', { command: 'ls', device_id, exec_id: 'e1', grant, timeout_s: 5 }).settled

describe('device.* server requests', () => {
  beforeEach(() => {
    resetServerRequestsForTests()
    $deviceConsents.set([])
    interrupted = false
  })

  afterEach(() => {
    delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
    $userDevice.set(null)
  })

  it('declines a request for another device id without touching the executor', async () => {
    const { run } = installBridge('always')

    expect(await exec('anything', 'other-device')).toEqual({ error: [DEVICE_NOT_THIS, expect.any(String)] })
    expect(run).not.toHaveBeenCalled()
  })

  it('Ask every time parks a consent card; Allow once hands the agent a grant main then honours', async () => {
    const { run } = installBridge('ask')
    const { settled: authorized } = deliver('device.authorize', {
      detail: 'ls -la /home/u',
      device_id: DEVICE_ID,
      summary: 'ls -la',
      tool: 'terminal'
    })

    await vi.waitFor(() => expect($deviceConsents.get()).toHaveLength(1))
    expect($deviceConsents.get()[0]).toMatchObject({ detail: 'ls -la /home/u', sessionId: 's1', summary: 'ls -la' })

    expect(await answerDeviceConsent($deviceConsents.get()[0], 'once')).toBe(true)

    const { result } = await authorized

    expect(result).toMatchObject({ scope: 'once' })
    expect(await exec(result!.grant)).toEqual({ result: { exit_code: 0, output: 'ran: ls', truncated: false } })
    expect(run).toHaveBeenCalledTimes(1)
    expect($deviceConsents.get()).toEqual([])
  })

  it('Deny answers denied and no grant exists for a later exec', async () => {
    const { run } = installBridge('ask')
    const { settled: authorized } = deliver('device.authorize', {
      device_id: DEVICE_ID,
      summary: 'rm x',
      tool: 'terminal'
    })

    await vi.waitFor(() => expect($deviceConsents.get()).toHaveLength(1))
    await answerDeviceConsent($deviceConsents.get()[0], 'deny')

    expect(await authorized).toEqual({ result: { denied: true, reason: 'user' } })
    expect((await exec('guessed')).error?.[0]).toBe(4403)
    expect(run).not.toHaveBeenCalled()
  })

  /** Holds main's authorize answer until `release()`, as a slow IPC round trip would. */
  function slowAuthorize(bridge: UserDeviceBridge) {
    const authorize = bridge.authorize
    let release: () => void = () => undefined
    const gate = new Promise<void>(resolve => (release = resolve))
    const asked = vi.fn()

    bridge.authorize = async params => {
      asked()
      await gate

      return authorize(params)
    }

    return { asked, release }
  }

  it('a card withdrawn while main is still answering never parks', async () => {
    const { bridge } = installBridge('ask')
    const { asked, release } = slowAuthorize(bridge)
    const { id } = deliver('device.authorize', { device_id: DEVICE_ID, summary: 'ls', tool: 'terminal' })

    await vi.waitFor(() => expect(asked).toHaveBeenCalled())
    forgetServerRequest(id) // what `request.cancel` does
    release()
    await new Promise(resolve => setTimeout(resolve, 20))

    expect($deviceConsents.get()).toEqual([])
  })

  it('a chat stopped while main is still answering declines instead of parking a card', async () => {
    const { bridge } = installBridge('ask')
    const { asked, release } = slowAuthorize(bridge)
    const { settled } = deliver('device.authorize', { device_id: DEVICE_ID, summary: 'ls', tool: 'terminal' })

    await vi.waitFor(() => expect(asked).toHaveBeenCalled())
    interrupted = true
    release()

    expect((await settled).error).toBeDefined()
    expect($deviceConsents.get()).toEqual([])
  })
})
