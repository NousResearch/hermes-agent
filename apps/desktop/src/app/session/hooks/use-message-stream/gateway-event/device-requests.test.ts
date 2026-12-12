// @vitest-environment jsdom
import { DEVICE_NOT_THIS, userDeviceAgentKey, type UserDeviceAnswer } from '@hermes/shared'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { createClientSessionState } from '@/lib/chat-runtime'
import { forgetServerRequest, resetServerRequestsForTests } from '@/store/server-requests'
import { $deviceConsents, $userDevice, answerDeviceConsent, setUserDeviceMode } from '@/store/user-device'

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

/** A request from *owner*'s chat (the backend names it on the params) while *shown* is the agent on screen. */
function deliver(
  method: string,
  params: Record<string, unknown>,
  owner: null | string = 'default',
  shown = owner ?? 'default'
) {
  let settle: (value: { error?: [number, string]; result?: Record<string, unknown> }) => void = () => undefined
  const settled = new Promise<{ error?: [number, string]; result?: Record<string, unknown> }>(r => (settle = r))
  const request = {
    fail: (code: number, message: string) => settle({ error: [code, message] }),
    id: `srq-${++nextId}`,
    method,
    params: {
      session_id: 's1',
      ...(owner === null ? {} : { profile: owner }),
      ...params
    },
    profile: shown,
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
    // The chat's agent: the default profile of this machine's connection (a request with no connection id).
    agents: mode === 'ask' ? {} : { [userDeviceAgentKey({ profile: 'default' })]: mode },
    deviceId: DEVICE_ID,
    execHost: () => ({ env: {}, isWindows: false, spawnCwd: '/' }),
    run,
    shell: () => '/bin/bash'
  })

  const answer = <T>(value: T) => Promise.resolve(value)

  const bridge: UserDeviceBridge = {
    authorize: (params, agent) => answer(authority.authorize(params, agent)),
    cancel: (params, agent) => answer(authority.cancel(params, agent)),
    forgetAgent: async () => $userDevice.get()!,
    exec: (params, agent) => authority.exec(params, agent),
    grant: (agent, sessionId, scope) =>
      answer(authority.grant(agent, sessionId, scope)) as Promise<UserDeviceAnswer<never>>,
    onChanged: () => () => undefined,
    release: (params, agent) => answer(authority.release(params, agent)),
    setMode: async (agent, next) => {
      authority.setMode(agent, next)

      return { agents: authority.agents, descriptor: $userDevice.get()!.descriptor }
    },
    state: async () => $userDevice.get()!
  }

  ;(window as unknown as { hermesDesktop: { userDevice: UserDeviceBridge } }).hermesDesktop = { userDevice: bridge }
  $userDevice.set({
    agents: authority.agents,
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
    }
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

  it('a background chat is judged as its own agent, never the Always-allowed one on screen', async () => {
    const { run } = installBridge('always') // `default` (on screen) is Always allow; `reviews` is on Ask
    const background = deliver(
      'device.authorize',
      { device_id: DEVICE_ID, summary: 'ls', tool: 'terminal' },
      'reviews',
      'default'
    )

    await vi.waitFor(() => expect($deviceConsents.get()).toHaveLength(1))
    expect($deviceConsents.get()[0].agent).toEqual({
      connectionId: null,
      profile: 'reviews'
    })
    // No grant was minted for it: an exec under a guessed grant is refused and nothing runs.
    expect((await exec('guessed', DEVICE_ID)).error?.[0]).toBe(4403)
    expect(run).not.toHaveBeenCalled()

    // A backend that names no owner gets the machine's strictest setting: Ask, never Always.
    deliver('device.authorize', { device_id: DEVICE_ID, summary: 'id', tool: 'terminal' }, null, 'default')
    await vi.waitFor(() => expect($deviceConsents.get()).toHaveLength(2))
    expect($deviceConsents.get()[1].agent).toEqual({
      connectionId: null,
      profile: null
    })

    await answerDeviceConsent($deviceConsents.get()[0], 'deny')
    expect(await background.settled).toEqual({
      result: { denied: true, reason: 'user' }
    })
  })

  it("an agent turned Off denies its own open cards and keeps another agent's", async () => {
    installBridge('ask')
    const mine = deliver('device.authorize', { device_id: DEVICE_ID, summary: 'ls', tool: 'terminal' })
    const reviews = deliver('device.authorize', { device_id: DEVICE_ID, summary: 'cat', tool: 'terminal' }, 'reviews')

    await vi.waitFor(() => expect($deviceConsents.get()).toHaveLength(2))
    await setUserDeviceMode({ profile: 'reviews' }, 'off')

    expect(await reviews.settled).toEqual({ result: { denied: true, reason: 'off' } })
    expect($deviceConsents.get()).toEqual([
      expect.objectContaining({ agent: { connectionId: null, profile: 'default' } })
    ])
    // A later request from that agent is refused by main without a card.
    expect(
      await deliver('device.authorize', { device_id: DEVICE_ID, summary: 'id', tool: 'terminal' }, 'reviews').settled
    ).toEqual({ result: { denied: true, reason: 'off' } })

    expect(await answerDeviceConsent($deviceConsents.get()[0], 'once')).toBe(true)
    expect((await mine.settled).result).toMatchObject({ scope: 'once' })
  })

  /** Holds main's authorize answer until `release()`, as a slow IPC round trip would. */
  function slowAuthorize(bridge: UserDeviceBridge) {
    const authorize = bridge.authorize
    let release: () => void = () => undefined
    const gate = new Promise<void>(resolve => (release = resolve))
    const asked = vi.fn()

    bridge.authorize = async (params, agent) => {
      asked()
      await gate

      return authorize(params, agent)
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
