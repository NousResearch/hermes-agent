// @vitest-environment jsdom
import {
  DEVICE_CANNOT_RUN,
  DEVICE_NOT_THIS,
  DEVICE_REFUSED,
  requestUserDeviceAgent,
  userDeviceAgentKey,
  type UserDevicePolicy
} from '@hermes/shared'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { createClientSessionState } from '@/lib/chat-runtime'
import { clearAllPrompts, hasBlockingPromptRequest } from '@/store/prompts'
import { forgetServerRequest, resetServerRequestsForTests } from '@/store/server-requests'
import {
  $deviceConsents,
  $userDevice,
  answerDeviceConsent,
  clearDeviceConsent,
  setUserDeviceMode
} from '@/store/user-device'

import { UserDeviceAuthority } from '../../../../../../electron/user-device/authority'
import type { UserDeviceBridge } from '../../../../../../electron/user-device/bridge-types'
import {
  DEVICE_PORTAL_AGENT_CHANGED,
  DEVICE_TARGET_CHANGED,
  type DialedGateway
} from '../../../../../../electron/user-device/target'

import type { ServerRequestContext } from './server-request-context'
import { handleServerRequest } from './server-requests'

const DEVICE_ID = 'this-device-1'
const PARAMS = { device_id: DEVICE_ID, summary: 'ls', tool: 'terminal' }
/** The agent on screen has already said yes. */
const ON = { [userDeviceAgentKey({ profile: 'default' })]: 'on' } as const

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
  shown = owner ?? 'default',
  connectionId?: string,
  deviceTarget?: DialedGateway
) {
  let settle: (value: { error?: [number, string]; result?: Record<string, unknown> }) => void = () => undefined
  const settled = new Promise<{ error?: [number, string]; result?: Record<string, unknown> }>(r => (settle = r))
  const request = {
    connectionId,
    deviceTarget,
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
function installBridge(agents: UserDevicePolicy['agents'], policy: Pick<UserDevicePolicy, 'boundToGateway'> = {}) {
  const run = vi.fn(spec => ({
    cancel: () => undefined,
    done: Promise.resolve({ exit_code: 0, output: `ran: ${spec.command}`, truncated: false })
  }))

  const authority = new UserDeviceAuthority({
    agents,
    deviceId: DEVICE_ID,
    execHost: () => ({ env: {}, isWindows: false, spawnCwd: '/' }),
    run,
    shell: () => '/bin/bash'
  })

  const setMode = vi.fn()
  const answer = <T>(value: T) => Promise.resolve(value)

  const bridge: UserDeviceBridge = {
    authorize: (params, agent, consented) => answer(authority.authorize(params, agent, consented)),
    cancel: (params, agent) => answer(authority.cancel(params, agent)),
    forgetAgent: async () => $userDevice.get()!,
    exec: (params, agent) => authority.exec(params, agent),
    onChanged: () => () => undefined,
    release: (params, agent) => answer(authority.release(params, agent)),
    setMode: async (agent, next, target) => {
      setMode(agent, next, target)
      authority.setMode(agent, next)

      return { ...$userDevice.get()!, agents: authority.agents }
    },
    state: async () => $userDevice.get()!
  }

  ;(window as unknown as { hermesDesktop: { userDevice: UserDeviceBridge } }).hermesDesktop = { userDevice: bridge }
  $userDevice.set({
    agents: authority.agents,
    ...policy,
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

  return { bridge, run, setMode }
}

const exec = (grant: unknown, device_id = DEVICE_ID) =>
  deliver('device.exec', { command: 'ls', device_id, exec_id: 'e1', grant, timeout_s: 5 }).settled

describe('device.* server requests', () => {
  beforeEach(() => {
    resetServerRequestsForTests()
    interrupted = false
  })

  afterEach(() => {
    delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
    $userDevice.set(null)
  })

  it('declines a request for another device id without touching the executor', async () => {
    const { run } = installBridge({})

    expect(await exec('anything', 'other-device')).toEqual({ error: [DEVICE_NOT_THIS, expect.any(String)] })
    expect(run).not.toHaveBeenCalled()
  })

  it('On answers authorize with a chat grant at once, which main then honours', async () => {
    const { run } = installBridge(ON)
    const { result } = await deliver('device.authorize', { device_id: DEVICE_ID, summary: 'ls -la', tool: 'terminal' })
      .settled

    expect(result).toMatchObject({ scope: 'session' })
    expect(await exec(result!.grant)).toEqual({ result: { exit_code: 0, output: 'ran: ls', truncated: false } })
    expect(run).toHaveBeenCalledTimes(1)
  })

  it('a background chat is judged as its own agent, never the one on screen', async () => {
    const { run } = installBridge({ [userDeviceAgentKey({ profile: 'reviews' })]: 'off' })
    const background = deliver(
      'device.authorize',
      { device_id: DEVICE_ID, summary: 'ls', tool: 'terminal' },
      'reviews',
      'default'
    )

    expect(await background.settled).toEqual({ result: { denied: true, reason: 'off' } })
    expect((await exec('guessed')).error?.[0]).toBe(4403)
    expect(run).not.toHaveBeenCalled()

    // A backend that names no owner gets the machine's strictest setting: Off while any agent there is Off.
    expect(
      await deliver('device.authorize', { device_id: DEVICE_ID, summary: 'id', tool: 'terminal' }, null, 'default')
        .settled
    ).toEqual({ result: { denied: true, reason: 'off' } })
  })

  it('turning an agent Off denies its next request', async () => {
    installBridge(ON)
    await setUserDeviceMode({ profile: 'reviews' }, 'off')

    expect(
      await deliver('device.authorize', { device_id: DEVICE_ID, summary: 'id', tool: 'terminal' }, 'reviews').settled
    ).toEqual({ result: { denied: true, reason: 'off' } })
    expect(
      (await deliver('device.authorize', { device_id: DEVICE_ID, summary: 'id', tool: 'terminal' }).settled).result
    ).toMatchObject({ scope: 'session' })
  })

  /** Holds main's authorize answer until `release()`, as a slow IPC round trip would. */
  function slowAuthorize(bridge: UserDeviceBridge) {
    const authorize = bridge.authorize
    let release: () => void = () => undefined
    const gate = new Promise<void>(resolve => (release = resolve))
    const asked = vi.fn()

    bridge.authorize = async (params, agent, consented) => {
      asked()
      await gate

      return authorize(params, agent, consented)
    }

    return { asked, release }
  }

  it('a chat stopped while main is still answering declines and never hands over the grant', async () => {
    const { bridge } = installBridge(ON)
    const { asked, release } = slowAuthorize(bridge)
    const { settled } = deliver('device.authorize', { device_id: DEVICE_ID, summary: 'ls', tool: 'terminal' })

    await vi.waitFor(() => expect(asked).toHaveBeenCalled())
    interrupted = true
    release()

    const answer = await settled

    expect(answer.error).toBeDefined()
    expect(answer.result).toBeUndefined()
  })

  it('a request withdrawn while main is still answering is never answered with a grant', async () => {
    const { bridge } = installBridge(ON)
    const { asked, release } = slowAuthorize(bridge)
    const { id, settled } = deliver('device.authorize', { device_id: DEVICE_ID, summary: 'ls', tool: 'terminal' })
    let answered = false

    void settled.then(() => (answered = true))
    await vi.waitFor(() => expect(asked).toHaveBeenCalled())
    forgetServerRequest(id) // what `request.cancel` does
    release()
    await new Promise(resolve => setTimeout(resolve, 20))

    expect(answered).toBe(false)
  })

  it('a stopped chat declines instead of granting', async () => {
    installBridge({})
    interrupted = true

    expect(
      (await deliver('device.authorize', { device_id: DEVICE_ID, summary: 'ls', tool: 'terminal' }).settled).error
    ).toBeDefined()
  })

  describe('an agent the user has not answered for', () => {
    afterEach(() => $deviceConsents.set([]))

    const ask = () =>
      deliver('device.authorize', { device_id: DEVICE_ID, summary: 'Run a command: ls', tool: 'terminal' })

    it('waits on a card; Allow saves On, hands over the grant and the next reach goes straight through', async () => {
      const { run } = installBridge({})
      const first = ask()

      await vi.waitFor(() => expect($deviceConsents.get()).toHaveLength(1))
      expect($deviceConsents.get()[0]).toMatchObject({ agent: { profile: 'default' }, summary: 'Run a command: ls' })

      await answerDeviceConsent($deviceConsents.get()[0], true)

      const { result } = await first.settled

      expect(result).toMatchObject({ scope: 'session' })
      expect($userDevice.get()!.agents).toEqual(ON)
      expect($deviceConsents.get()).toEqual([])
      expect(await exec(result!.grant)).toMatchObject({ result: { exit_code: 0 } })
      expect(run).toHaveBeenCalledTimes(1)
      expect((await ask().settled).result).toMatchObject({ scope: 'session' })
      expect($deviceConsents.get()).toEqual([])
    })

    /** Main as Light runs it: only a request from the gateway *current* names is judged. */
    function installLight(current: string) {
      const installed = installBridge({}, { boundToGateway: true })
      const { authorize, setMode } = installed.bridge
      const main = { current }

      installed.bridge.authorize = async (params, agent, consented) =>
        agent.target === main.current
          ? authorize(params, agent, consented)
          : { code: 4403, message: DEVICE_TARGET_CHANGED, ok: false }
      installed.bridge.setMode = async (agent, mode, target) => {
        if (mode === 'on' && target !== main.current) {
          throw new Error(DEVICE_TARGET_CHANGED)
        }

        return setMode(agent, mode, target)
      }

      return { ...installed, main }
    }

    const askFrom = (target: string, route: string | undefined = 'spark') =>
      deliver('device.authorize', PARAMS, 'coder', 'coder', route, { connectionId: 'spark', target })

    it('Light asks the same way, and saves Allow for the gateway the chat is on', async () => {
      const { setMode } = installLight('first')
      const { settled } = askFrom('first')

      await vi.waitFor(() => expect($deviceConsents.get()).toHaveLength(1))
      await answerDeviceConsent($deviceConsents.get()[0], true)

      expect(setMode).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ profile: 'coder' }), 'on', 'first')
      expect((await settled).result).toMatchObject({ scope: 'session' })
    })

    it('Light never lets an answer cross to the gateway its connection was pointed at since', async () => {
      const { main } = installLight('first')
      const allowed = askFrom('first')

      await vi.waitFor(() => expect($deviceConsents.get()).toHaveLength(1))
      main.current = 'second'
      // Allow on the old card saves nothing for the new gateway, and the waiting agent is told.
      await expect(answerDeviceConsent($deviceConsents.get()[0], true)).rejects.toThrow(DEVICE_TARGET_CHANGED)
      expect(await allowed.settled).toEqual({ error: [DEVICE_REFUSED, DEVICE_TARGET_CHANGED] })
      expect($deviceConsents.get()).toEqual([])
      expect($userDevice.get()!.agents).toEqual({})
      // A new reach from the old socket is refused without a card.
      expect(await askFrom('first').settled).toEqual({ error: [4403, DEVICE_TARGET_CHANGED] })
      expect($deviceConsents.get()).toEqual([])
    })

    it('Light closes a card whose Portal agent was replaced, and tells the waiting agent', async () => {
      const { bridge } = installLight('first')
      const { settled } = askFrom('first')

      await vi.waitFor(() => expect($deviceConsents.get()).toHaveLength(1))
      bridge.setMode = () => Promise.reject(new Error(DEVICE_PORTAL_AGENT_CHANGED))
      await expect(answerDeviceConsent($deviceConsents.get()[0], true)).rejects.toThrow(DEVICE_PORTAL_AGENT_CHANGED)
      expect(await settled).toEqual({ error: [DEVICE_REFUSED, DEVICE_PORTAL_AGENT_CHANGED] })
      expect($deviceConsents.get()).toEqual([])
    })

    it('Light judges a route that names no connection by the saved gateway its socket dialled', async () => {
      const { setMode } = installLight('first')
      const { settled } = askFrom('first', '')

      await vi.waitFor(() => expect($deviceConsents.get()).toHaveLength(1))
      await answerDeviceConsent($deviceConsents.get()[0], true)
      expect((await settled).result).toMatchObject({ scope: 'session' })
      expect(setMode).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ connectionId: 'spark' }), 'on', 'first')
    })

    it('Light refuses at once, with no card, when main cannot read the saved gateways', async () => {
      const { bridge } = installLight('first')

      bridge.authorize = () => Promise.reject(new Error('gateway connections store is unreadable'))
      expect(await askFrom('first').settled).toEqual({ error: [4403, expect.stringMatching(/unreadable/)] })
      expect($deviceConsents.get()).toEqual([])
    })

    it('Light: allowing the new gateway grants nothing to a card still open from the old one', async () => {
      const { main } = installLight('first')
      const { settled } = askFrom('first')

      await vi.waitFor(() => expect($deviceConsents.get()).toHaveLength(1))
      main.current = 'second'
      await setUserDeviceMode({ connectionId: 'spark', profile: 'coder' }, 'on', 'second')

      expect(await settled).toEqual({ error: [DEVICE_REFUSED, DEVICE_TARGET_CHANGED] })
      expect((await askFrom('second').settled).result).toMatchObject({ scope: 'session' })
    })

    it('Light answers a gateway with no saved connection for that chat alone', async () => {
      const { setMode } = installBridge({}, { boundToGateway: true })
      const { settled } = deliver('device.authorize', PARAMS, 'coder')

      await vi.waitFor(() => expect($deviceConsents.get()).toHaveLength(1))
      await answerDeviceConsent($deviceConsents.get()[0], true)

      expect((await settled).result).toMatchObject({ scope: 'session' })
      expect(setMode).not.toHaveBeenCalled()
      expect($userDevice.get()!.agents).toEqual({})
    })

    it("Don't allow saves Off and refuses with the turned-off reason, and every open card of that agent", async () => {
      installBridge({})
      const first = ask()
      const second = ask()

      await vi.waitFor(() => expect($deviceConsents.get()).toHaveLength(2))
      await answerDeviceConsent($deviceConsents.get()[0], false)

      expect(await first.settled).toEqual({ result: { denied: true, reason: 'off' } })
      expect(await second.settled).toEqual({ result: { denied: true, reason: 'off' } })
      expect($userDevice.get()!.agents).toEqual({ [userDeviceAgentKey({ profile: 'default' })]: 'off' })
      expect((await ask().settled).result).toEqual({ denied: true, reason: 'off' })
    })

    it('blocks the chat like an approval: a follow-up queues instead of steering past the card', async () => {
      installBridge({})
      ask()

      await vi.waitFor(() => expect($deviceConsents.get()).toHaveLength(1))
      expect(hasBlockingPromptRequest('s1')).toBe(true)
    })

    it('Allow that this computer cannot carry out is told as that failure, never as a refusal by the user', async () => {
      const { bridge } = installBridge({})
      const { settled } = ask()

      await vi.waitFor(() => expect($deviceConsents.get()).toHaveLength(1))
      bridge.authorize = async () => ({ code: DEVICE_CANNOT_RUN, message: 'no shell here', ok: false })
      await answerDeviceConsent($deviceConsents.get()[0], true)
      expect(await settled).toEqual({ error: [DEVICE_CANNOT_RUN, 'no shell here'] })
      expect($deviceConsents.get()).toEqual([])
    })

    it('Allow on a chat stopped while main mints the grant never hands it over, and gives it back', async () => {
      const { bridge } = installBridge({})
      const { asked, release } = slowAuthorize(bridge)
      const released = vi.fn()
      const release0 = bridge.release

      // Judged as main's IPC does: the owner is the profile named on the params, not the agent argument.
      bridge.release = async (params, agent) => {
        const answer = await release0(params, requestUserDeviceAgent(agent.connectionId, params))

        released(answer)

        return answer
      }

      const { settled } = ask()

      await vi.waitFor(() => expect($deviceConsents.get()).toHaveLength(1))
      const answered = answerDeviceConsent($deviceConsents.get()[0], true)

      await vi.waitFor(() => expect(asked).toHaveBeenCalled())
      interrupted = true
      release()
      await answered

      const answer = await settled

      expect(answer.result).toBeUndefined()
      expect(answer.error).toBeDefined()
      await vi.waitFor(() => expect(released).toHaveBeenCalledWith({ ok: true, result: { released: true } }))
    })

    it("a chat's prompts cleared (gateway restart, stop) take its card away too, saving nothing", async () => {
      installBridge({})
      ask()

      await vi.waitFor(() => expect($deviceConsents.get()).toHaveLength(1))
      clearAllPrompts('s1')

      expect($deviceConsents.get()).toEqual([])
      expect(hasBlockingPromptRequest('s1')).toBe(false)
      expect($userDevice.get()!.agents).toEqual({})
    })

    it('a withdrawn request takes its card away and saves nothing', async () => {
      installBridge({})
      const { id } = ask()

      await vi.waitFor(() => expect($deviceConsents.get()).toHaveLength(1))
      forgetServerRequest(id)
      expect(clearDeviceConsent(id)).toBe(true)
      expect($deviceConsents.get()).toEqual([])
      expect($userDevice.get()!.agents).toEqual({})
    })
  })
})
