// @vitest-environment jsdom
import { userDeviceAgentKey, type UserDeviceState } from '@hermes/shared'
import { expect, it, vi } from 'vitest'

import {
  $deviceConsents,
  $userDevice,
  deviceDeclaration,
  parkDeviceConsent,
  registerDeviceDeclarer,
  setUserDeviceMayAsk,
  setUserDeviceMode
} from './user-device'

it('a revoke from another window outranks a late read or opt-in reply', async () => {
  const agent = { connectionId: 'box', profile: 'default' }
  const off: UserDeviceState = {
    agents: {},
    defaultMode: 'off',
    descriptor: { device_id: 'device-1' } as UserDeviceState['descriptor']
  }
  const on: UserDeviceState = { ...off, agents: { [userDeviceAgentKey(agent)]: 'on' } }
  let changed: ((state: UserDeviceState) => void) | undefined
  const stale = async () => {
    changed?.({ ...off })

    return on
  }

  vi.stubGlobal('hermesDesktop', {
    userDevice: {
      onChanged: (listener: (state: UserDeviceState) => void) => {
        changed = listener

        return () => undefined
      },
      setMode: stale,
      state: stale
    }
  })
  try {
    expect(await deviceDeclaration('box')).toMatchObject({ mode: 'off' })
    await setUserDeviceMode(agent, 'on')
    expect(await deviceDeclaration('box')).toMatchObject({ mode: 'off' })

    // A downloaded tool reaches the gateway without a restart; an unchanged broadcast stays quiet.
    const declarer = { redeclareDevice: vi.fn() }
    registerDeviceDeclarer(declarer)
    const current = $userDevice.get()!
    changed?.(structuredClone(current))
    expect(declarer.redeclareDevice).not.toHaveBeenCalled()
    changed?.({ ...current, descriptor: { ...current.descriptor, computer_use: true } })
    expect(declarer.redeclareDevice).toHaveBeenCalledOnce()
  } finally {
    vi.unstubAllGlobals()
  }
})

it('agents no longer allowed to ask have their open card answered No and the computer withdrawn', async () => {
  const state: UserDeviceState = {
    agents: {},
    defaultMode: 'unset',
    descriptor: { device_id: 'device-1', hostname: 'pc' } as UserDeviceState['descriptor'],
    mayAsk: true
  }
  const authorize = vi.fn()
  const settled = vi.fn()
  const declarer = { redeclareDevice: vi.fn() }

  // Main's answer may already be loaded by an earlier case: the store reads it once per window.
  $userDevice.set(state)
  vi.stubGlobal('hermesDesktop', {
    userDevice: {
      authorize,
      onChanged: () => () => undefined,
      setMayAsk: async (mayAsk: boolean) => ({ ...state, mayAsk }),
      state: async () => state
    }
  })
  try {
    expect(await deviceDeclaration('box')).toMatchObject({ hostname: 'pc', off_profiles: [] })
    registerDeviceDeclarer(declarer)
    parkDeviceConsent({
      agent: { connectionId: 'box', profile: 'default' },
      gone: () => false,
      params: { device_id: 'device-1', session_id: 's1', summary: 'ls', tool: 'terminal' },
      requestId: 'r1',
      sessionId: 's1',
      settled,
      summary: 'ls'
    })

    await setUserDeviceMayAsk(false)

    expect($deviceConsents.get()).toEqual([])
    expect(settled).toHaveBeenCalledOnce()
    expect(authorize).not.toHaveBeenCalled()
    expect(declarer.redeclareDevice).toHaveBeenCalledOnce()
    expect(await deviceDeclaration('box')).toEqual({ connection_id: 'box', device_id: 'device-1', mode: 'off' })
  } finally {
    vi.unstubAllGlobals()
    $userDevice.set(null)
  }
})
