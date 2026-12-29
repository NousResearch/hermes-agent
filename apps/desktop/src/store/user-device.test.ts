// @vitest-environment jsdom
import { userDeviceAgentKey, type UserDeviceState } from '@hermes/shared'
import { expect, it, vi } from 'vitest'

import { $userDevice, deviceDeclaration, registerDeviceDeclarer, setUserDeviceMode } from './user-device'

it('a revoke from another window outranks a late read or opt-in reply', async () => {
  const agent = { connectionId: 'box', profile: 'default' }
  const off: UserDeviceState = {
    agents: { [userDeviceAgentKey(agent)]: 'off' },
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
    expect(await deviceDeclaration('box')).toMatchObject({ off_profiles: ['default'] })
    await setUserDeviceMode(agent, 'on')
    expect(await deviceDeclaration('box')).toMatchObject({ off_profiles: ['default'] })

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
