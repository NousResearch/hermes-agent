// @vitest-environment jsdom
import { userDeviceAgentKey, type UserDeviceState } from '@hermes/shared'
import { expect, it, vi } from 'vitest'

import { deviceDeclaration, setUserDeviceMode } from './user-device'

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
  } finally {
    vi.unstubAllGlobals()
  }
})
