import { describe, expect, it } from 'vitest'

import { agentUserDeviceMode, userDeviceAgentKey, userDeviceDeclaration, type UserDeviceState } from './user-device'

const descriptor: UserDeviceState['descriptor'] = {
  arch: 'arm64',
  cwd: '/Users/tek',
  device_id: 'dev-0001',
  home: '/Users/tek',
  hostname: 'teks-mbp',
  os: 'macos',
  os_version: 'macOS 15.2',
  shell: 'bash 5.2 (/bin/bash)',
  shell_available: true,
  temp_dir: '/var/folders/x',
  username: 'tek'
}

const reviews = { connectionId: 'cloud-reviews', profile: 'default' }
const spark = { connectionId: 'spark', profile: 'coder' }

describe('per-agent execution on this computer', () => {
  it('is on (ask every time) for an agent nobody set', () => {
    expect(agentUserDeviceMode({ agents: {} }, spark)).toBe('ask')
  })

  it('keys one agent across the spellings of the local machine and default profile', () => {
    expect(userDeviceAgentKey({ connectionId: null, profile: '' })).toBe(
      userDeviceAgentKey({ connectionId: 'local', profile: 'default' })
    )
    expect(userDeviceAgentKey(reviews)).not.toBe(userDeviceAgentKey({ ...reviews, connectionId: 'spark' }))
  })

  it("names only that connection's Off agents in its declaration", () => {
    const state: UserDeviceState = {
      agents: { [userDeviceAgentKey(reviews)]: 'off', [userDeviceAgentKey(spark)]: 'always' },
      descriptor
    }

    expect(userDeviceDeclaration(state, 'cloud-reviews')).toEqual({
      ...descriptor,
      connection_id: 'cloud-reviews',
      mode: 'ask',
      off_profiles: ['default']
    })
    expect(userDeviceDeclaration(state, 'spark')).toEqual({ ...descriptor, connection_id: 'spark', mode: 'ask', off_profiles: [] })
  })
})
