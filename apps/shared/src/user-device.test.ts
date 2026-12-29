import { describe, expect, it } from 'vitest'

import {
  agentUserDeviceMode,
  savesUserDeviceAnswer,
  userDeviceAgentKey,
  userDeviceDeclaration,
  type UserDeviceState
} from './user-device'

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
  it('offers an unanswered agent the computer but asks on first use', () => {
    const state: UserDeviceState = { agents: {}, descriptor }

    expect(agentUserDeviceMode(state, spark)).toBe('unset')
    expect(userDeviceDeclaration(state, 'spark')).toMatchObject({ off_profiles: [] })
    state.agents[userDeviceAgentKey(spark)] = 'on'
    expect(agentUserDeviceMode(state, spark)).toBe('on')
    expect(agentUserDeviceMode(state, { ...spark, profile: null })).toBe('unset')
  })

  it('keeps an answer only for a named agent, and in Light only on a saved gateway', () => {
    const unsaved = { ...spark, connectionId: null }

    expect(savesUserDeviceAnswer({}, spark)).toBe(true)
    expect(savesUserDeviceAnswer({}, unsaved)).toBe(true)
    expect(savesUserDeviceAnswer({}, { ...spark, profile: null })).toBe(false)
    expect(savesUserDeviceAnswer({ boundToGateway: true }, spark)).toBe(true)
    expect(savesUserDeviceAnswer({ boundToGateway: true }, unsaved)).toBe(false)
  })

  it('keys one agent across the spellings of the local machine and default profile', () => {
    expect(userDeviceAgentKey({ connectionId: null, profile: '' })).toBe(
      userDeviceAgentKey({ connectionId: 'local', profile: 'default' })
    )
    expect(userDeviceAgentKey(reviews)).not.toBe(userDeviceAgentKey({ ...reviews, connectionId: 'spark' }))
  })

  it("names only that connection's Off agents in its declaration", () => {
    const state: UserDeviceState = {
      agents: { [userDeviceAgentKey(reviews)]: 'off' },
      descriptor
    }

    expect(userDeviceDeclaration(state, 'cloud-reviews')).toEqual({
      ...descriptor,
      connection_id: 'cloud-reviews',
      mode: 'always',
      off_profiles: ['default']
    })
    expect(userDeviceDeclaration(state, 'spark')).toEqual({ ...descriptor, connection_id: 'spark', mode: 'always', off_profiles: [] })
  })
})
