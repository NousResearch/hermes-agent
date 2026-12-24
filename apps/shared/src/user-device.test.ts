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
  it('offers an unanswered Desktop agent the computer but asks on first use', () => {
    const state: UserDeviceState = { agents: {}, defaultMode: 'unset', descriptor }

    expect(agentUserDeviceMode(state, spark)).toBe('unset')
    expect(userDeviceDeclaration(state, 'spark')).toMatchObject({ off_profiles: [] })
    state.agents[userDeviceAgentKey(spark)] = 'on'
    expect(agentUserDeviceMode(state, spark)).toBe('on')
    expect(agentUserDeviceMode(state, { ...spark, profile: null })).toBe('unset')
  })

  it('offers only opted-in profiles in Lite, with no host facts before consent or on another connection', () => {
    const state: UserDeviceState = { agents: {}, defaultMode: 'off', descriptor }
    const off = { connection_id: 'spark', device_id: descriptor.device_id, mode: 'off' }

    expect(userDeviceDeclaration(state, 'spark')).toEqual(off)
    state.agents[userDeviceAgentKey(spark)] = 'on'
    expect(userDeviceDeclaration(state, 'spark')).toEqual({
      ...descriptor,
      connection_id: 'spark',
      mode: 'always',
      on_profiles: ['coder']
    })
    expect(userDeviceDeclaration(state, 'cloud-reviews')).toEqual({ ...off, connection_id: 'cloud-reviews' })
    expect(agentUserDeviceMode(state, { ...spark, profile: null })).toBe('off')
    expect(agentUserDeviceMode(state, { ...spark, profile: 'new' })).toBe('off')
  })

  it('never infers On from settings without an explicit default', () => {
    const stale = { agents: { [userDeviceAgentKey(spark)]: 'off' }, descriptor } as UserDeviceState

    expect(agentUserDeviceMode(stale, { ...spark, profile: 'unknown' })).toBe('off')
    expect(userDeviceDeclaration(stale, 'spark').mode).toBe('off')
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
      defaultMode: 'unset',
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
