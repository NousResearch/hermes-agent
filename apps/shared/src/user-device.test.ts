import { describe, expect, it } from 'vitest'

import { userDeviceDeclaration, type UserDeviceState } from './user-device'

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

describe('userDeviceDeclaration', () => {
  it('sends nothing about the computer while the setting is Off', () => {
    const off = userDeviceDeclaration({ descriptor, mode: 'off' })

    expect(off).toEqual({ device_id: 'dev-0001', mode: 'off' })
    expect(JSON.stringify(off)).not.toMatch(/teks-mbp|\/Users\/tek|macOS/)
  })

  it('sends the full descriptor with the setting while it is on', () => {
    expect(userDeviceDeclaration({ descriptor, mode: 'ask' })).toEqual({ ...descriptor, mode: 'ask' })
  })
})
