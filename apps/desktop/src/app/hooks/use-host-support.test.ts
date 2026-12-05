import { describe, expect, it } from 'vitest'

import { hostSupportFromStatus } from './use-host-support'

describe('hostSupportFromStatus', () => {
  it('keeps every control for an older backend or a status that has not answered', () => {
    for (const status of [undefined, null, {}, { version: '0.1' }]) {
      expect(hostSupportFromStatus(status)).toEqual({ configFile: true, realBrowserProfile: true })
    }
  })

  it('turns off only what the backend says it cannot do', () => {
    expect(hostSupportFromStatus({ config_file_tooling: false, real_browser_profile: true })).toEqual({
      configFile: false,
      realBrowserProfile: true
    })
    expect(hostSupportFromStatus({ config_file_tooling: true, real_browser_profile: false })).toEqual({
      configFile: true,
      realBrowserProfile: false
    })
  })
})
