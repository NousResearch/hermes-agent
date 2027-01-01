import { afterEach, expect, it, vi } from 'vitest'

import { removeAppBadge } from './preview-guest-badge'

afterEach(() => vi.unstubAllGlobals())

it('takes the app badge, and nothing else, away from a page', () => {
  class PageNavigator {
    setAppBadge() {}
    clearAppBadge() {}
    share() {}
  }

  vi.stubGlobal('navigator', new PageNavigator())
  removeAppBadge({ executeInMainWorld: ({ func }) => func() })

  expect(['setAppBadge', 'clearAppBadge', 'share'].filter(name => name in navigator)).toEqual(['share'])
})
