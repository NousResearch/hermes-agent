import { describe, expect, it } from 'vitest'

import { portalAgentSwatch } from '@/lib/portal-profile-color'
import { profileColor } from '@/lib/profile-color'
import {
  $portalAgentAvatars,
  $portalAgentPhotos,
  defaultAvatarIndexFor,
  dropPortalAgentAvatar,
  resolvePortalAgentAvatar,
  setPortalAgentAvatar
} from '@/store/portal-agent-avatar'

describe('reserved profile names', () => {
  it('resolve deterministically and store own avatar entries', () => {
    for (const profile of ['constructor', 'toString', 'valueOf', 'hasOwnProperty', '__proto__']) {
      $portalAgentAvatars.set({})
      $portalAgentPhotos.set({})
      const color = profileColor(profile)
      expect(color).toMatch(/^hsl\(/)
      expect(resolvePortalAgentAvatar(profile, {}, {})).toEqual({
        image: null,
        index: defaultAvatarIndexFor(profile),
        inverted: false,
        mask: portalAgentSwatch(color)
      })

      const ownColors = Object.fromEntries([[profile, '#6d28d9']])
      expect(resolvePortalAgentAvatar(profile, {}, ownColors).mask.id).toBe('violet')

      setPortalAgentAvatar(profile, { index: 44, inverted: true })
      expect(Object.hasOwn($portalAgentAvatars.get(), profile)).toBe(true)
      expect(resolvePortalAgentAvatar(profile, $portalAgentAvatars.get(), {})).toMatchObject({
        index: 44,
        inverted: true
      })

      dropPortalAgentAvatar(profile)
      expect(Object.hasOwn($portalAgentAvatars.get(), profile)).toBe(false)
    }
  })
})
