// @vitest-environment jsdom
import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { useDefaultProfilePreference } from '@/app/gateway/hooks/use-default-profile-preference'
import type { DesktopProfileRoute } from '@/global'
import { deferred } from '@/test/deferred'

import * as preference from './default-profile'

// The native bridge is the persistence boundary; the renderer owns only a mirror.
afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

describe('default profile preference', () => {
  it('keeps a pick made while the startup read is pending; a newly saved default expires it', async () => {
    preference.$defaultProfileRoute.set(null)
    const read = deferred<DesktopProfileRoute>()
    const saved = { connectionId: 'lab', profile: 'research' }
    const profile = { getDefault: vi.fn(() => read.promise), setDefault: vi.fn(async () => saved) }
    vi.stubGlobal('window', { hermesDesktop: { profile } })

    const loading = preference.refreshDefaultProfile()
    preference.beginProfilePick()()
    read.resolve({ connectionId: null, profile: 'personal' })
    await loading
    expect(preference.profilePickedInWindow()).toBe(true)

    await preference.setDefaultProfile(saved)
    expect(preference.profilePickedInWindow()).toBe(false)
  })

  // Another window renaming the saved default rewrites the same preference;
  // only a default someone chose (or a bridge that names no change) expires a pick.
  it.each([
    ['renamed', true],
    ['removed', true],
    ['chosen', false],
    [undefined, false]
  ] as const)('a cross-window %s default keeps this window\'s pick: %s', (change, kept) => {
    let listener!: (route: DesktopProfileRoute | null, change?: 'chosen' | 'removed' | 'renamed') => void
    const onDefaultChanged = vi.fn(callback => {
      listener = callback

      return vi.fn()
    })
    vi.stubGlobal('window', { hermesDesktop: { profile: { onDefaultChanged } } })
    preference.$defaultProfileRoute.set({ connectionId: null, profile: 'personal' })
    const stop = preference.subscribeDefaultProfile()
    preference.beginProfilePick()()

    listener(change === 'removed' ? null : { connectionId: null, profile: 'personal-2' }, change)
    expect(preference.profilePickedInWindow()).toBe(kept)
    stop?.()
  })

  it('a pick counts only once committed, and only while no later pick or generic New session replaced it', () => {
    preference.$defaultProfileRoute.set({ connectionId: null, profile: 'personal' })
    const stale = preference.beginProfilePick()
    expect(preference.profilePickedInWindow()).toBe(false)
    const current = preference.beginProfilePick()
    stale()
    expect(preference.profilePickedInWindow()).toBe(false)
    current()
    expect(preference.profilePickedInWindow()).toBe(true)

    const pending = preference.beginProfilePick()
    preference.clearProfilePick()
    pending()
    expect(preference.profilePickedInWindow()).toBe(false)
  })

  it('subscribes before loading, mirrors cross-window changes, and tears down', async () => {
    const oldRoute = { connectionId: null, profile: 'personal' }
    const nextRoute = { connectionId: 'lab', profile: 'research' }
    const read = deferred<typeof oldRoute>()
    let listener!: (route: DesktopProfileRoute | null) => void
    const off = vi.fn()

    const onDefaultChanged = vi.fn(callback => {
      listener = callback

      return off
    })

    const getDefault = vi.fn(() => {
      expect(onDefaultChanged).toHaveBeenCalledTimes(1)

      return read.promise
    })

    vi.stubGlobal('window', { hermesDesktop: { profile: { getDefault, onDefaultChanged } } })
    const { unmount } = renderHook(useDefaultProfilePreference)

    await act(async () => {
      listener(nextRoute)
      read.resolve(oldRoute)
      await read.promise
    })
    expect(preference.$defaultProfileRoute.get()).toEqual(nextRoute)
    unmount()
    expect(off).toHaveBeenCalledTimes(1)
  })

  it('publishes only successful native writes and rejects stale refreshes', async () => {
    const first = { connectionId: null, profile: 'personal' }
    const second = { connectionId: 'lab', profile: 'research' }
    const read = deferred<typeof first>()
    const getDefault = vi.fn(() => read.promise)
    const setDefault = vi.fn(async () => second)
    vi.stubGlobal('window', { hermesDesktop: { profile: { getDefault, setDefault } } })

    const refreshing = preference.refreshDefaultProfile()
    await preference.setDefaultProfile(second)
    read.resolve(first)
    await refreshing
    expect(preference.$defaultProfileRoute.get()).toEqual(second)

    setDefault.mockRejectedValueOnce(new Error('read-only preferences'))
    await expect(preference.setDefaultProfile(first)).rejects.toThrow('read-only preferences')
    expect(preference.$defaultProfileRoute.get()).toEqual(second)
    expect(setDefault).toHaveBeenLastCalledWith(first)
  })
})
