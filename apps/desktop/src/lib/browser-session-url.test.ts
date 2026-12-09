// @vitest-environment jsdom
import { afterEach, describe, expect, it } from 'vitest'

import { routeSessionOwnerFromHash, sessionRoute } from '@/app/routes'

import { clearStaleBrowserProfileSearch, sessionRouteOwnerForWindow } from './browser-session-url'

afterEach(() => {
  delete document.documentElement.dataset.hermesDesktopHost
  window.history.replaceState(null, '', '/#/')
})

describe('browser-session-url', () => {
  it('omits hash owner when location.search already matches the same local or relayed target', () => {
    expect(sessionRouteOwnerForWindow({ connectionId: 'local', profile: 'p2' }, '?profile=p2')).toBeUndefined()
    expect(
      sessionRouteOwnerForWindow(
        { connectionId: 'dados-fly', profile: 'default' },
        '?peer=1&profileWindow=1&connectionId=dados-fly&profile=default'
      )
    ).toBeUndefined()

    expect(
      sessionRouteOwnerForWindow({ connectionId: 'dados-fly', profile: 'default' }, '?profile=hermes-contributor')
    ).toEqual({ connectionId: 'dados-fly', profile: 'default' })
    expect(
      sessionRouteOwnerForWindow({ connectionId: 'local', profile: 'home' }, '?profile=hermes-contributor')
    ).toEqual({ connectionId: 'local', profile: 'home' })
  })

  it('clears stale ?profile= in Webapp when viewing a remote or different local profile session, keeping router state', () => {
    document.documentElement.dataset.hermesDesktopHost = 'browser'
    const state = { idx: 4, key: 'k1', usr: null }
    window.history.replaceState(state, '', '/?profile=hermes-contributor#/s1?connection=dados-fly&profile=default')

    expect(clearStaleBrowserProfileSearch({ connectionId: 'dados-fly', profile: 'default' })).toBe(true)
    expect(window.location.search).toBe('')
    expect(window.location.hash).toBe('#/s1?connection=dados-fly&profile=default')
    expect(window.history.state).toEqual(state)
  })

  it('preserves ?profile= when the opened session matches the tab profile, and ignores secondary or native windows', () => {
    document.documentElement.dataset.hermesDesktopHost = 'browser'
    window.history.replaceState(null, '', '/?profile=p2#/s1')
    expect(clearStaleBrowserProfileSearch({ connectionId: 'local', profile: 'p2' })).toBe(false)
    expect(window.location.search).toBe('?profile=p2')

    // Secondary pop-outs remain pinned to their search params.
    window.history.replaceState(null, '', '/?win=secondary&connectionId=mini&profile=research#/m1')
    expect(clearStaleBrowserProfileSearch({ connectionId: 'local', profile: 'default' })).toBe(false)
    expect(window.location.search).toBe('?win=secondary&connectionId=mini&profile=research')

    // Native Electron never mutates location.search.
    delete document.documentElement.dataset.hermesDesktopHost
    window.history.replaceState(null, '', '/?profile=hermes-contributor#/s1')
    expect(clearStaleBrowserProfileSearch({ connectionId: 'dados-fly', profile: 'default' })).toBe(false)
    expect(window.location.search).toBe('?profile=hermes-contributor')
  })

  it('clears relayed peer query flags when navigating to a session on another machine', () => {
    document.documentElement.dataset.hermesDesktopHost = 'browser'
    window.history.replaceState(
      null,
      '',
      '/?peer=1&profileWindow=1&connectionId=dados-fly&profile=default#/s-local?profile=home'
    )

    expect(clearStaleBrowserProfileSearch({ connectionId: 'local', profile: 'home' })).toBe(true)
    expect(window.location.search).toBe('')
    expect(window.location.hash).toBe('#/s-local?profile=home')
  })

  it('preserves explicit local default owner when leaving a named-profile tab so copied links stay unambiguous on a named-profile gateway', () => {
    document.documentElement.dataset.hermesDesktopHost = 'browser'
    window.history.replaceState(null, '', '/?profile=work#/')

    const owner = sessionRouteOwnerForWindow({ connectionId: 'local', profile: 'default' })
    expect(owner).toEqual({ connectionId: 'local', profile: 'default' })

    const route = sessionRoute('shared-1', owner)
    expect(route).toBe('/shared-1?profile=default')

    window.history.replaceState(null, '', `/?profile=work#${route}`)
    expect(clearStaleBrowserProfileSearch({ connectionId: 'local', profile: 'default' })).toBe(true)
    expect(window.location.search).toBe('')
    expect(window.location.hash).toBe('#/shared-1?profile=default')
    expect(routeSessionOwnerFromHash()).toEqual({ connectionId: 'local', profile: 'default' })
  })
})
