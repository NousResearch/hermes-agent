// @vitest-environment jsdom
import { afterEach, describe, expect, it } from 'vitest'

import { routeSessionOwnerFromHash, sessionRoute } from '@/app/routes'

import {
  browserDraftOwnerFromHash,
  browserOuterLocalDraftOwner,
  clearStaleBrowserProfileSearch,
  newChatRoute,
  routeNewChatOwnerFromHash,
  sessionRouteOwnerForWindow,
  supportsBrowserDraftUrl,
  syncBrowserNewChatUrl
} from './browser-session-url'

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

  it('builds and parses new-chat draft hash routes for remote and local owners', () => {
    expect(newChatRoute({ connectionId: 'local', profile: 'work' })).toBe('/')
    expect(newChatRoute({ connectionId: 'hosted', profile: 'Reviewer' })).toBe('/?connection=hosted&profile=Reviewer')
    expect(newChatRoute({ connectionId: 'hosted', profile: 'alias', targetProfile: 'Reviewer' })).toBe(
      '/?connection=hosted&profile=Reviewer'
    )

    expect(routeNewChatOwnerFromHash('#/')).toBeNull()
    expect(routeNewChatOwnerFromHash('')).toBeNull()
    expect(routeNewChatOwnerFromHash('#/sess-1?connection=hosted&profile=Reviewer')).toBeNull()
    expect(routeNewChatOwnerFromHash('#/settings?profile=work')).toBeNull()
    expect(routeNewChatOwnerFromHash('#/?connection=hosted&profile=Reviewer')).toEqual({
      connectionId: 'hosted',
      profile: 'Reviewer'
    })
    expect(routeNewChatOwnerFromHash('#/?connection=hosted')).toEqual({
      connectionId: 'hosted',
      profile: 'default'
    })
    expect(routeNewChatOwnerFromHash('#/?profile=work')).toEqual({
      connectionId: 'local',
      profile: 'work'
    })
  })

  it('syncBrowserNewChatUrl updates ?profile= for local agents, clears peer flags, and resets hash draft query', () => {
    window.document.documentElement.dataset.hermesDesktopHost = 'browser'
    const state = { idx: 2, key: 'k2', usr: null }
    window.history.replaceState(
      state,
      '',
      '/hermes?shell=classic&peer=1&profileWindow=1&connectionId=hosted&profile=Reviewer#/?connection=hosted&profile=Reviewer'
    )

    const navigate = (to: string) => {
      const next = new URL(window.location.href)
      next.hash = `#${to}`
      window.history.replaceState(window.history.state, '', `${next.pathname}${next.search}${next.hash}`)
    }

    expect(syncBrowserNewChatUrl({ connectionId: 'local', profile: 'hermes-contributor' }, navigate)).toBe(true)
    expect(window.location.pathname).toBe('/hermes')
    expect(window.location.search).toBe('?shell=classic&profile=hermes-contributor')
    expect(window.location.hash).toBe('#/')
    expect(window.history.state).toEqual(state)

    expect(syncBrowserNewChatUrl({ connectionId: 'local', profile: 'hermes-contributor' }, navigate)).toBe(false)
  })

  it('syncBrowserNewChatUrl strips stale ?profile= and writes #/?connection=...&profile=... for remote agents', () => {
    window.document.documentElement.dataset.hermesDesktopHost = 'browser'
    window.history.replaceState(null, '', '/?profile=hermes-contributor#/')

    const navigated: Array<[string, { replace?: boolean } | undefined]> = []
    const navigate = (to: string, opts?: { replace?: boolean }) => {
      navigated.push([to, opts])
      const next = new URL(window.location.href)
      next.hash = `#${to}`
      window.history.replaceState(window.history.state, '', `${next.pathname}${next.search}${next.hash}`)
    }

    expect(syncBrowserNewChatUrl({ connectionId: 'hosted', profile: 'Reviewer' }, navigate)).toBe(true)
    expect(window.location.search).toBe('')
    expect(window.location.hash).toBe('#/?connection=hosted&profile=Reviewer')
    expect(navigated).toEqual([['/?connection=hosted&profile=Reviewer', { replace: true }]])
  })

  it('syncBrowserNewChatUrl preserves matching relayed peer windows and ignores secondary/HUD/native windows', () => {
    window.document.documentElement.dataset.hermesDesktopHost = 'browser'
    window.history.replaceState(null, '', '/?peer=1&profileWindow=1&connectionId=hosted&profile=Reviewer#/')

    expect(syncBrowserNewChatUrl({ connectionId: 'hosted', profile: 'Reviewer' })).toBe(false)
    expect(window.location.search).toBe('?peer=1&profileWindow=1&connectionId=hosted&profile=Reviewer')
    expect(window.location.hash).toBe('#/')

    expect(syncBrowserNewChatUrl({ connectionId: 'other', profile: 'ops' })).toBe(true)
    expect(window.location.search).toBe('')
    expect(window.location.hash).toBe('#/?connection=other&profile=ops')

    window.history.replaceState(null, '', '/?win=secondary&connectionId=hosted&profile=Reviewer#/s1')
    expect(syncBrowserNewChatUrl({ connectionId: 'local', profile: 'work' })).toBe(false)
    expect(window.location.search).toBe('?win=secondary&connectionId=hosted&profile=Reviewer')

    window.history.replaceState(null, '', '/?win=hud&profile=work#/')
    expect(syncBrowserNewChatUrl({ connectionId: 'local', profile: 'default' })).toBe(false)
    expect(window.location.search).toBe('?win=hud&profile=work')

    delete window.document.documentElement.dataset.hermesDesktopHost
    window.history.replaceState(null, '', '/?profile=work#/')
    expect(syncBrowserNewChatUrl({ connectionId: 'local', profile: 'default' })).toBe(false)
    expect(window.location.search).toBe('?profile=work')
  })

  it('syncBrowserNewChatUrl refuses to mutate search or hash once live hash leaves the draft route', () => {
    window.document.documentElement.dataset.hermesDesktopHost = 'browser'

    window.history.replaceState(null, '', '/?profile=home#/saved-chat')
    expect(syncBrowserNewChatUrl({ connectionId: 'hosted', profile: 'Reviewer' })).toBe(false)
    expect(window.location.search).toBe('?profile=home')
    expect(window.location.hash).toBe('#/saved-chat')

    expect(syncBrowserNewChatUrl({ connectionId: 'local', profile: 'work' })).toBe(false)
    expect(window.location.search).toBe('?profile=home')
    expect(window.location.hash).toBe('#/saved-chat')

    // Empty hash and draft hashes remain writable.
    window.history.replaceState(null, '', '/?profile=home')
    expect(syncBrowserNewChatUrl({ connectionId: 'local', profile: 'work' })).toBe(true)
    expect(window.location.search).toBe('?profile=work')
  })

  it('gates browserDraftOwnerFromHash and browserOuterLocalDraftOwner strictly to the main Webapp window', () => {
    delete window.document.documentElement.dataset.hermesDesktopHost
    window.history.replaceState(null, '', '/?profile=work#/?connection=hosted&profile=Reviewer')
    expect(supportsBrowserDraftUrl()).toBe(false)
    expect(browserDraftOwnerFromHash()).toBeNull()
    expect(browserOuterLocalDraftOwner()).toBeNull()

    window.document.documentElement.dataset.hermesDesktopHost = 'browser'
    expect(supportsBrowserDraftUrl()).toBe(true)
    expect(browserDraftOwnerFromHash()).toEqual({ connectionId: 'hosted', profile: 'Reviewer' })
    expect(browserOuterLocalDraftOwner()).toEqual({ connectionId: 'local', profile: 'work' })

    window.history.replaceState(null, '', '/?win=secondary&profile=work#/?connection=hosted&profile=Reviewer')
    expect(supportsBrowserDraftUrl()).toBe(false)
    expect(browserDraftOwnerFromHash()).toBeNull()
    expect(browserOuterLocalDraftOwner()).toBeNull()

    window.history.replaceState(null, '', '/?win=hud&profile=work#/?connection=hosted&profile=Reviewer')
    expect(supportsBrowserDraftUrl()).toBe(false)
    expect(browserDraftOwnerFromHash()).toBeNull()
    expect(browserOuterLocalDraftOwner()).toBeNull()
  })
})
