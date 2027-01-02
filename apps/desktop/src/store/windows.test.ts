// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $activeGatewayProfile } from './profile'
import { $connection, $sessions } from './session'
import {
  canOpenBrowserWindow,
  canOpenNewWindow,
  canOpenSessionInTerminal,
  isPeerInstanceWindow,
  isProfilePinnedWindow,
  isRestartedWindow,
  openBrowserInNewWindow,
  openNewWindow,
  openSessionInNewWindow,
  openSessionInTerminal,
  reloadWithoutLaunchRoute,
  restartInPlace,
  restartOnConnection,
  secondaryWindowOwnerRoute,
  windowConnectionOverride
} from './windows'

const desktopWindow = window as unknown as { hermesDesktop?: Window['hermesDesktop'] }
const initialHermesDesktop = desktopWindow.hermesDesktop

const notifyError = vi.fn()

vi.mock('./notifications', () => ({
  notifyError: (...args: unknown[]) => notifyError(...args)
}))

function installBridge(
  openSessionWindow?: Window['hermesDesktop']['openSessionWindow'],
  openWindow?: Window['hermesDesktop']['openWindow'],
  openBrowserWindow?: Window['hermesDesktop']['openBrowserWindow']
) {
  desktopWindow.hermesDesktop = {
    ...(openSessionWindow ? { openSessionWindow } : {}),
    ...(openWindow ? { openWindow } : {}),
    ...(openBrowserWindow ? { openBrowserWindow } : {})
  } as unknown as Window['hermesDesktop']
}

beforeEach(() => {
  notifyError.mockClear()
})

afterEach(() => {
  if (initialHermesDesktop) {
    desktopWindow.hermesDesktop = initialHermesDesktop
  } else {
    delete desktopWindow.hermesDesktop
  }
})

describe('isPeerInstanceWindow', () => {
  it('recognizes only the full peer marker', () => {
    expect(isPeerInstanceWindow('?peer=1')).toBe(true)
    expect(isPeerInstanceWindow('?peer=0')).toBe(false)
    expect(isPeerInstanceWindow('?win=secondary')).toBe(false)
    expect(isPeerInstanceWindow('')).toBe(false)
  })
})

describe('isProfilePinnedWindow', () => {
  it('is set only by an explicit profile-window launch, not by an inherited peer route', () => {
    expect(isProfilePinnedWindow('?peer=1&profile=work&connectionId=&profileWindow=1')).toBe(true)
    expect(isProfilePinnedWindow('?peer=1&profile=work&connectionId=remote')).toBe(false)
    expect(isProfilePinnedWindow('?profileWindow=0')).toBe(false)
    expect(isProfilePinnedWindow('')).toBe(false)
  })
})

describe('openSessionInNewWindow', () => {
  it('no-ops without a session id', async () => {
    const open = vi.fn().mockResolvedValue({ ok: true })
    installBridge(open)

    await openSessionInNewWindow('')

    expect(open).not.toHaveBeenCalled()
    expect(notifyError).not.toHaveBeenCalled()
  })

  it('no-ops gracefully when the bridge is absent (web fallback)', async () => {
    delete desktopWindow.hermesDesktop

    await openSessionInNewWindow('s1')

    expect(notifyError).not.toHaveBeenCalled()
  })

  it('carries the owner route: tagged row wins, an unlisted child rides its parent (#82768, #120213)', async () => {
    const open = vi.fn().mockResolvedValue({ ok: true })
    installBridge(open)
    $activeGatewayProfile.set('work')
    $sessions.set([{ id: 's1', profile: 'research', connection_id: 'remote-a' } as never])

    await openSessionInNewWindow('s1')
    await openSessionInNewWindow('child-not-listed-yet', { watch: true, parentSessionId: 's1' })
    // No parent hint and not listed anywhere: falls back to the viewed profile.
    await openSessionInNewWindow('orphan-not-listed-yet', { watch: true })

    expect(open).toHaveBeenCalledWith('s1', { profile: 'research', connectionId: 'remote-a', watch: undefined })
    expect(open).toHaveBeenCalledWith('child-not-listed-yet', {
      profile: 'research',
      connectionId: 'remote-a',
      watch: true
    })
    expect(open).toHaveBeenCalledWith('orphan-not-listed-yet', { profile: 'work', connectionId: null, watch: true })
    expect(notifyError).not.toHaveBeenCalled()
    // The owner resolver's lazy import is the heavy session-actions module.
  }, 60_000)

  it('notifies on an ok:false result', async () => {
    installBridge(vi.fn().mockResolvedValue({ ok: false, error: 'invalid-session-id' }))

    await openSessionInNewWindow('s1')

    expect(notifyError).toHaveBeenCalledTimes(1)
  })

  it('notifies when the bridge throws', async () => {
    installBridge(vi.fn().mockRejectedValue(new Error('boom')))

    await openSessionInNewWindow('s1')

    expect(notifyError).toHaveBeenCalledTimes(1)
  })
})

describe('canOpenNewWindow', () => {
  it('is off on a touch-only Webapp: any mouse, and a native touchscreen, keep it', () => {
    const host = document.documentElement.dataset
    const pointer = (coarse: boolean, mouse = !coarse) =>
      vi.stubGlobal('matchMedia', (query: string) => ({ matches: query.includes('any-pointer: fine') ? mouse : coarse }))

    installBridge(undefined, vi.fn())

    try {
      host.hermesDesktopHost = 'browser'
      pointer(true)
      expect(canOpenNewWindow()).toBe(false)
      pointer(true, true) // a touch laptop
      expect(canOpenNewWindow()).toBe(true)
      pointer(false)
      expect(canOpenNewWindow()).toBe(true)
      delete host.hermesDesktopHost
      pointer(true)
      expect(canOpenNewWindow()).toBe(true)
    } finally {
      delete host.hermesDesktopHost
      vi.unstubAllGlobals()
    }
  })
})

describe('openNewWindow', () => {
  it('no-ops gracefully when the bridge is absent (web fallback)', async () => {
    delete desktopWindow.hermesDesktop

    await openNewWindow()

    expect(notifyError).not.toHaveBeenCalled()
  })

  it('notifies on an ok:false result', async () => {
    installBridge(undefined, vi.fn().mockResolvedValue({ ok: false, error: 'nope' }))

    await openNewWindow()

    expect(notifyError).toHaveBeenCalledTimes(1)
  })
})

describe('openBrowserInNewWindow', () => {
  it('returns false without a tab id', async () => {
    const open = vi.fn().mockResolvedValue({ ok: true })
    installBridge(undefined, undefined, open)

    expect(await openBrowserInNewWindow('')).toBe(false)
    expect(open).not.toHaveBeenCalled()
    expect(notifyError).not.toHaveBeenCalled()
  })

  it('returns false when the bridge is absent', async () => {
    delete desktopWindow.hermesDesktop

    expect(canOpenBrowserWindow()).toBe(false)
    expect(await openBrowserInNewWindow('tab-1')).toBe(false)
    expect(notifyError).not.toHaveBeenCalled()
  })

  it('invokes the bridge with the tab id', async () => {
    const open = vi.fn().mockResolvedValue({ ok: true })
    installBridge(undefined, undefined, open)

    expect(canOpenBrowserWindow()).toBe(true)
    expect(await openBrowserInNewWindow('tab-1')).toBe(true)
    expect(open).toHaveBeenCalledWith('tab-1')
    expect(notifyError).not.toHaveBeenCalled()
  })

  it('returns false and notifies on an ok:false result', async () => {
    installBridge(undefined, undefined, vi.fn().mockResolvedValue({ ok: false, error: 'invalid-tab-id' }))

    expect(await openBrowserInNewWindow('tab-1')).toBe(false)
    expect(notifyError).toHaveBeenCalledTimes(1)
  })

  it('returns false and notifies when the bridge throws', async () => {
    installBridge(undefined, undefined, vi.fn().mockRejectedValue(new Error('boom')))

    expect(await openBrowserInNewWindow('tab-1')).toBe(false)
    expect(notifyError).toHaveBeenCalledTimes(1)
  })
})

describe('openSessionInTerminal', () => {
  it('hands a session to the bridge, and is a no-op without one or without a session id', async () => {
    const open = vi.fn().mockResolvedValue({ ok: true })
    desktopWindow.hermesDesktop = { openSessionInTerminal: open } as unknown as Window['hermesDesktop']

    expect(canOpenSessionInTerminal()).toBe(true)
    await openSessionInTerminal('', { cwd: '/work' })
    expect(open).not.toHaveBeenCalled()
    await openSessionInTerminal('s1', { cwd: '/work', profile: 'work' })
    expect(open).toHaveBeenCalledWith('s1', { cwd: '/work', profile: 'work' })

    delete desktopWindow.hermesDesktop

    expect(canOpenSessionInTerminal()).toBe(false)
    await openSessionInTerminal('s1')
    expect(open).toHaveBeenCalledTimes(1)
    expect(notifyError).not.toHaveBeenCalled()
  })
})

describe('secondaryWindowOwnerRoute', () => {
  it('parses an explicit (connectionId, profile) only for secondary windows', () => {
    expect(secondaryWindowOwnerRoute('?win=secondary&connectionId=mini&profile=research')).toEqual({
      connectionId: 'mini',
      profile: 'research'
    })
    expect(secondaryWindowOwnerRoute('?win=secondary&connectionId=mini')).toEqual({
      connectionId: 'mini',
      profile: 'default'
    })
    expect(secondaryWindowOwnerRoute('?connectionId=mini&profile=research')).toBeNull()
    expect(secondaryWindowOwnerRoute('?win=secondary&connectionId=')).toBeNull()
    expect(secondaryWindowOwnerRoute('?win=secondary&profile=research')).toBeNull()
  })

  it('inherits a non-local ambient connectionId for an unlisted subagent watch window on the browser host only', async () => {
    const open = vi.fn().mockResolvedValue({ ok: true })
    installBridge(open)
    $activeGatewayProfile.set('research')
    $connection.set({ connectionId: 'mini', mode: 'remote', profile: 'research', registryScoped: true } as never)

    try {
      // Native Electron keeps the prior connectionId: null argument when no owner resolved.
      delete document.documentElement.dataset.hermesDesktopHost
      await openSessionInNewWindow('orphan-mini-child', { watch: true })
      expect(open).toHaveBeenLastCalledWith('orphan-mini-child', {
        connectionId: null,
        profile: 'research',
        watch: true
      })

      // Browser Webapp falls back to the non-local ambient connectionId so relayed watch pop-outs keep their gateway.
      document.documentElement.dataset.hermesDesktopHost = 'browser'
      await openSessionInNewWindow('orphan-mini-child', { watch: true })
      expect(open).toHaveBeenLastCalledWith('orphan-mini-child', {
        connectionId: 'mini',
        profile: 'research',
        watch: true
      })
    } finally {
      delete document.documentElement.dataset.hermesDesktopHost
      $connection.set(null)
    }
  })
})

describe('reloadWithoutLaunchRoute', () => {
  afterEach(() => vi.unstubAllGlobals())

  function restart(href: string, go = reloadWithoutLaunchRoute, route: null | object = null) {
    const location = { href, search: new URL(href).search, reload: vi.fn(), replace: vi.fn() }
    const setActiveConnectionRoute = vi.fn()
    vi.stubGlobal('location', location)
    desktopWindow.hermesDesktop = { setActiveConnectionRoute } as unknown as Window['hermesDesktop']
    go()
    expect(setActiveConnectionRoute).toHaveBeenCalledExactlyOnceWith(route)

    return location
  }

  it('marks a Light main window restarted so a removed saved default is skipped', () => {
    const location = restart('file:///app/index.html#/', () => {
      Object.assign(window.hermesDesktop, { remoteOnlyBackend: true })
      reloadWithoutLaunchRoute()
    })
    expect(String(location.replace.mock.calls[0]?.[0])).toBe('file:///app/index.html?restarted=1#/')
    expect(location.reload).not.toHaveBeenCalled()
  })

  it.each([
    ['full Desktop main', 'file:///app/index.html#/', false],
    ['Light peer', 'file:///app/index.html?peer=1#/', true]
  ])('keeps a plain reload for a %s window with no launch route', (_label, href, remoteOnlyBackend) => {
    const location = restart(href, () => {
      Object.assign(window.hermesDesktop, { remoteOnlyBackend })
      reloadWithoutLaunchRoute()
    })
    expect(location.reload).toHaveBeenCalledOnce()
    expect(location.replace).not.toHaveBeenCalled()
  })

  it('drops the gateway the window was opened on and keeps the rest of its address', () => {
    const location = restart('file:///app/index.html?peer=1&profile=default&connectionId=a&profileWindow=1#/')
    expect(String(location.replace.mock.calls[0]?.[0])).toBe('file:///app/index.html?peer=1#/')
    expect(location.reload).not.toHaveBeenCalled()
  })

  it('still reloads a window with no launch route left, where replacing the same #address does nothing', () => {
    const location = restart('file:///app/index.html?peer=1#/')
    expect(location.reload).toHaveBeenCalledOnce()
    expect(location.replace).not.toHaveBeenCalled()
  })

  it('restarts on a named gateway through Electron’s record, and says so until the next restart', () => {
    const location = restart('file:///app/index.html?peer=1&profile=default&connectionId=a#/', () => restartOnConnection('b'), {
      connectionId: 'b',
      profile: 'default',
      registryScoped: true
    })
    const url = String(location.replace.mock.calls[0]?.[0])
    expect(url).toBe('file:///app/index.html?peer=1&restarted=1#/')

    // Not in the address: applying another gateway moves Electron's record, and must win.
    vi.stubGlobal('location', new URL(url))
    expect([isRestartedWindow(), windowConnectionOverride()]).toEqual([true, null])
    expect(String(restart(url).replace.mock.calls[0]?.[0])).toBe('file:///app/index.html?peer=1#/')
  })

  it('restarts in place on the same profile, and leaves a window pinned there as it was opened', () => {
    const route = { connectionId: 'b', profile: 'work', registryScoped: true }
    const location = restart('file:///app/index.html?peer=1&profile=default&connectionId=a#/c', () => restartInPlace('b', 'work'), route)
    expect(String(location.replace.mock.calls[0]?.[0])).toBe('file:///app/index.html?peer=1&restarted=1#/c')

    const href = 'file:///app/index.html?peer=1&profile=work&connectionId=b&profileWindow=1#/c'
    const pinned = { href, search: new URL(href).search, reload: vi.fn(), replace: vi.fn() }
    vi.stubGlobal('location', pinned)
    restartInPlace('b', 'work')
    expect(pinned.reload).toHaveBeenCalledOnce()
    expect(pinned.replace).not.toHaveBeenCalled()

    const moved = restart(href, () => restartInPlace('b', 'home'), { ...route, profile: 'home' })
    expect(String(moved.replace.mock.calls[0]?.[0])).toBe('file:///app/index.html?peer=1&restarted=1#/c')
  })

  it('restarts in place on a profile whose remote has no saved id', () => {
    const href = 'file:///app/index.html?peer=1&profile=work&connectionId=&profileWindow=1#/c'
    const pinned = { href, search: new URL(href).search, reload: vi.fn(), replace: vi.fn() }
    vi.stubGlobal('location', pinned)
    restartInPlace(null, 'work')
    expect(pinned.reload).toHaveBeenCalledOnce()

    const route = { connectionId: null, profile: 'home', registryScoped: false }
    const moved = restart(href, () => restartInPlace(null, 'home'), route)
    expect(String(moved.replace.mock.calls[0]?.[0])).toBe('file:///app/index.html?peer=1#/c')
  })
})
