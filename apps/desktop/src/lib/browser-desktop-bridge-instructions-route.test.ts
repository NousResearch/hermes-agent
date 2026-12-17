// @vitest-environment jsdom
import { atom } from 'nanostores'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import {
  $profileRemoteOverrides,
  $profileRouteFacts,
  ensureInstructionsRoute,
  refreshProfileRemoteOverrides
} from '@/store/profile-remote-override'
import { projectInstructionsOwner } from '@/store/project-instructions'
import { $connection } from '@/store/session'
import { providePortalPresentation } from '@/store/shell-presentation'
import { clearWebappSession, seedWebappSession } from '@/test/webapp-session'

import { installBrowserDesktopBridge } from './browser-desktop-bridge'

type ServedWindow = Window & { __HERMES_DASHBOARD_PROFILE__?: string; hermesDesktop?: Window['hermesDesktop'] }

const win = window as unknown as ServedWindow

beforeEach(() => {
  providePortalPresentation(atom(false))
  $profileRouteFacts.set({ routes: {} })
  vi.stubGlobal(
    'fetch',
    vi.fn(async () => new Response(JSON.stringify({ profiles: [{ name: 'default' }, { name: 'research' }] })))
  )
  win.__HERMES_DASHBOARD_PROFILE__ = 'default'
  seedWebappSession('served-token')
  expect(installBrowserDesktopBridge()).toBe(true)
})

afterEach(() => {
  delete win.__HERMES_DASHBOARD_PROFILE__
  $profileRemoteOverrides.set({})
  clearWebappSession()
  Reflect.deleteProperty(win, 'hermesDesktop')
  document.documentElement.removeAttribute('data-hermes-desktop-host')
  $connection.set(null)
  $profileRouteFacts.set({ routes: {} })
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

describe('project instructions routes on the served Webapp', () => {
  it('pins an explicit local owner to the serving gateway, so the editor reads instead of failing', async () => {
    for (const profile of ['default', 'research']) {
      await ensureInstructionsRoute(profile)

      // The dialog throws its read error without a request while this is null.
      expect(projectInstructionsOwner('local', profile)).toEqual({ connectionId: 'local', profile, route: 'local' })
    }
  })

  it('does not badge the serving host as an override when refreshing the profile rail', async () => {
    await refreshProfileRemoteOverrides(['default', 'research'])
    expect($profileRemoteOverrides.get()).toEqual({})
    expect(projectInstructionsOwner('local', 'research')).toEqual({
      connectionId: 'local',
      profile: 'research',
      route: 'local'
    })
  })

  it('keeps the serving gateway apart from relayed machines and the untagged route', async () => {
    const config = await win.hermesDesktop!.getConnectionConfig!('research')

    // The serving gateway is the tab's only `'local'`: no mode or primary move carries it off.
    expect(config.instructionsRoute).toEqual({ local: 'local', missing: 'primary', unprofiledLocal: 'local' })
    await expect(win.hermesDesktop!.getConnectionConfig!()).resolves.not.toHaveProperty('instructionsRoute')

    await ensureInstructionsRoute('research')
    // A saved machine relayed through the serving gateway keeps its own registry id.
    expect(projectInstructionsOwner('cloud-1', 'research').connectionId).toBe('cloud-1')
  })
})
