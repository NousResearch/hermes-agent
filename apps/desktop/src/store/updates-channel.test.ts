import { describe, expect, it } from 'vitest'

import type { DesktopUpdateStatus, DesktopVersionInfo } from '@/global'

import { sourceUpdateChannel, sourceUpdateTrack } from './updates'
import { packagedUpdateChannel } from './updates-channel'

const status = (fields: Partial<DesktopUpdateStatus>): DesktopUpdateStatus => ({
  supported: true,
  mechanism: 'posix-handoff',
  channelSelectable: true,
  ...fields
})

describe('sourceUpdateChannel', () => {
  it('offers the selector only where the choice is stable or main and can be saved', () => {
    expect(sourceUpdateChannel(status({ channel: 'stable' }))).toBe('stable')
    expect(sourceUpdateChannel(status({ mechanism: 'windows-handoff', branch: 'main' }))).toBe('main')

    // Packages bake their channel; a preview channel is not the user's to flip here.
    for (const mechanism of ['electron-updater', 'app-installer', 'microsoft-store', 'external'] as const) {
      expect(sourceUpdateChannel(status({ mechanism, channel: 'stable' }))).toBeNull()
    }

    expect(sourceUpdateChannel(status({ channel: 'pm-preview' }))).toBeNull()
    expect(sourceUpdateChannel(status({ supported: false, channel: 'stable' }))).toBeNull()
    expect(sourceUpdateChannel(null)).toBeNull()
    // A runtime older than --set-channel answers checks but cannot save a channel.
    expect(sourceUpdateChannel(status({ channel: 'stable', channelSelectable: undefined }))).toBeNull()
    // A custom branch is neither stable releases nor every commit on main.
    expect(sourceUpdateChannel(status({ branch: 'feature/gui' }))).toBeNull()
  })
})

describe('sourceUpdateTrack', () => {
  it('names what a source checkout follows, including a custom branch and older runtimes', () => {
    expect(sourceUpdateTrack(status({ channel: 'stable', channelSelectable: undefined }))).toEqual({ kind: 'stable' })
    expect(sourceUpdateTrack(status({ branch: 'main' }))).toEqual({ kind: 'main' })
    expect(sourceUpdateTrack(status({ branch: 'feature/gui' }))).toEqual({ kind: 'branch', name: 'feature/gui' })
    // Packages own their channel; preview channels are not a source track.
    expect(sourceUpdateTrack(status({ mechanism: 'electron-updater', channel: 'stable' }))).toBeNull()
    expect(sourceUpdateTrack(status({ channel: 'pm-preview' }))).toBeNull()
  })
})

const version = (fields: Partial<DesktopVersionInfo>): DesktopVersionInfo => ({
  appVersion: '0.24.0',
  electronVersion: '40',
  nodeVersion: '26',
  platform: 'darwin',
  hermesRoot: '/test/hermes',
  ...fields
})

describe('packagedUpdateChannel', () => {
  it('resolves baked channels for packaged bundles, app-installer MSIX, and Microsoft Store builds', () => {
    expect(
      packagedUpdateChannel(
        { supported: true, mechanism: 'electron-updater', channel: 'stable' },
        version({ payload: 'bundled', updateMechanism: 'electron-updater', channel: 'stable' })
      )
    ).toEqual({ channel: 'stable', storeManaged: false })

    expect(
      packagedUpdateChannel(
        { supported: true, mechanism: 'electron-updater', channel: 'canary' },
        version({ payload: 'bundled', updateMechanism: 'electron-updater', channel: 'canary' })
      )
    ).toEqual({ channel: 'canary', storeManaged: false })

    expect(
      packagedUpdateChannel(
        { supported: true, mechanism: 'app-installer' },
        version({ payload: 'bundled', updateMechanism: 'app-installer', channel: 'stable' })
      )
    ).toEqual({ channel: 'stable', storeManaged: false })

    expect(
      packagedUpdateChannel(
        { supported: true, mechanism: 'microsoft-store' },
        version({ payload: 'bundled', updateMechanism: 'microsoft-store', channel: 'stable' })
      )
    ).toEqual({ channel: 'stable', storeManaged: true })

    expect(packagedUpdateChannel({ supported: true, mechanism: 'microsoft-store' }, null)).toEqual({
      channel: 'stable',
      storeManaged: true
    })

    expect(
      packagedUpdateChannel(
        { supported: false, mechanism: 'external', reason: 'bundled-not-appinstaller' },
        version({ payload: 'bundled', updateMechanism: 'external', channel: 'canary' })
      )
    ).toEqual({ channel: 'canary', storeManaged: false })

    expect(
      packagedUpdateChannel(
        { supported: true, mechanism: 'electron-updater', channel: 'beta' },
        version({ payload: 'bundled', updateMechanism: 'electron-updater', channel: 'beta' })
      )
    ).toEqual({ channel: 'beta', storeManaged: false })

    expect(
      packagedUpdateChannel(
        null,
        version({ payload: 'bundled', updateMechanism: 'electron-updater', channel: 'stable' })
      )
    ).toEqual({ channel: 'stable', storeManaged: false })
  })

  it('returns null for source checkouts, bootstrap shells, commit builds, and browser/dev installs', () => {
    expect(
      packagedUpdateChannel(status({ channel: 'stable' }), version({ payload: 'bootstrap', channel: 'stable' }))
    ).toBeNull()
    expect(
      packagedUpdateChannel(
        status({ mechanism: 'windows-handoff', channel: 'stable', channelSelectable: undefined }),
        null
      )
    ).toBeNull()
    expect(
      packagedUpdateChannel(
        { supported: true, behind: 0 },
        version({ payload: 'bootstrap', updateMechanism: 'self', channel: 'stable' })
      )
    ).toBeNull()
    expect(
      packagedUpdateChannel(
        { supported: false, mechanism: 'external', reason: 'commit-build' },
        version({ payload: 'bundled', source: 'commit-build', updateMechanism: 'external', channel: null })
      )
    ).toBeNull()
    expect(packagedUpdateChannel({ supported: true, behind: 0 }, version({ platform: 'browser' }))).toBeNull()
    // Both guards must hold on their own: a handoff checkout or a browser status that still carries a channel.
    expect(
      packagedUpdateChannel(status({ mechanism: 'posix-handoff', channel: 'stable' }), version({ channel: 'stable' }))
    ).toBeNull()
    expect(
      packagedUpdateChannel({ supported: true, behind: 0, channel: 'stable' }, version({ platform: 'browser' }))
    ).toBeNull()
    expect(
      packagedUpdateChannel(
        { supported: true, mechanism: 'app-installer' },
        version({ payload: 'bundled', updateMechanism: 'app-installer', channel: null })
      )
    ).toBeNull()
  })
})
