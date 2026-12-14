/**
 * Two remote hosts can share the same `~/.hermes` path, so a `display.*` event
 * matched on `profile_key` alone would let host B's take-over repaint host A's
 * screen pane. The event must also have arrived on the bot's own connection.
 */

import { beforeEach, describe, expect, it, vi } from 'vitest'

import type * as routing from './routing'
import type { RosterRow } from './types'

const routeMock = vi.fn<() => { connectionId: string; profile: string; targetProfile?: string } | null>(() => null)

vi.mock('@hermes/plugin-sdk', () => ({
  host: { requestProfile: vi.fn(), retainProfile: vi.fn(), servedByHermesCloud: vi.fn(() => false) },
  resolveSiblingWsUrl: vi.fn()
}))

vi.mock('./routing', async importOriginal => {
  const actual = await importOriginal<typeof routing>()

  // A mocked route stands in for a resolved registry row; without one the real resolver runs, so
  // an orphaned (`owner_removed`) row behaves exactly as it does in the app.
  const resolveBotConnectionRoute = (bot: RosterRow): ReturnType<typeof actual.resolveBotConnectionRoute> => {
    const route = routeMock()

    return route
      ? { status: 'resolved', route: { ...route, mode: 'remote', targetProfile: route.targetProfile ?? route.profile } }
      : actual.resolveBotConnectionRoute(bot)
  }

  return {
    ...actual,
    resolveBotConnectionRoute,
    botConnectionRoute: (bot: RosterRow) => {
      const resolved = resolveBotConnectionRoute(bot)

      if (resolved.status === 'owner_removed') {
        throw new Error(`Bot ${resolved.profile} has no connection owner`)
      }

      return resolved.route
    }
  }
})

import { host, resolveSiblingWsUrl } from '@hermes/plugin-sdk'

import {
  displayRequest,
  isEventForBotScreen,
  isEventFromBotConnection,
  isManagedBackend,
  isStatusEventForBotScreen,
  resolveScreenWsUrl,
  tryRetainBotScreen
} from './screen-connection'

const bot = { name: 'ops' } as RosterRow
const orphan = { name: 'ops', remoteSource: true } as RosterRow
const key = '/home/hermes/.hermes'

describe('isEventForBotScreen', () => {
  it('ignores a same-profile-path event that arrived from another host', () => {
    routeMock.mockReturnValue({ connectionId: 'conn-a', profile: 'ops' })

    const fromB = { connectionId: 'conn-b', payload: { profile_key: key }, type: 'display.lease' as const }
    const fromA = { connectionId: 'conn-a', payload: { profile_key: key }, type: 'display.lease' as const }

    expect(isEventForBotScreen(bot, fromB, key)).toBe(false)
    expect(isEventForBotScreen(bot, fromA, key)).toBe(true)
  })

  it('still matches the untagged local socket for a local bot', () => {
    routeMock.mockReturnValue({ connectionId: 'local', profile: 'ops' })

    expect(isEventForBotScreen(bot, { payload: { profile_key: key }, type: 'display.lease' }, key)).toBe(true)
    expect(isEventForBotScreen(bot, { payload: { profile_key: '/other' }, type: 'display.lease' }, key)).toBe(false)
  })

  it('treats a row whose connection was removed as having no screen instead of throwing', () => {
    routeMock.mockReturnValue(null)

    // Runs for EVERY display.* event, so a throw here would kill the listener for a stale sidebar row.
    expect(isEventForBotScreen(orphan, { payload: { profile_key: '/x' } } as never, '/x')).toBe(false)
  })
})

describe('isEventFromBotConnection & isStatusEventForBotScreen', () => {
  beforeEach(() => {
    routeMock.mockReturnValue(null)
  })

  it('matches bare local bots to both untagged and explicit local events', () => {
    expect(isEventFromBotConnection(bot, { connectionId: undefined })).toBe(true)
    expect(isEventFromBotConnection(bot, { connectionId: 'local' })).toBe(true)
    expect(isEventFromBotConnection(bot, { connectionId: 'conn-b' })).toBe(false)
    expect(isEventFromBotConnection(orphan, { connectionId: 'local' })).toBe(false)
  })

  it('matches pre-settlement display.status pushes by (connection, targetProfile) and falls back to profile_key once known', () => {
    routeMock.mockReturnValue({ connectionId: 'conn-a', profile: 'alias', targetProfile: 'default' })

    expect(
      isStatusEventForBotScreen(
        bot,
        { type: 'display.status', connectionId: 'conn-a', payload: { profile: 'default', profile_key: key } },
        undefined
      )
    ).toBe(true)
    expect(
      isStatusEventForBotScreen(
        bot,
        { type: 'display.status', connectionId: 'conn-b', payload: { profile: 'default', profile_key: key } },
        undefined
      )
    ).toBe(false)
    expect(
      isStatusEventForBotScreen(
        bot,
        { type: 'display.status', connectionId: 'conn-a', payload: { profile: 'other', profile_key: key } },
        undefined
      )
    ).toBe(false)
    expect(
      isStatusEventForBotScreen(
        bot,
        { type: 'display.status', connectionId: 'conn-a', payload: { profile: 'default', profile_key: '/other' } },
        key
      )
    ).toBe(false)
  })
})

describe('tryRetainBotScreen', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    routeMock.mockReturnValue(null)
  })

  it('returns null for owner_removed and delegates resolved routes to host.retainProfile', async () => {
    await expect(tryRetainBotScreen(orphan)).resolves.toBeNull()
    expect(host.retainProfile).not.toHaveBeenCalled()

    const release = vi.fn()
    routeMock.mockReturnValue({ connectionId: 'conn-b', profile: 'ops' })
    vi.mocked(host.retainProfile).mockResolvedValueOnce(release)

    await expect(tryRetainBotScreen(bot)).resolves.toBe(release)
    expect(host.retainProfile).toHaveBeenCalledWith(
      expect.objectContaining({ connectionId: 'conn-b', profile: 'ops', targetProfile: 'ops' })
    )
  })
})

describe('displayRequest', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    routeMock.mockReturnValue(null)
  })

  it('rejects instead of throwing synchronously for a row whose connection was removed', async () => {
    routeMock.mockReturnValue(null)

    await expect(displayRequest(orphan, 'display.status')).rejects.toThrow(/no connection owner/)
    expect(host.requestProfile).not.toHaveBeenCalled()
  })

  it('scopes display.status to the bot backend profile instead of the launch display', async () => {
    routeMock.mockReturnValue({ connectionId: 'conn-b', profile: 'home-ops' })
    vi.mocked(host.requestProfile).mockResolvedValue({})

    await displayRequest({ name: 'home-ops' } as RosterRow, 'display.status')

    expect(host.requestProfile).toHaveBeenCalledWith(
      expect.objectContaining({ connectionId: 'conn-b', profile: 'home-ops' }),
      'display.status',
      { profile: 'home-ops' }
    )
  })

  it('keeps caller params alongside the injected profile', async () => {
    routeMock.mockReturnValue({ connectionId: 'conn-b', profile: 'home-ops' })
    vi.mocked(host.requestProfile).mockResolvedValue({})

    await displayRequest({ name: 'home-ops' } as RosterRow, 'display.observe', { viewer_id: 'v1' })

    expect(host.requestProfile).toHaveBeenCalledWith(
      expect.objectContaining({ connectionId: 'conn-b', profile: 'home-ops' }),
      'display.observe',
      { viewer_id: 'v1', profile: 'home-ops' }
    )
  })
})

describe('resolveScreenWsUrl', () => {
  it('uses the route target profile for an aliased bot screen', async () => {
    routeMock.mockReturnValue({ connectionId: 'conn-a', profile: 'launch', targetProfile: 'home-ops' })
    vi.mocked(resolveSiblingWsUrl).mockResolvedValue('wss://gateway.example/api/display/ws')

    await expect(resolveScreenWsUrl(bot, 'ticket-123')).resolves.toBe(
      'wss://gateway.example/api/display/ws?display_ticket=ticket-123'
    )
    expect(resolveSiblingWsUrl).toHaveBeenCalledWith(
      { connectionId: 'conn-a', profile: 'home-ops' },
      '/api/display/ws',
      { stripGatewayCredential: true }
    )
  })
})

describe('isManagedBackend', () => {
  const servedByCloud = (value: boolean) => vi.mocked(host.servedByHermesCloud).mockReturnValue(value)

  it('a relayed Hermes Cloud connection is managed wherever it is viewed from', () => {
    const cloud = { name: 'ops', connectionId: 'cloud-a', connectionKind: 'cloud' } as RosterRow

    servedByCloud(false)
    expect(isManagedBackend(cloud)).toBe(true)
    servedByCloud(true)
    expect(isManagedBackend(cloud)).toBe(true)
  })

  it("the Webapp's own bots are managed when a Hermes Cloud agent serves the tab", () => {
    servedByCloud(true)

    expect(isManagedBackend({ name: 'ops', connectionId: 'local', connectionKind: 'local' } as RosterRow)).toBe(true)
    expect(isManagedBackend({ name: 'ops' } as RosterRow)).toBe(true)
  })

  it('a self-managed remote or SSH bot relayed through a Cloud-served Webapp stays self-managed', () => {
    servedByCloud(true)

    expect(isManagedBackend({ name: 'ops', connectionId: 'host-a', connectionKind: 'remote' } as RosterRow)).toBe(false)
    expect(isManagedBackend({ name: 'ops', connectionId: 'box', connectionKind: 'ssh' } as RosterRow)).toBe(false)
    expect(isManagedBackend({ name: 'ops', connectionId: 'host-a' } as RosterRow)).toBe(false)
  })

  it('local bots are self-managed off Hermes Cloud (native Desktop, self-hosted Webapp)', () => {
    servedByCloud(false)

    expect(isManagedBackend({ name: 'ops', connectionId: 'local', connectionKind: 'local' } as RosterRow)).toBe(false)
    expect(isManagedBackend({ name: 'ops' } as RosterRow)).toBe(false)
  })
})
