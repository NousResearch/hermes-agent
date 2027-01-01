// @vitest-environment jsdom
import type * as HermesSdk from '@hermes/plugin-sdk'
import { host } from '@hermes/plugin-sdk'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type { HermesApiRequest } from '@/global'
import { createBrowserConnectionBridge } from '@/lib/browser-connection'
import { createBrowserSavedConnections } from '@/lib/browser-saved-connections'
import { browserApi } from '@/lib/browser-transport'

import { $botMeta, botFriendlyNames, mergeMultiSourceRoster, saveBotMeta } from './data'
import { displayName, heldOrRowTitle } from './labels'
import { mergeServerMeta } from './profile-ops'
import { hydrateRemoteRoster, rosterWatermarks } from './remote-roster'
import type { RosterRow } from './types'
import { $botSections, adoptBotSectionsFromMeta } from './user-sections'

vi.mock('@hermes/plugin-sdk', async importOriginal => {
  const sdk = await importOriginal<typeof HermesSdk>()

  return {
    ...sdk,
    host: {
      ...sdk.host,
      requestProfile: vi.fn()
    }
  }
})

const noop = () => {}

const remoteRow = (overrides: Partial<RosterRow> = {}): RosterRow => ({
  connectionId: 'lab',
  connectionKind: 'remote',
  connectionLabel: 'Lab Box',
  handle: 'ops',
  name: 'ops',
  remoteSource: true,
  route: { connectionId: 'lab', mode: 'remote', profile: 'ops', targetProfile: 'ops' },
  sourceReachable: true,
  sourceScoped: true,
  targetProfile: 'ops',
  ...overrides
})

afterEach(() => {
  $botMeta.set({})
  $botSections.set([])
  rosterWatermarks.clear()
  vi.clearAllMocks()
})

describe('older metadata does not restore cleared Bot Mode state', () => {
  const OLD = { pinned: true, sectionId: 'a', sectionName: 'Alpha', title: 'Old' }
  const PHOTO = 'data:image/png;base64,local-photo'

  const listProfiles = (profile: Record<string, unknown>) =>
    vi
      .mocked(host.requestProfile)
      .mockImplementation(async (_route, method) =>
        method === 'profiles.list'
          ? ({ profiles: [{ name: 'ops', ...profile }] } as never)
          : ({ sessions: [] } as never)
      )

  it('drops the title, pin and section of a record its backend deleted, and keeps the local image', async () => {
    // A deleted record leaves its revision behind and sends no `ui_meta` at all.
    listProfiles({ display_name: 'Operator', ui_meta_revisions: { 'hermes-bots': 5 } })
    $botMeta.set({ 'lab::ops': { ...OLD, image: PHOTO } })

    const [hydrated] = await hydrateRemoteRoster([remoteRow({ title: 'Old', ui_meta: { 'hermes-bots': OLD } })], noop)

    expect(hydrated?.ui_meta).toEqual({})
    expect(hydrated?.title).toBe('')

    mergeServerMeta([hydrated!], Date.now())

    const record = $botMeta.get()['lab::ops']

    expect(record).toMatchObject({ image: PHOTO, localClearedTitle: 'Old' })
    expect(record?.pinned).toBeUndefined()
    expect(record?.sectionId).toBeUndefined()
    expect(record?.sectionName).toBeUndefined()
    expect(displayName(hydrated!, record)).toBe('Operator')
  })

  it('keeps what an older gateway cannot report: it sends neither `ui_meta` nor revisions', async () => {
    listProfiles({})
    $botMeta.set({ 'lab::ops': { ...OLD } })

    const inventory = remoteRow({ title: 'Old', ui_meta: { 'hermes-bots': OLD } })
    const [hydrated] = await hydrateRemoteRoster([inventory], noop)

    expect(hydrated?.ui_meta).toEqual(inventory.ui_meta)

    mergeServerMeta([hydrated!], Date.now())

    expect($botMeta.get()['lab::ops']).toEqual(OLD)
  })

  // A sleeping or signed-out Cloud machine stays listed with the agents it last answered with.
  const asleep = remoteRow({ sourceError: 'connect-on-demand', title: 'Old', ui_meta: { 'hermes-bots': OLD } })

  it('does not let a sleeping machine’s last answer undo a newer unpin or rename', () => {
    $botMeta.set({ 'lab::ops': { pinned: false, title: 'Renamed' } })

    mergeServerMeta([asleep], Date.now() + 1000)

    expect($botMeta.get()['lab::ops']).toEqual({ pinned: false, title: 'Renamed' })
    expect(displayName(asleep, $botMeta.get()['lab::ops'])).toBe('Renamed')
    expect(heldOrRowTitle(asleep, $botMeta.get()['lab::ops'])).toBe('Renamed')
    expect(botFriendlyNames(asleep).filter(Boolean)).toEqual(['Renamed'])
  })

  it.each([{ pinned: true }, { sectionId: 'alpha' }, { color: '#abc' }])(
    'keeps a sleeping agent’s title after an unrelated edit %o',
    patch => {
      $botMeta.set({ 'lab::ops': patch })
      const record = $botMeta.get()['lab::ops']
      expect(displayName(asleep, record)).toBe('Old')
      expect(heldOrRowTitle(asleep, record)).toBe('Old')
      expect(botFriendlyNames(asleep)).toContain('Old')
    }
  )

  it('applies a deletion once, even if a later pin and section change fail to sync', async () => {
    const deleted = (revision: number) => remoteRow({ ui_meta_revisions: { 'hermes-bots': revision } })
    const bot = deleted(5)
    $botMeta.set({ 'lab::ops': OLD })
    mergeServerMeta([bot])
    const writes: unknown[] = []
    vi.mocked(host.requestProfile).mockImplementation(async (_route, method, params) => {
      if (method === 'profiles.list') {
        return { profiles: [bot] } as never
      }
      writes.push(params)
      return { applied: { ui_meta: false } } as never
    })
    const change = { pinned: true, sectionId: 'b', sectionName: 'Beta' }
    const result = await saveBotMeta(bot, change)
    expect(result.serverOutcome).toBe('failed')
    expect(writes).toHaveLength(1)
    expect(JSON.stringify(writes)).not.toContain('localDeletionRevision')
    mergeServerMeta([bot])
    expect($botMeta.get()['lab::ops']).toMatchObject(change)
    mergeServerMeta([deleted(7)])
    expect($botMeta.get()['lab::ops']?.pinned).toBeUndefined()
    expect($botMeta.get()['lab::ops']?.sectionId).toBeUndefined()
  })

  it('keeps a title cleared here cleared while the machine sleeps', () => {
    $botMeta.set({ 'lab::ops': { pinned: false, title: 'Old' } })
    mergeServerMeta([remoteRow({ ui_meta: { 'hermes-bots': { pinned: false } } })])

    mergeServerMeta([asleep], Date.now() + 1000)

    const record = $botMeta.get()['lab::ops']

    expect(record).toEqual({ pinned: false, localClearedTitle: 'Old' })
    expect(displayName(asleep, record)).toBe('Ops')
    expect(heldOrRowTitle(asleep, record)).toBe('')
    expect(botFriendlyNames(asleep).filter(Boolean)).toEqual([])
  })

  it.each([{}, { title: 'Old' }])('shows a new title after a remote read with no title %o', prior => {
    $botMeta.set({ 'lab::ops': { ...prior, pinned: true } })
    mergeServerMeta([remoteRow({ ui_meta: { 'hermes-bots': { pinned: true, title: '' } } })])
    const record = $botMeta.get()['lab::ops']
    expect(record?.title).toBeUndefined()
    const newer = remoteRow({ sourceError: 'connect-on-demand', title: 'New' })
    expect(displayName(newer, record)).toBe('New')
    expect(heldOrRowTitle(newer, record)).toBe('New')
    expect(botFriendlyNames(newer)).toContain('New')
  })

  it('still shows a sleeping machine’s last known name when nothing newer is held here', () => {
    expect(displayName(asleep, undefined)).toBe('Old')
    expect(heldOrRowTitle(asleep, undefined)).toBe('Old')
    expect(botFriendlyNames(asleep).filter(Boolean)).toEqual(['Old', 'Old'])
  })

  it('keeps a cached image when another machine’s inventory cannot say whether an avatar exists', () => {
    // `/api/profiles` carries `ui_meta` but no `has_avatar`, so a thin row's silence is no answer.
    $botMeta.set({ 'lab::ops': { image: PHOTO } })

    mergeServerMeta([remoteRow({ ui_meta: { 'hermes-bots': { imageKind: 'shape', shape: 'orb:3' } } })], Date.now())

    expect($botMeta.get()['lab::ops']?.image).toBe(PHOTO)

    mergeServerMeta(
      [remoteRow({ has_avatar: false, ui_meta: { 'hermes-bots': { imageKind: 'shape', shape: 'orb:4' } } })],
      Date.now()
    )

    expect($botMeta.get()['lab::ops']?.image).toBeUndefined()
  })
})

describe('hydrateRemoteRoster metadata sync', () => {
  it('merges ui_meta, revisions, description, avatar flag, and display_name from profiles.list without switching connections', async () => {
    vi.mocked(host.requestProfile).mockImplementation(async (_route, method) => {
      if (method === 'profiles.list') {
        return {
          profiles: [
            {
              description: '  Monitors deployments  ',
              display_name: '  Ops Specialist  ',
              display_name_from_machine: false,
              has_avatar: true,
              name: 'ops',
              ui_meta: {
                'hermes-bots': {
                  pinned: true,
                  sectionId: 'sec-ops',
                  sectionName: 'Operations',
                  title: 'Ops Lead'
                }
              },
              ui_meta_revisions: { 'hermes-bots': 4 }
            }
          ]
        } as never
      }

      return { sessions: [] } as never
    })

    const initial = remoteRow({ description: 'Stale', has_avatar: false, title: 'Old Title' })
    const [hydrated] = await hydrateRemoteRoster([initial], noop)

    expect(hydrated?.name).toBe('ops')
    expect(hydrated?.connectionId).toBe('lab')
    expect(hydrated?.route).toEqual(initial.route)
    expect(hydrated?.description).toBe('Monitors deployments')
    expect(hydrated?.display_name).toBe('Ops Specialist')
    expect(hydrated?.display_name_from_machine).toBe(false)
    expect(hydrated?.has_avatar).toBe(true)
    expect(hydrated?.title).toBe('Ops Lead')
    expect(hydrated?.ui_meta).toEqual({
      'hermes-bots': {
        pinned: true,
        sectionId: 'sec-ops',
        sectionName: 'Operations',
        title: 'Ops Lead'
      }
    })
    expect(hydrated?.ui_meta_revisions).toEqual({ 'hermes-bots': 4 })

    mergeServerMeta([hydrated!], Date.now())
    adoptBotSectionsFromMeta([hydrated!], $botMeta.get())

    expect($botMeta.get()['lab::ops']).toMatchObject({
      pinned: true,
      sectionId: 'sec-ops',
      sectionName: 'Operations',
      title: 'Ops Lead'
    })
    expect($botSections.get()).toEqual([{ id: 'sec-ops', name: 'Operations' }])
  })

  it('drops machine-synthesized display names and clears stale titles when profiles.list clears them', async () => {
    vi.mocked(host.requestProfile).mockImplementation(async (_route, method) => {
      if (method === 'profiles.list') {
        return {
          profiles: [
            {
              display_name: 'Lab Box',
              display_name_from_machine: true,
              name: 'default',
              ui_meta: {},
              ui_meta_revisions: {}
            }
          ]
        } as never
      }

      return { sessions: [] } as never
    })

    const initial = remoteRow({
      display_name: 'Old Display',
      handle: 'default',
      name: 'default',
      route: { connectionId: 'lab', mode: 'remote', profile: 'default', targetProfile: 'default' },
      targetProfile: 'default',
      title: 'Old Title'
    })
    const [hydrated] = await hydrateRemoteRoster([initial], noop)

    expect(hydrated?.display_name).toBeUndefined()
    expect(hydrated?.display_name_from_machine).toBe(true)
    expect(hydrated?.title).toBe('')
    expect(hydrated?.ui_meta).toEqual({})
    expect(hydrated?.ui_meta_revisions).toEqual({})
  })

  it('preserves existing union metadata when an older remote peer omits metadata fields', async () => {
    vi.mocked(host.requestProfile).mockImplementation(async (_route, method) => {
      if (method === 'profiles.list') {
        return {
          profiles: [{ canonical_session: null, name: 'ops' }]
        } as never
      }

      return { sessions: [] } as never
    })

    const initial = remoteRow({
      description: 'From union',
      display_name: 'Ops',
      has_avatar: true,
      title: 'Ops Lead',
      ui_meta: { 'hermes-bots': { pinned: true, title: 'Ops Lead' } }
    })
    const [hydrated] = await hydrateRemoteRoster([initial], noop)

    expect(hydrated?.description).toBe('From union')
    expect(hydrated?.display_name).toBe('Ops')
    expect(hydrated?.has_avatar).toBe(true)
    expect(hydrated?.title).toBe('Ops Lead')
    expect(hydrated?.ui_meta).toEqual({ 'hermes-bots': { pinned: true, title: 'Ops Lead' } })
  })

  it('propagates Webapp relayed /api/profiles metadata into Bot Mode sections and pins on cold load', async () => {
    const responses: Record<string, unknown> = {
      '/api/gateway-connections': {
        connections: [{ id: 'lab', kind: 'remote', label: 'Lab Box' }],
        primary: 'local'
      },
      '/api/profiles': { profiles: [{ name: 'default' }] },
      '/api/relay/lab/api/profiles': {
        profiles: [
          {
            bot_title: 'Ops Lead',
            description: 'Tracks incidents',
            display_name: 'Ops Specialist',
            display_name_from_machine: false,
            has_avatar: true,
            name: 'ops',
            ui_meta: {
              'hermes-bots': {
                pinned: true,
                sectionId: 'sec-ops',
                sectionName: 'Operations',
                title: 'Ops Lead'
              }
            }
          }
        ]
      }
    }
    const bootstrap = { authRequired: true, basePath: '', privateSession: false, token: '' }
    const api = <T>(request: HermesApiRequest) => browserApi<T>(bootstrap, request)
    const fetchSpy = vi.spyOn(window, 'fetch').mockImplementation(async input => {
      const url = new URL(input instanceof Request ? input.url : input, window.location.origin)

      return Response.json(responses[url.pathname] ?? {})
    })

    try {
      const relays = createBrowserSavedConnections({ api, bootstrap })
      const bridge = createBrowserConnectionBridge({ api, bootstrap, relays })
      const union = await bridge.getAgentRoster!()
      const merged = mergeMultiSourceRoster({ profiles: [{ name: 'default' }] }, union, 'local', [])
      const profiles = merged.profiles ?? []
      const remote = profiles.find(row => row.connectionId === 'lab' && row.name === 'ops')

      expect(remote?.description).toBe('Tracks incidents')
      expect(remote?.has_avatar).toBe(true)
      expect(remote?.ui_meta).toEqual({
        'hermes-bots': {
          pinned: true,
          sectionId: 'sec-ops',
          sectionName: 'Operations',
          title: 'Ops Lead'
        }
      })

      mergeServerMeta(profiles, Date.now())
      adoptBotSectionsFromMeta(profiles, $botMeta.get())

      expect($botMeta.get()['lab::ops']).toMatchObject({
        pinned: true,
        sectionId: 'sec-ops',
        sectionName: 'Operations',
        title: 'Ops Lead'
      })
      expect($botSections.get()).toEqual([{ id: 'sec-ops', name: 'Operations' }])
    } finally {
      fetchSpy.mockRestore()
    }
  })
})
