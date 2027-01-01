// @vitest-environment jsdom
import type * as HermesSdk from '@hermes/plugin-sdk'
import { host } from '@hermes/plugin-sdk'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type { HermesApiRequest } from '@/global'
import { createBrowserConnectionBridge } from '@/lib/browser-connection'
import { createBrowserSavedConnections } from '@/lib/browser-saved-connections'
import { browserApi } from '@/lib/browser-transport'

import { $botMeta, mergeMultiSourceRoster } from './data'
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
