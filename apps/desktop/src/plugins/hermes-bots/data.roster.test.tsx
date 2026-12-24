/**
 * The multi-source roster merge, driven through the real `useRoster` query.
 *
 * The union agent roster (`host.agents`) enumerates EVERY registered
 * connection — including the gateway that just answered `profiles.list`. The
 * merge exists to fold the active source's agents into the rich rows it
 * already has, and to append only the genuinely-other sources. Getting that
 * classification wrong is the whole bug family this suite pins:
 *
 *  - #88344 — a remote-primary desktop listed every bot twice, because the
 *    active gateway's own agents were appended as phantom rows;
 *  - the live-id override — after the user activates a non-primary source,
 *    `profiles.list` answers from THAT source, so classifying against the
 *    registry primary duplicated the active source's agents all over again;
 *  - #88828 + #88697 composed — a primary registered under two addresses
 *    collapses to one union row carrying the PRIMARY's connection id, and the
 *    boot descriptor now reports that same id, so those rows must annotate;
 *  - connect-on-demand — SSH sources drop off the union the moment their
 *    tunnel is not the live gateway, so clicking the local agent emptied Bot
 *    Mode until previously-painted rows were carried forward.
 */

import { queryClient } from '@hermes/plugin-sdk'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, renderHook, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import {
  $botMeta,
  $lastRoster,
  annotateBotSource,
  botMentionTag,
  botSourceStatus,
  cachedUnionRoster,
  primeRoster,
  ROSTER_KEY,
  useRoster
} from './data'
import { readPolledChat } from './remote-roster'
import type { RosterRow } from './types'

const { hostMock } = vi.hoisted(() => ({
  hostMock: {
    agents: vi.fn(),
    profileRoutes: undefined as unknown,
    request: vi.fn(),
    requestProfile: vi.fn(),
    state: {
      connectionId: { get: vi.fn(() => 'local') },
      gatewayProfile: { get: vi.fn(() => 'default') },
      profile: { get: vi.fn(() => 'default') }
    }
  }
}))

vi.mock('@hermes/plugin-sdk', async () => {
  const { atom } = await import('nanostores')
  const { QueryClient: Client, useQuery } = await import('@tanstack/react-query')

  return {
    atom,
    host: hostMock,
    queryClient: new Client({ defaultOptions: { queries: { retry: false } } }),
    useQuery,
    useValue: (store: { get: () => unknown }) => store.get()
  }
})

interface UnionAgent {
  connectionId: string
  connectionKind: string
  connectionLabel?: string
  handle: string
  targetProfile?: string
  profileMetadata?: { description?: string; display_name?: string; title?: string }
  profile: string
  reachable?: boolean
}

interface Union {
  agents: UnionAgent[]
  primaryConnectionId?: string
  sources?: Array<{ connectionId: string; error?: string; installId?: string; kind: string; reachable?: boolean }>
}

/** Gateway rows carry a session id on `last_session` that the plugin's
 *  `SessionPreview` type deliberately does not model; the merge must carry it
 *  through untouched, so the fixtures keep it. */
interface RowFixture extends Omit<Partial<RosterRow>, 'last_session'> {
  last_session?: { id?: string; last_active?: number; preview?: string }
}

/** Run the real roster query once and hand back the merged rows. */
async function mergedRoster(
  local: { profiles: RowFixture[] },
  union: Union | null,
  liveConnectionId: null | string = 'local'
): Promise<RowFixture[]> {
  hostMock.state.connectionId.get.mockReturnValue(liveConnectionId as string)
  hostMock.request.mockResolvedValue(local)

  if (union) {
    hostMock.agents.mockResolvedValue(union)
  } else {
    hostMock.agents.mockRejectedValue(new Error('no union roster on this build'))
  }

  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })

  const wrapper = ({ children }: { children: ReactNode }) => (
    <QueryClientProvider client={client}>{children}</QueryClientProvider>
  )

  const { result } = renderHook(() => useRoster(), { wrapper })

  await waitFor(() => expect(result.current.isSuccess && !result.current.isFetching).toBe(true))

  return (result.current.data?.profiles ?? []) as RowFixture[]
}

const identities = (rows: RowFixture[]) => rows.map(row => `${row.connectionId}:${row.name}`)

beforeEach(() => {
  vi.clearAllMocks()
  hostMock.requestProfile.mockReset()
  hostMock.state.profile.get.mockReturnValue('default')
  hostMock.state.gatewayProfile.get.mockReturnValue('default')
  $lastRoster.set([])
})

afterEach(() => {
  $lastRoster.set([])
})

describe('no union roster', () => {
  it('leaves the local list exactly as it was', async () => {
    const rows = await mergedRoster(
      { profiles: [{ last_session: { id: 's1', last_active: 1 }, name: 'default' }] },
      null
    )

    expect(rows).toHaveLength(1)
    expect(rows[0].name).toBe('default')
    expect(rows[0].last_session?.id).toBe('s1')
  })

  it('appends nothing when the union is empty', async () => {
    const rows = await mergedRoster(
      { profiles: [{ last_session: { id: 's1', last_active: 1 }, name: 'default' }] },
      { agents: [] }
    )

    expect(identities(rows)).toEqual(['undefined:default'])
  })
})

describe('the active source annotates; other sources append', () => {
  it.each([
    ['working', 'working'], ['waiting', 'needs-input'], ['idle', undefined]
  ])('tracks the logical Bot Chat owner after reset: %s', async (status, expected) => {
    const canonical_session = { id: 'root', resolved_id: 'successor', message_count: 2 }
    hostMock.requestProfile.mockImplementation(async (_route, method) => method === 'profiles.list'
      ? { profiles: [{ name: 'lab', canonical_session }] }
      : { sessions: [{ session_key: 'root', status }] })
    const rows = await mergedRoster(
      { profiles: [{ name: 'local' }] },
      {
        agents: [{ connectionId: 'peer', connectionKind: 'remote', profile: 'lab', handle: 'lab' }],
        sources: [{ connectionId: 'peer', kind: 'remote', reachable: true }]
      }
    )
    const row = rows.find(bot => bot.name === 'lab')
    expect(row?.canonical_session).toEqual(canonical_session)
    expect(row?.remoteTurn).toBe(expected)
  })

  it.each([['working', 'working'], ['waiting', 'needs-input']])(
    'does not reconcile an idle root while its successor is %s', async (status, expected) => {
      const route = { connectionId: 'peer', mode: 'remote' as const, profile: 'lab', targetProfile: 'lab' }
      const chat = { id: 'root', resolved_id: 'successor', message_count: 2 }
      hostMock.requestProfile.mockResolvedValueOnce({ sessions: [
        { session_key: 'root', status: 'idle' }, { session_key: 'successor', status }
      ] })
      const result = await readPolledChat({ name: 'lab', route }, route, chat, true)
      expect(result).toEqual({ canonical_session: chat, remoteTurn: expected })
      expect(hostMock.requestProfile).toHaveBeenCalledTimes(1)
    }
  )

  it('reads one roster per ready gateway and matches Bot Chats by owner and backend profile', async () => {
    const peer = { connectionId: 'studio', connectionKind: 'ssh', profile: 'research', handle: 'studio-research' }
    const canonical = { id: 'root', resolved_id: 'tip', last_active: 10 }
    const side = { id: 'side', last_active: 30 }
    const worker = { id: 'worker', last_active: 40 }
    hostMock.requestProfile.mockImplementation(async (route: { connectionId: string }, method: string) => {
      if (route.connectionId !== 'studio') {
        throw new Error('offline')
      }

      return method === 'profiles.list'
        ? {
            profiles: [
              { name: 'research', canonical_session: null, last_session: side },
              { name: 'lab', canonical_session: canonical, last_session: side, worker_session: worker },
              { name: 'older', last_session: side }
            ]
          }
        : {
            sessions: [
              { session_key: 'side', status: 'waiting' },
              { session_key: 'tip', status: 'working' }
            ]
          }
    })
    const rows = await mergedRoster(
      { profiles: [{ name: 'research', canonical_session: { id: 'local-chat' } }] },
      {
        agents: [
          { ...peer, connectionId: 'local', connectionKind: 'local' },
          { ...peer, targetProfile: 'lab' },
          { ...peer, profile: 'empty', targetProfile: 'research', handle: 'empty' },
          { ...peer, profile: 'older', handle: 'older' },
          { ...peer, connectionId: 'asleep' },
          { ...peer, connectionId: 'down' },
          { ...peer, connectionId: 'unserved', reachable: false }
        ],
        sources: [
          { connectionId: 'studio', kind: 'ssh', reachable: true },
          { connectionId: 'asleep', kind: 'ssh', reachable: true, error: 'connect-on-demand' },
          { connectionId: 'down', kind: 'ssh', reachable: false },
          { connectionId: 'unserved', kind: 'remote', reachable: true }
        ]
      }
    )

    expect(rows.find(row => row.connectionId === 'local')?.canonical_session?.id).toBe('local-chat')
    expect(rows.find(row => row.handle === 'studio-research' && row.connectionId === 'studio')).toMatchObject({
      name: 'research',
      canonical_session: canonical,
      last_session: side,
      worker_session: worker,
      remoteTurn: 'working'
    })
    expect(rows.find(row => row.name === 'empty')?.canonical_session).toBeNull()
    expect(rows.find(row => row.name === 'older')?.canonical_session).toBeUndefined()
    expect(hostMock.requestProfile.mock.calls.filter(([, method]) => method === 'profiles.list')).toHaveLength(1)
    expect(
      hostMock.requestProfile.mock.calls
        .filter(([, method]) => method === 'session.active_list')
        .map(([, , params]) => params)
    ).toEqual([{ profile: 'lab' }])
    expect(hostMock.requestProfile.mock.calls.every(([route]) => route.connectionId === 'studio')).toBe(true)
  })

  it.each([undefined, { sessions: [{ id: 'old' }] }, { sessions: [{ session_key: 'old', status: 'future' }] }])(
    'does not infer a finished turn if the owning gateway lacks live status: %j',
    async live => {
      hostMock.requestProfile
        .mockResolvedValueOnce({ profiles: [{ name: 'lab', canonical_session: { id: 'old' } }] })
        .mockImplementationOnce(async () => {
          if (!live) {
            throw new Error('method not found')
          }
          return live
        })
      const rows = await mergedRoster(
        { profiles: [{ name: 'local' }] },
        {
          agents: [{ connectionId: 'old', connectionKind: 'remote', profile: 'lab', handle: 'lab' }],
          sources: [{ connectionId: 'old', kind: 'remote', reachable: true }]
        }
      )
      expect(rows.find(row => row.name === 'lab')).toMatchObject({
        canonical_session: { id: 'old' },
        remoteTurn: 'unknown'
      })
    }
  )

  it('keeps rich fields on the annotated row and tags the rest by source', async () => {
    const rows = await mergedRoster(
      { profiles: [{ last_session: { id: 's1', last_active: 1 }, name: 'research' }] },
      {
        agents: [
          {
            connectionId: 'local',
            connectionKind: 'local',
            connectionLabel: 'This device',
            handle: 'research-this-device',
            profile: 'research'
          },
          {
            connectionId: 'homelab',
            connectionKind: 'remote',
            connectionLabel: 'Homelab',
            handle: 'research-homelab',
            profile: 'research'
          },
          {
            connectionId: 'homelab',
            connectionKind: 'remote',
            connectionLabel: 'Homelab',
            handle: 'coder',
            profile: 'coder'
          }
        ]
      }
    )

    expect(rows).toHaveLength(3)

    const annotated = rows.find(row => row.name === 'research' && !row.remoteSource)!

    expect(annotated.last_session?.id).toBe('s1')
    expect(annotated.handle).toBe('research-this-device')
    expect(annotated.sourceScoped).toBe(true)
    expect(annotated.remoteSource).toBeUndefined()

    expect(rows.find(row => row.name === 'research' && row.remoteSource)).toMatchObject({
      connectionId: 'homelab',
      connectionLabel: 'Homelab',
      handle: 'research-homelab'
    })
    expect(rows.find(row => row.name === 'coder')).toMatchObject({ handle: 'coder', remoteSource: true })
  })

  it('never invents a thin row for an active-source profile profiles.list did not return', async () => {
    // An older backend mid-refresh: skip rather than paint a bot that has no
    // rich row behind it.
    const rows = await mergedRoster(
      { profiles: [{ name: 'default' }] },
      {
        agents: [
          {
            connectionId: 'local',
            connectionKind: 'local',
            connectionLabel: 'This device',
            handle: 'ghost',
            profile: 'ghost'
          }
        ]
      }
    )

    expect(rows.map(row => row.name)).toEqual(['default'])
  })

  it('renders duplicate source and local identities once', async () => {
    const rows = await mergedRoster(
      {
        profiles: [
          { last_session: { id: 'newest', last_active: 2 }, name: 'default' },
          { last_session: { id: 'stale', last_active: 1 }, name: 'default' }
        ]
      },
      {
        agents: [
          { connectionId: 'local', connectionKind: 'local', handle: 'default-this-device', profile: 'default' },
          { connectionId: 'local', connectionKind: 'local', handle: 'default-this-device', profile: 'default' },
          {
            connectionId: 'homelab',
            connectionKind: 'remote',
            connectionLabel: 'Homelab',
            handle: 'default-homelab',
            profile: 'default'
          },
          {
            connectionId: 'homelab',
            connectionKind: 'remote',
            connectionLabel: 'Homelab',
            handle: 'default-homelab',
            profile: 'default'
          }
        ]
      }
    )

    expect(rows).toHaveLength(2)
    expect(rows[0].last_session?.id).toBe('newest')
    expect(rows[0].handle).toBe('default-this-device')
    expect(rows[1].connectionId).toBe('homelab')
  })

  it('follows the ACTIVE remote source, so the local twin is the appended one', async () => {
    const rows = await mergedRoster(
      { profiles: [{ last_session: { id: 'remote-session', last_active: 1 }, name: 'default' }] },
      {
        agents: [
          {
            connectionId: 'local',
            connectionKind: 'local',
            connectionLabel: 'This device',
            handle: 'default-this-device',
            profile: 'default'
          },
          {
            connectionId: 'work',
            connectionKind: 'remote',
            connectionLabel: 'Work',
            handle: 'default-work',
            profile: 'default'
          }
        ]
      },
      'work'
    )

    const active = rows.find(row => row.connectionId === 'work')!

    expect(active.remoteSource).toBeUndefined()
    expect(active.sourceScoped).toBe(true)
    expect(active.last_session?.id).toBe('remote-session')
    expect(rows.find(row => row.connectionId === 'local')).toMatchObject({
      remoteSource: true,
      sourceScoped: true
    })
  })

  it('annotates every active-gateway agent instead of duplicating them (#88344)', async () => {
    const primary = '10-244-108-128-9119'

    const rows = await mergedRoster(
      {
        profiles: [
          { last_session: { id: 's-default', last_active: 1 }, name: 'default' },
          { last_session: { id: 's-dev', last_active: 1 }, name: 'dev' }
        ]
      },
      {
        agents: [
          // The ACTIVE remote gateway itself — same identities as the rich
          // rows, so it must annotate in place.
          {
            connectionId: primary,
            connectionKind: 'remote',
            connectionLabel: '10.244.108.128:9119',
            handle: `default-${primary}`,
            profile: 'default'
          },
          {
            connectionId: primary,
            connectionKind: 'remote',
            connectionLabel: '10.244.108.128:9119',
            handle: 'dev',
            profile: 'dev'
          },
          // A genuinely separate source with a same-named profile keeps its row.
          {
            connectionId: 'local',
            connectionKind: 'local',
            connectionLabel: 'This device',
            handle: 'default-this-device',
            profile: 'default'
          },
          {
            connectionId: 'local',
            connectionKind: 'local',
            connectionLabel: 'This device',
            handle: 'agent-mentor',
            profile: 'agent-mentor'
          }
        ],
        primaryConnectionId: primary
      },
      primary
    )

    // 2 annotated rows + 2 other-source rows = 4, NOT 6.
    expect(rows).toHaveLength(4)
    expect(rows.filter(row => row.remoteSource)).toHaveLength(2)

    const annotated = rows.find(row => row.name === 'default' && !row.remoteSource)!

    expect(annotated.last_session?.id).toBe('s-default')
    expect(annotated.handle).toBe(`default-${primary}`)
    expect(rows.find(row => row.name === 'default' && row.remoteSource)).toMatchObject({
      connectionId: 'local',
      handle: 'default-this-device'
    })
  })

  it('annotates a collapsed backend when the live window uses its other registered address', async () => {
    // Native buildAgentRoster picks the registry primary for an installation,
    // even when this window is viewing it through another saved connection.
    const names = ['default', 'research']
    const canonical = { id: 'bot-chat', last_active: 7, preview: 'Keep this conversation' }

    const rows = await mergedRoster(
      { profiles: names.map(name => ({ name, canonical_session: canonical })) },
      {
        agents: [
          ...names.map(profile => ({ connectionId: 'spark-lan', connectionKind: 'remote', handle: profile, profile })),
          { connectionId: 'local', connectionKind: 'local', handle: 'default-this-device', profile: 'default' }
        ],
        primaryConnectionId: 'spark-lan',
        sources: [
          { connectionId: 'spark-lan', installId: 'spark-install', kind: 'remote', reachable: true },
          { connectionId: 'spark-tailnet', installId: 'spark-install', kind: 'remote', reachable: true },
          { connectionId: 'local', installId: 'separate-install', kind: 'local', reachable: true }
        ]
      },
      'spark-tailnet'
    )

    expect(identities(rows)).toEqual(['spark-lan:default', 'spark-lan:research', 'local:default'])
    expect(rows.filter(row => !row.remoteSource).map(row => row.canonical_session)).toEqual([canonical, canonical])
    expect(rows.find(row => row.connectionId === 'spark-lan')?.route).toMatchObject({
      connectionId: 'spark-lan', profile: 'default', targetProfile: 'default'
    })
    expect(rows.find(row => row.connectionId === 'local')).toMatchObject({ remoteSource: true, sourceScoped: true })
  })

  it('does not retain the old address of a profile now annotated under its canonical connection', async () => {
    $lastRoster.set([{ name: 'default', connectionId: 'spark-tailnet', remoteSource: true, sourceScoped: true }])

    const rows = await mergedRoster(
      { profiles: [{ name: 'default', canonical_session: { id: 'same-chat' } }] },
      {
        agents: [{ connectionId: 'spark-lan', connectionKind: 'remote', handle: 'hermes', profile: 'default' }],
        sources: [
          { connectionId: 'spark-lan', installId: 'spark-install', kind: 'remote', reachable: true },
          { connectionId: 'spark-tailnet', installId: 'spark-install', kind: 'remote', reachable: true }
        ]
      },
      'spark-tailnet'
    )

    expect(identities(rows)).toEqual(['spark-lan:default'])
    expect(rows[0].canonical_session?.id).toBe('same-chat')
  })

  it('keeps single-source behavior on a primary-local desktop', async () => {
    const rows = await mergedRoster(
      { profiles: [{ name: 'default' }, { name: 'dev' }] },
      {
        agents: [
          {
            connectionId: 'local',
            connectionKind: 'local',
            connectionLabel: 'This device',
            handle: 'default-this-device',
            profile: 'default'
          },
          {
            connectionId: 'local',
            connectionKind: 'local',
            connectionLabel: 'This device',
            handle: 'dev',
            profile: 'dev'
          }
        ],
        primaryConnectionId: 'local'
      }
    )

    expect(rows).toHaveLength(2)
    expect(rows.filter(row => row.remoteSource)).toHaveLength(0)
    expect(rows[0].handle).toBe('default-this-device')
  })

  it('lets the live id beat primaryConnectionId', async () => {
    const rows = await mergedRoster(
      { profiles: [{ last_session: { id: 's1', last_active: 1 }, name: 'default' }] },
      {
        agents: [
          {
            connectionId: 'local',
            connectionKind: 'local',
            connectionLabel: 'This device',
            handle: 'default-this-device',
            profile: 'default'
          },
          {
            connectionId: 'vps',
            connectionKind: 'remote',
            connectionLabel: 'VPS',
            handle: 'default-vps',
            profile: 'default'
          }
        ],
        primaryConnectionId: 'local'
      },
      'vps'
    )

    expect(rows).toHaveLength(2)
    expect(rows.find(row => row.last_session)?.handle).toBe('default-vps')
    expect(rows.filter(row => row.remoteSource).map(row => row.connectionId)).toEqual(['local'])
  })

  it('composes the install_id collapse with the live id, with no re-append (#88828 + #88697)', async () => {
    const rows = await mergedRoster(
      {
        profiles: [
          { last_session: { id: 's-default', last_active: 1 }, name: 'default' },
          { last_session: { id: 's-dev', last_active: 1 }, name: 'dev' }
        ]
      },
      {
        agents: [
          // Post-#88828 union: the tailscale twin of the primary collapsed
          // into these rows — one per profile, keyed to the PRIMARY id.
          {
            connectionId: 'spark-lan',
            connectionKind: 'remote',
            connectionLabel: 'Spark',
            handle: 'default-spark',
            profile: 'default'
          },
          {
            connectionId: 'spark-lan',
            connectionKind: 'remote',
            connectionLabel: 'Spark',
            handle: 'dev',
            profile: 'dev'
          },
          // A real second backend survives the collapse as its own row.
          {
            connectionId: 'local',
            connectionKind: 'local',
            connectionLabel: 'This device',
            handle: 'default-this-device',
            profile: 'default'
          }
        ],
        primaryConnectionId: 'spark-lan'
      },
      'spark-lan'
    )

    // Pre-fix (live id null) this was 5: both primary rows re-appended.
    expect(rows).toHaveLength(3)
    expect(rows.filter(row => row.remoteSource).map(row => row.connectionId)).toEqual(['local'])
    expect(rows.find(row => row.name === 'default' && !row.remoteSource)).toMatchObject({
      connectionId: 'spark-lan',
      handle: 'default-spark'
    })
  })
})

describe('a null live id', () => {
  it('does not treat the registry primary as active on a local window', async () => {
    // Clicking the local agent leaves host.state.connectionId null while the
    // registry primary stays on Spark. That must not skip Spark's bots or
    // invent a second "This device" shadow of default.
    const rows = await mergedRoster(
      { profiles: [{ last_session: { id: 'this-chat', last_active: 1 }, name: 'default' }] },
      {
        agents: [
          {
            connectionId: 'local',
            connectionKind: 'local',
            connectionLabel: 'This device',
            handle: 'default-this-device',
            profile: 'default'
          },
          { connectionId: 'spark', connectionKind: 'ssh', connectionLabel: 'Spark', handle: 'bob', profile: 'bob' },
          { connectionId: 'spark', connectionKind: 'ssh', connectionLabel: 'Spark', handle: 'kai', profile: 'kai' },
          { connectionId: 'spark', connectionKind: 'ssh', connectionLabel: 'Spark', handle: 'rook', profile: 'rook' }
        ],
        primaryConnectionId: 'spark'
      },
      null
    )

    expect(rows.filter(row => row.name === 'default')).toHaveLength(1)
    expect(rows.find(row => row.name === 'default')?.last_session?.id).toBe('this-chat')
    expect(rows.filter(row => row.remoteSource && row.connectionId === 'local')).toHaveLength(0)
    expect(
      rows
        .filter(row => row.remoteSource)
        .map(row => row.name)
        .sort()
    ).toEqual(['bob', 'kai', 'rook'])
  })

  it('infers a matching remote primary when the local inventory does not match', async () => {
    // Legacy remote descriptors carry mode:'remote' but no connectionId, so
    // the host state reads null even though profiles.list is answering from
    // the registry primary.
    const rows = await mergedRoster(
      { profiles: [{ last_session: { id: 'noah-chat', last_active: 1 }, name: 'default' }] },
      {
        agents: [
          {
            connectionId: 'local',
            connectionKind: 'local',
            connectionLabel: 'This device',
            handle: 'archie',
            profile: 'archie'
          },
          {
            connectionId: 'noah',
            connectionKind: 'remote',
            connectionLabel: 'Noah',
            handle: 'default',
            profile: 'default'
          }
        ],
        primaryConnectionId: 'noah'
      },
      null
    )

    expect(rows).toHaveLength(2)

    const inferred = rows.find(row => row.name === 'default')!

    expect(inferred.connectionId).toBe('noah')
    expect(inferred.remoteSource).toBeUndefined()
    expect(rows.find(row => row.name === 'archie')).toMatchObject({ connectionId: 'local', remoteSource: true })
  })
})

describe('connect-on-demand sources', () => {
  const previouslyPainted = (connectionId: string) =>
    [
      { last_session: { id: 'this-chat', last_active: 1 }, name: 'default' },
      {
        connectionId,
        connectionKind: 'ssh',
        connectionLabel: 'Spark',
        handle: 'bob',
        name: 'bob',
        remoteSource: true,
        sourceScoped: true
      }
    ] as RosterRow[]

  const localOnlyUnion = (sources: Union['sources']): Union => ({
    agents: [
      {
        connectionId: 'local',
        connectionKind: 'local',
        connectionLabel: 'This device',
        handle: 'default',
        profile: 'default'
      }
    ],
    primaryConnectionId: 'local',
    sources
  })

  it('carries a previously painted remote row through an empty union', async () => {
    $lastRoster.set(previouslyPainted('spark'))

    const rows = await mergedRoster(
      { profiles: [{ last_session: { id: 'this-chat', last_active: 1 }, name: 'default' }] },
      localOnlyUnion([{ connectionId: 'spark', error: 'connect-on-demand', kind: 'ssh' }])
    )

    expect(rows.find(row => row.name === 'bob' && row.connectionId === 'spark')).toMatchObject({ remoteSource: true })
    expect(rows.filter(row => row.name === 'default')).toHaveLength(1)
  })

  it('does not resurrect a row whose connection was removed from the registry', async () => {
    $lastRoster.set(previouslyPainted('gone'))

    const rows = await mergedRoster(
      { profiles: [{ last_session: { id: 'this-chat', last_active: 1 }, name: 'default' }] },
      localOnlyUnion([{ connectionId: 'local', kind: 'local' }])
    )

    expect(rows.find(row => row.connectionId === 'gone')).toBeUndefined()
  })
})

describe('an aggregate roster failure keeps the last-known remote rows', () => {
  // Same shape the pane paints: one rich local row + one remote row already
  // carried into $lastRoster by a previous successful refresh.
  const previouslyPainted = (connectionId: string) =>
    [
      { last_session: { id: 'this-chat', last_active: 1 }, name: 'default' },
      {
        connectionId,
        connectionKind: 'ssh',
        connectionLabel: 'Spark',
        handle: 'bob',
        name: 'bob',
        remoteSource: true,
        sourceScoped: true
      }
    ] as RosterRow[]

  it('retains previously painted remote rows as unreachable when host.agents() rejects', async () => {
    // mergedRoster(local, null) rejects host.agents(): the union probe fails
    // (e.g. a registered WSL backend's localhost forwarding went down) while
    // the active source's profiles.list still answers (#98844).
    $lastRoster.set(previouslyPainted('spark'))

    const rows = await mergedRoster(
      { profiles: [{ last_session: { id: 'this-chat', last_active: 1 }, name: 'default' }] },
      null
    )

    expect(rows.find(row => row.name === 'bob' && row.connectionId === 'spark')).toMatchObject({
      remoteSource: true,
      sourceReachable: false
    })
    expect(rows.filter(row => row.name === 'default')).toHaveLength(1)
  })
})

describe('a stalled profiles.list cannot pin the spinner forever', () => {
  it('gives up after bounded retries and surfaces the error', async () => {
    // `retry: true` keeps React Query in isLoading until the first success, so
    // a stalled profiles.list (live state.db write lock, SSH flap) left the
    // Bots sidebar on a spinner with no error card. The 5s refetchInterval and
    // the gateway-open effect already recover drops.
    hostMock.state.connectionId.get.mockReturnValue('local')
    hostMock.request.mockRejectedValue(new Error('state.db is locked'))

    const client = new QueryClient({ defaultOptions: { queries: { retryDelay: 0 } } })

    const wrapper = ({ children }: { children: ReactNode }) => (
      <QueryClientProvider client={client}>{children}</QueryClientProvider>
    )

    const { result } = renderHook(() => useRoster(), { wrapper })

    await waitFor(() => expect(result.current.isError).toBe(true), { timeout: 5000 })

    expect(result.current.isLoading).toBe(false)
    expect(hostMock.request.mock.calls.length).toBeGreaterThan(1)
  })
})

describe('the roster only caches rows from the connection it is keyed under', () => {
  const routes = [
    { connectionId: 'local', mode: 'local', primary: true, profile: 'default', targetProfile: 'default' },
    { connectionId: 'vps', mode: 'remote', profile: 'default', targetProfile: 'default' }
  ]

  const vpsList = { profiles: [{ display_name: 'Agent A', name: 'default' }] }
  const localList = { profiles: [{ display_name: 'Agent B', name: 'default' }] }

  function renderRoster() {
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })

    const wrapper = ({ children }: { children: ReactNode }) => (
      <QueryClientProvider client={client}>{children}</QueryClientProvider>
    )

    return { client, result: renderHook(() => useRoster(), { wrapper }).result }
  }

  afterEach(() => {
    hostMock.profileRoutes = undefined
  })

  it('asks the keyed connection by route, not an ambient socket that sits on another machine', async () => {
    hostMock.state.connectionId.get.mockReturnValue('vps')
    hostMock.agents.mockRejectedValue(new Error('no union roster on this build'))
    hostMock.profileRoutes = vi.fn(async () => routes)
    hostMock.request.mockResolvedValue(localList)
    hostMock.requestProfile.mockImplementation(async (route: { connectionId: string }) =>
      route.connectionId === 'vps' ? vpsList : localList
    )

    const { result } = renderRoster()

    await waitFor(() => expect(result.current.data).toBeTruthy())
    expect(result.current.data?.profiles?.map(row => row.display_name)).toEqual(['Agent A'])
    expect(hostMock.request).not.toHaveBeenCalled()
  })

  it('never answers a fetch whose connection was switched away mid-flight', async () => {
    // Keyed to 'local' at render; the window switches to the VPS while the
    // fetch is underway, so whatever socket answers now is not 'local'.
    let published = 'local'
    hostMock.state.connectionId.get.mockImplementation(() => published)
    hostMock.agents.mockRejectedValue(new Error('no union roster on this build'))
    hostMock.profileRoutes = vi.fn(async () => {
      published = 'vps'

      return routes
    })
    hostMock.request.mockResolvedValue(vpsList)
    hostMock.requestProfile.mockResolvedValue(vpsList)

    const { client } = renderRoster()
    const localKey = [...ROSTER_KEY, 'local']

    // Consuming the query signal also lets an abandoned owner cancel its
    // read. Whether cancelled or refused, it cannot cache a VPS answer here.
    await waitFor(() => expect(client.getQueryState(localKey)?.fetchStatus).toBe('idle'), { timeout: 6000 })
    expect(client.getQueryData(localKey)).toBeUndefined()
    expect(hostMock.request).not.toHaveBeenCalled()
    expect(hostMock.requestProfile.mock.calls.every(([route]) => route.connectionId === 'vps')).toBe(true)
  })
})

describe('a profile this gateway does not serve', () => {
  it('stays listed and unavailable, also to the first selection the pane seats', async () => {
    const sources = [{ connectionId: 'local', kind: 'local', reachable: true }]

    const rows = await mergedRoster(
      { profiles: [{ name: 'default' }, { name: 'research' }, { name: 'solo' }] },
      {
        agents: [
          { connectionId: 'local', connectionKind: 'local', handle: 'hermes', profile: 'default' },
          { connectionId: 'local', connectionKind: 'local', handle: 'research', profile: 'research' },
          {
            connectionId: 'local',
            connectionKind: 'local',
            handle: 'solo',
            profile: 'solo',
            reachable: false
          }
        ],
        primaryConnectionId: 'local',
        sources
      }
    )

    expect(rows.map(row => row.name)).toEqual(['default', 'research', 'solo'])
    expect(rows.find(row => row.name === 'research')?.sourceReachable).toBe(true)
    expect(rows.find(row => row.name === 'solo')?.sourceReachable).toBe(false)

    // The roster pane annotates each row again with the source snapshot before it seats the first
    // available bot (roster-pane.tsx, reconcileRosterSelection). The source being up must not make
    // the unserved row selectable there.
    const selectable = (rows as RosterRow[])
      .filter(row => botSourceStatus(annotateBotSource(row, sources)).available)
      .map(row => row.name)

    expect(selectable).toEqual(['default', 'research'])
  })
})

describe('progressive active-source roster', () => {
  afterEach(() => {
    hostMock.profileRoutes = undefined
  })

  it.each(['default', 'desktop-alias'])(
    'paints correctly scoped Bot Chats for %s while another connection is pending',
    async profile => {
      let finishUnion!: (value: Union) => void
      hostMock.state.connectionId.get.mockReturnValue('local')
      hostMock.state.gatewayProfile.get.mockReturnValue(profile)
      hostMock.profileRoutes = vi.fn(async () => [
        { connectionId: 'local', mode: 'local', profile, targetProfile: 'default' }
      ])
      hostMock.requestProfile.mockResolvedValue({
        profiles: [{ name: 'default', canonical_session: { id: 'canonical-local' } }]
      })
      hostMock.agents.mockReturnValue(
        new Promise<Union>(resolve => {
          finishUnion = resolve
        })
      )
      const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })

      const wrapper = ({ children }: { children: ReactNode }) => (
        <QueryClientProvider client={client}>{children}</QueryClientProvider>
      )

      const { result, unmount } = renderHook(() => useRoster(), { wrapper })

      await waitFor(
        () =>
          expect(result.current.data?.profiles?.[0]).toMatchObject({
            connectionId: 'local',
            route: { connectionId: 'local', profile, targetProfile: 'default' },
            canonical_session: { id: 'canonical-local' }
          }),
        { timeout: 5000 }
      )
      expect(result.current.isFetching).toBe(true)
      expect(result.current.data?.fleetPending).toBe(true)
      expect(hostMock.profileRoutes).toHaveBeenCalledWith('local')
      expect(hostMock.request).not.toHaveBeenCalled()
      await act(async () =>
        finishUnion({
          agents: [
            { connectionId: 'local', connectionKind: 'local', profile: 'default', handle: 'default-device' },
            { connectionId: 'vps', connectionKind: 'remote', profile: 'default', handle: 'default-vps' }
          ]
        })
      )
      await waitFor(() => expect(result.current.isFetching).toBe(false), { timeout: 5000 })
      expect(result.current.data?.fleetPending).not.toBe(true)
      expect(result.current.data?.profiles?.map(row => row.connectionId)).toEqual(['local', 'vps'])
      expect(result.current.data?.profiles?.[0].canonical_session).toMatchObject({ id: 'canonical-local' })
      unmount()
      client.clear()
    }
  )

  it('refuses late fleet enrichment after the window changes connections', async () => {
    let finishUnion!: (value: Union) => void
    hostMock.state.connectionId.get.mockReturnValue('local')
    hostMock.request.mockResolvedValue({ profiles: [{ name: 'default', display_name: 'Local bot' }] })
    hostMock.agents.mockReturnValue(
      new Promise<Union>(resolve => {
        finishUnion = resolve
      })
    )
    queryClient.clear()
    const pending = primeRoster()
    const localKey = [...ROSTER_KEY, 'local']
    await waitFor(
      () => expect(queryClient.getQueryData<{ profiles: RosterRow[] }>(localKey)?.profiles).toHaveLength(1),
      {
        timeout: 5000
      }
    )
    hostMock.state.connectionId.get.mockReturnValue('vps')
    await act(async () =>
      finishUnion({
        agents: [{ connectionId: 'vps', connectionKind: 'remote', profile: 'default', handle: 'default' }]
      })
    )
    await pending
    expect(queryClient.getQueryData<{ profiles: RosterRow[] }>(localKey)?.profiles).toEqual([
      {
        name: 'default',
        display_name: 'Local bot',
        route: { connectionId: 'local', mode: 'local', profile: 'default', targetProfile: 'default' }
      }
    ])
    queryClient.clear()
  })

  it.each(['failure', 'cancellation'])('handles fleet %s after publishing active bots', async outcome => {
    let finish!: (value: Union) => void
    let fail!: (error: Error) => void
    hostMock.state.connectionId.get.mockReturnValue('local')
    hostMock.request.mockResolvedValue({ profiles: [{ name: 'default', display_name: 'Local bot' }] })
    hostMock.agents.mockReturnValue(
      new Promise<Union>((resolve, reject) => {
        finish = resolve
        fail = reject
      })
    )
    queryClient.clear()
    const key = [...ROSTER_KEY, 'local']
    const pending = primeRoster()
    await waitFor(() => expect(queryClient.getQueryData<{ fleetPending?: boolean }>(key)?.fleetPending).toBe(true), {
      timeout: 5000
    })

    if (outcome === 'cancellation') {
      await queryClient.cancelQueries({ queryKey: key })
      await act(async () =>
        finish({ agents: [{ connectionId: 'vps', connectionKind: 'remote', profile: 'default', handle: 'remote' }] })
      )
    } else {
      await act(async () => fail(new Error('fleet unavailable')))
    }

    await pending
    const snapshot = queryClient.getQueryData<{ fleetPending?: boolean; profiles?: RosterRow[] }>(key)
    expect(snapshot?.profiles?.some(row => row.connectionId === 'vps')).not.toBe(true)

    if (outcome === 'failure') {
      expect(snapshot?.fleetPending).not.toBe(true)
      expect(snapshot?.profiles?.[0].display_name).toBe('Local bot')
    }

    queryClient.clear()
  })
})

describe('a launch that never opens the Bots pane', () => {
  it('names a remote bot by what its backend reports, not a stale cached title', async () => {
    queryClient.clear()
    $botMeta.set({ 'vps::default': { title: 'Agent B' } })
    hostMock.state.connectionId.get.mockReturnValue('local')
    hostMock.request.mockResolvedValue({ profiles: [{ display_name: 'Agent B', name: 'default' }] })
    hostMock.agents.mockResolvedValue({
      agents: [
        { connectionId: 'local', connectionKind: 'local', handle: 'default', profile: 'default' },
        {
          connectionId: 'vps',
          connectionKind: 'remote',
          connectionLabel: 'VPS',
          handle: 'default',
          profile: 'default',
          profileMetadata: {
            description: 'Builds prototypes',
            display_name: 'Agent A',
            title: 'Agent A'
          }
        }
      ],
      primaryConnectionId: 'local'
    })

    await primeRoster()

    const vps = cachedUnionRoster()?.profiles?.find(row => row.connectionId === 'vps')

    expect(vps).toBeTruthy()
    // The composer's @handle and group prompts read these; the pane never ran.
    expect(botMentionTag(vps!)).toBe('agent-a')
    expect(vps?.description).toBe('Builds prototypes')
    expect($botMeta.get()['vps::default']?.title).toBe('Agent A')
  })
})

describe('remote active gateway keeps explicit connection ownership when union fails or omits it', () => {
  it('stamps connectionId, sourceScoped, and route onto remote profiles when host.agents() fails', async () => {
    const rows = await mergedRoster(
      { profiles: [{ name: 'default' }, { name: 'agent-a' }] },
      null,
      'remote-b'
    )

    expect(rows.map(row => `${row.connectionId}:${row.name}:${Boolean(row.sourceScoped)}:${row.route?.connectionId}`)).toEqual([
      'remote-b:default:true:remote-b',
      'remote-b:agent-a:true:remote-b'
    ])
  })

  it('stamps connectionId and route onto remote active profiles missing from a partial union', async () => {
    const rows = await mergedRoster(
      { profiles: [{ name: 'default' }, { name: 'agent-a' }] },
      {
        agents: [
          { connectionId: 'local', connectionKind: 'local', handle: 'hermes', profile: 'default' }
        ],
        primaryConnectionId: 'local'
      },
      'remote-b'
    )

    const remoteAgent = rows.find(row => row.name === 'agent-a')

    expect(remoteAgent?.connectionId).toBe('remote-b')
    expect(remoteAgent?.sourceScoped).toBe(true)
    expect(remoteAgent?.route?.connectionId).toBe('remote-b')
  })

  it('retains explicit local route ownership on fallback rows when activeConnectionId is local and union fails', async () => {
    const rows = await mergedRoster(
      { profiles: [{ name: 'default' }, { name: 'local-only' }] },
      null,
      'local'
    )

    expect(rows.map(row => `${row.route?.connectionId}:${row.name}:${row.route?.mode}`)).toEqual([
      'local:default:local',
      'local:local-only:local'
    ])
  })
})
