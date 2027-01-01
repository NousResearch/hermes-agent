// @vitest-environment jsdom
import type * as HermesSdk from '@hermes/plugin-sdk'
import { queryClient } from '@hermes/plugin-sdk'
import { afterEach, expect, it, vi } from 'vitest'

import { $botMeta, $lastRoster } from './data'
import type * as BotsData from './data'
import { $activityToasts } from './roster-actions'
import { $lastSources } from './roster-pane-lifecycle'
import { startRosterPublisher } from './roster-publisher'
import { $botSections } from './user-sections'

const { events, snapshot, ownerLabels } = vi.hoisted(() => ({
  events: new Map<string, () => void>(),
  snapshot: vi.fn(),
  ownerLabels: vi.fn()
}))

vi.mock('@hermes/plugin-sdk', async importOriginal => {
  const sdk = await importOriginal<typeof HermesSdk>()

  return {
    ...sdk,
    host: {
      ...sdk.host,
      onEvent: (name: string, run: () => void) => {
        events.set(name, run)

        return () => events.delete(name)
      },
      setWorkspaceOwnerLabel: ownerLabels,
      state: { ...sdk.host.state, connectionId: sdk.atom<string | null>('local'), gateway: sdk.atom('open') }
    }
  }
})

vi.mock('./data', async importOriginal => {
  const data = await importOriginal<typeof BotsData>()

  return {
    ...data,
    rosterQueryOptions: (connectionId: null | string) => ({
      ...data.rosterQueryOptions(connectionId),
      queryFn: () => snapshot(connectionId),
      refetchInterval: false as const
    })
  }
})

vi.mock('./profile-ops', () => ({ pullServerAvatars: vi.fn() }))
vi.mock('./soul', () => ({ backfillMessagingProtocol: vi.fn() }))
vi.mock('./roster-actions', async () => ({
  $activityToasts: (await import('nanostores')).atom(false),
  trackInboundActivity: vi.fn()
}))

let stop = () => {}

afterEach(() => {
  stop()
  queryClient.clear()
  $lastRoster.set([])
  $lastSources.set([])
  vi.clearAllMocks()
})

it('publishes the roster with no Bots pane mounted, without its ghosts, and stops on demand', async () => {
  const sources = [{ connectionId: 'local', kind: 'local', label: 'This Mac', ok: true }]

  snapshot.mockResolvedValue({
    fetchedAt: 1,
    profiles: [{ name: 'ada' }, { name: 'gone', ghost: true }],
    sources
  })

  stop = startRosterPublisher()

  await vi.waitFor(() => expect($lastRoster.get().map(row => row.name)).toEqual(['ada']))
  expect($lastSources.get()).toEqual(sources)
  expect(ownerLabels).toHaveBeenCalledWith(expect.any(String), expect.stringMatching(/ada/i))

  stop()
  snapshot.mockResolvedValue({ fetchedAt: 2, profiles: [{ name: 'later' }], sources })
  await queryClient.refetchQueries()
  expect($lastRoster.get().map(row => row.name)).toEqual(['ada'])
})

it('rebuilds the sections its bots are filed in with no Bots pane mounted', async () => {
  $botMeta.set({ ada: { sectionId: 'sec-research', sectionName: 'Research' } })
  snapshot.mockResolvedValue({ fetchedAt: 1, profiles: [{ name: 'ada' }, { name: 'bo' }], sources: [] })

  stop = startRosterPublisher()

  await vi.waitFor(() => expect($botSections.get()).toEqual([{ id: 'sec-research', name: 'Research' }]))
  $botMeta.set({})
  $botSections.set([])
})

it('follows a change while the window is away only for a user who asked for activity notifications', async () => {
  const focus = vi.spyOn(document, 'hasFocus').mockReturnValue(false)
  snapshot.mockResolvedValue({ fetchedAt: 1, profiles: [{ name: 'ada' }], sources: [] })
  stop = startRosterPublisher()
  await vi.waitFor(() => expect($lastRoster.get()).toHaveLength(1))
  snapshot.mockClear()
  vi.useFakeTimers()

  try {
    events.get('sessions.changed')?.()
    await vi.advanceTimersByTimeAsync(15_000)
    expect(snapshot).not.toHaveBeenCalled()

    $activityToasts.set(true)
    events.get('sessions.changed')?.()
    await vi.advanceTimersByTimeAsync(15_000)
    expect(snapshot).toHaveBeenCalledTimes(1)
  } finally {
    $activityToasts.set(false)
    vi.useRealTimers()
    focus.mockRestore()
  }
})
