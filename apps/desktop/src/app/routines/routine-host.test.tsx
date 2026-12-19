import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, render, renderHook, screen, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import type { DesktopAgentRoster, DesktopConnectionsRegistry } from '@/global'
import type * as HermesApi from '@/hermes'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import type * as FleetRoster from '@/store/fleet-roster'
import { $fleetRoster } from '@/store/fleet-roster'

import { MODEL_DEFAULT, type RoutineDraft } from './routine-draft'
import { askedState, hasGaps, type HostCheck, type HostGaps, hostGaps, runOnChoices, useRunOn } from './routine-host'
import { HostNotice } from './routine-host-fields'

const api = vi.hoisted(() => ({
  getGlobalModelOptions: vi.fn(async () => ({ providers: [] })),
  getOwnerCronDeliveryTargets: vi.fn(async () => []),
  getSkills: vi.fn(async () => [{ enabled: true, name: 'triage' }])
}))

vi.mock('@/hermes', async importOriginal => ({ ...(await importOriginal<typeof HermesApi>()), ...api }))
vi.mock('@/store/fleet-roster', async importOriginal => ({
  ...(await importOriginal<typeof FleetRoster>()),
  refreshFleetRoster: vi.fn(async () => undefined)
}))

const source = (connectionId: string, label: string, reachable = true) => ({
  connectionId,
  kind: 'remote',
  label,
  reachable
})

const roster = (sources: ReturnType<typeof source>[]): DesktopAgentRoster =>
  ({
    agents: sources.map(row => ({ connectionId: row.connectionId, profile: 'default', reachable: row.reachable })),
    sources
  }) as unknown as DesktopAgentRoster

const registry = (rows: { id: string; label: string }[]): DesktopConnectionsRegistry =>
  ({ connections: rows, primary: rows[0]?.id ?? null }) as unknown as DesktopConnectionsRegistry

const draft = (patch: Partial<RoutineDraft> = {}): RoutineDraft =>
  ({
    connectionId: null,
    deliver: 'local',
    model: MODEL_DEFAULT,
    profile: 'default',
    skills: [],
    ...patch
  }) as RoutineDraft

describe('Run on choices', () => {
  it('keeps a vanished chosen machine under its own remembered name, never the window or origin', () => {
    const choices = runOnChoices(roster([source('home', 'Home')]), null, 'home', 'Hermes host', 'cloud', {
      cloud: 'Cloud box'
    })

    expect(choices.map(choice => [choice.connectionId, choice.label, Boolean(choice.unavailable)])).toEqual([
      [null, 'Home', false],
      ['cloud', 'Cloud box', true]
    ])
    expect(runOnChoices(null, null, 'cloud', 'Hermes host')[0]?.label).toBe('cloud')
  })
})

describe('host gaps', () => {
  it('blocks on a missing agent and on a skill that is turned off there', () => {
    const gaps = hostGaps(
      draft({ connectionId: 'cloud', profile: 'writer', skills: ['triage'] }),
      { profiles: ['default'], skills: [{ enabled: false, name: 'triage' } as HermesApi.SkillInfo] },
      { chained: [], workdir: null }
    )

    expect([gaps.profile, gaps.skills, hasGaps(gaps)]).toEqual(['writer', ['triage'], true])
  })

  it('names the agent the machine has instead, and a machine with none', () => {
    const local = { chained: [], workdir: null }
    const writer = draft({ connectionId: 'cloud', profile: 'writer' })

    expect(hostGaps(writer, { profiles: ['ops', 'default'] }, local)).toMatchObject({ profile: 'writer', profileSwap: 'default' })
    expect(hostGaps(writer, { profiles: [] }, local)).toMatchObject({ profile: 'writer', profileSwap: null })
  })

  it('blocks on a failure-only channel the machine cannot send to', () => {
    const ready = [{ home_target_set: true, id: 'discord' }] as HermesApi.CronDeliveryTarget[]
    const gaps = hostGaps(draft({ connectionId: 'cloud' }), { targets: ready }, { chained: [], workdir: null }, [
      'telegram',
      'discord'
    ])

    expect([gaps.channels, gaps.failureChannels, hasGaps(gaps)]).toEqual([[], ['telegram'], true])
  })

  it('never authorizes from a refreshing or failed answer', () => {
    const settled = { isError: false, isFetching: false, isPending: false, refetch: () => undefined }

    expect(askedState([settled])).toBe('settled')
    expect(askedState([{ ...settled, isFetching: true }])).toBe('checking')
    expect(askedState([{ ...settled, isError: true }])).toBe('failed')
  })
})

describe('useRunOn', () => {
  let client: QueryClient

  const wrapper = ({ children }: { children: ReactNode }) => (
    <QueryClientProvider client={client}>{children}</QueryClientProvider>
  )

  beforeEach(() => {
    client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    $connectionsRegistry.set(
      registry([
        { id: 'home', label: 'Home' },
        { id: 'cloud', label: 'Cloud box' }
      ])
    )
    $fleetRoster.set(roster([source('home', 'Home'), source('cloud', 'Cloud box')]))
    $apiRequestScope.set({ connectionId: 'home' } as never)
  })

  afterEach(() => {
    cleanup()
    $fleetRoster.set(null)
    $connectionsRegistry.set(null)
    $apiRequestScope.set({} as never)
    vi.clearAllMocks()
  })

  it('keeps the origin when the window switches and then checks it like any other machine', async () => {
    const value = draft({ skills: ['triage'] })
    const { result } = renderHook(() => useRunOn(null, value, () => undefined, 'Hermes host'), { wrapper })

    expect([result.current.origin, result.current.check.state]).toEqual(['home', 'here'])

    act(() => $apiRequestScope.set({ connectionId: 'cloud' } as never))

    expect(result.current.origin).toBe('home')
    expect(result.current.choices.map(choice => choice.connectionId)).toEqual([null, 'cloud'])
    await waitFor(() => expect(result.current.check.state).toBe('checked'))
    expect(api.getSkills).toHaveBeenCalledWith({ connectionId: 'home', profile: 'default' })
  })

  it('blocks a chosen machine that disappears, keeping its name, and resets dropped local-only on a machine change', async () => {
    const job = { context_from: [], id: 'j', workdir: '/srv/repo' } as unknown as HermesApi.CronJob
    let value = draft({ connectionId: 'cloud' })
    const { rerender, result } = renderHook(() => useRunOn(job, value, () => undefined, 'Hermes host'), { wrapper })

    await waitFor(() => expect(result.current.check.state).toBe('checked'))
    act(() => result.current.dropLocalOnly())
    await waitFor(() => expect(result.current.blocked).toBe(false))

    act(() => $fleetRoster.set(roster([source('home', 'Home')])))
    act(() => $connectionsRegistry.set(registry([{ id: 'home', label: 'Home' }])))

    expect(result.current.host).toMatchObject({ connectionId: 'cloud', label: 'Cloud box', unavailable: true })
    expect([result.current.unavailable, result.current.blocked]).toEqual([true, true])
    // Unreachable, never read as "that machine has no such agent".
    expect(result.current.check.state).toBe('unreachable')

    act(() => $fleetRoster.set(roster([source('home', 'Home'), source('cloud', 'Cloud box'), source('lab', 'Lab')])))
    value = draft({ connectionId: 'lab' })
    rerender()
    await waitFor(() => expect(result.current.check.state).toBe('checked'))
    expect(result.current.check).toMatchObject({ gaps: { localOnly: true } })
    expect(result.current.blocked).toBe(true)
  })

  it('validates failure-only channels after Stop sending there and while the destination changes', async () => {
    const job = { context_from: [], failure_deliver: 'telegram', id: 'j' } as unknown as HermesApi.CronJob
    let value = draft({ connectionId: 'cloud', deliver: 'telegram' })
    const { rerender, result } = renderHook(() => useRunOn(job, value, () => undefined, 'Hermes host'), { wrapper })

    await waitFor(() => expect(result.current.check.state).toBe('checked'))
    expect(result.current.check).toMatchObject({ gaps: { channels: ['telegram'], failureChannels: [] } })

    // "Stop sending there" drops it from results only: failures still go there, so it stays checked.
    value = draft({ connectionId: 'cloud', deliver: 'local' })
    rerender()
    await waitFor(() => expect(result.current.check).toMatchObject({ gaps: { failureChannels: ['telegram'] } }))
    expect(result.current.blocked).toBe(true)
    expect(api.getOwnerCronDeliveryTargets).toHaveBeenLastCalledWith({ connectionId: 'cloud', profile: 'default' })

    api.getOwnerCronDeliveryTargets.mockResolvedValue([{ home_target_set: true, id: 'telegram' }] as never)
    act(() => $fleetRoster.set(roster([source('home', 'Home'), source('cloud', 'Cloud box'), source('lab', 'Lab')])))
    value = draft({ connectionId: 'lab', deliver: 'local' })
    rerender()
    await waitFor(() => expect(result.current.check).toMatchObject({ gaps: { failureChannels: [] } }))
    expect(result.current.blocked).toBe(false)
    api.getOwnerCronDeliveryTargets.mockResolvedValue([])
  })
})

describe('HostNotice', () => {
  const gaps = (patch: Partial<HostGaps>): HostCheck => ({
    gaps: {
      channels: [],
      failureChannels: [],
      localOnly: false,
      model: null,
      profile: null,
      profileSwap: null,
      skills: [],
      ...patch
    },
    state: 'checked'
  })

  const show = (check: HostCheck, set = vi.fn()) =>
    render(<HostNotice check={check} draft={draft()} here="Home" host="Cloud box" onDropLocalOnly={vi.fn()} set={set} />)

  afterEach(cleanup)

  it('shows a failure-only channel with no fix, and the missing agent with the one there', () => {
    const set = vi.fn()

    show(gaps({ failureChannels: ['telegram'], profile: 'writer', profileSwap: 'default' }), set)

    expect(screen.getByText(/reports failures to/)).toBeTruthy()
    expect(screen.getByText('Cloud box has no agent named writer.')).toBeTruthy()
    expect(screen.getAllByRole('button').map(button => button.textContent)).toEqual(['Use default'])
    act(() => screen.getByRole('button').click())
    expect(set).toHaveBeenCalledWith({ profile: 'default' })
  })

  it('tells an unreachable machine apart from one with no agents', () => {
    show({ state: 'unreachable' })
    expect(screen.getByRole('alert').textContent).toBe('Cloud box isn’t answering, so the routine can’t be saved there.')
    cleanup()

    show(gaps({ profile: 'writer' }))
    expect(screen.getByRole('alert').textContent).toBe('Cloud box doesn’t list any agents, so the routine can’t run there.')
    expect(screen.queryByRole('button')).toBeNull()
  })
})
