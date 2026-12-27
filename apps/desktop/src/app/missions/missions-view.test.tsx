import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { getMission, getMissionSessions, listMissions } from '@/api/missions'
import { I18nProvider } from '@/i18n'
import type { MissionDetail, MissionRow } from '@/types/missions'

import { formatAge, MISSIONS_POLL_MS, MissionsView } from './index'

vi.mock('@/api/missions', () => ({
  getMission: vi.fn(),
  getMissionSessions: vi.fn(),
  getMissionTranscript: vi.fn(),
  listMissions: vi.fn(),
  pauseMission: vi.fn(),
  postMissionEscalation: vi.fn(),
  postMissionInbox: vi.fn(),
  resumeMission: vi.fn(),
  sleepMission: vi.fn(),
  startMission: vi.fn(),
  wakeMission: vi.fn()
}))

function makeRow(over: Partial<MissionRow> = {}): MissionRow {
  return {
    id: '2026-12-19_0309_missions-view',
    name: '2026-12-19_0309_missions-view',
    title: 'Desktop Missions view',
    kind: 'protocol',
    state: 'running',
    cycle: 10,
    last_verdict: 'CONTINUE',
    age_seconds: 3660,
    flags: [],
    profile: 'mission-executor',
    evaluator_profile: 'mission-evaluator',
    executor_session: 'local-exec',
    evaluator_sessions: [],
    in_flight: { role: 'executor', cycle: 11, directive: null, attempt: null },
    pending_eval: null,
    last_directive: '0010',
    started_at: '2026-12-19T03:09:11',
    updated_at: '2026-12-19T09:59:39',
    last_activity: '2026-12-19T09:59:39',
    ...over
  }
}

function makeDetail(id: string, over: Partial<MissionDetail> = {}): MissionDetail {
  return {
    ...makeRow({ id, name: id }),
    goal_title: 'Desktop Missions view',
    goal_excerpt: null,
    state_json: {},
    timeline: {
      directives: [
        { number: 9, filename: '0009-x.md', title: 'Run 5 verdict', verdict: 'CONTINUE', cycle: 9 },
        { number: 10, filename: '0010-y.md', title: 'C3 verified all-green', verdict: 'CONTINUE', cycle: 10 }
      ],
      log_entries: [],
      supervisor_events: []
    },
    supervisor_log_tail: [
      '[2026-12-19 09:53:48] executor-exit | cycle 10 rc=0  2315s',
      '[2026-12-19 09:58:39] verdict | CONTINUE (directive 0010 <- 0010-c3-verified.md)',
      '[2026-12-19 09:58:39] executor-start | cycle 11'
    ],
    inbox: [],
    escalation: { present: false, text: null },
    sessions: { executor: 'local-exec', evaluator: [] },
    ...over
  }
}

function renderView() {
  render(
    <I18nProvider configClient={null} initialLocale="en">
      <MissionsView />
    </I18nProvider>
  )
}

async function flush() {
  await act(async () => {})
}

beforeEach(() => {
  vi.mocked(listMissions).mockReset()
  vi.mocked(getMission).mockReset()
  vi.mocked(getMissionSessions).mockReset()
  vi.mocked(getMissionSessions).mockResolvedValue({ mission_id: '', sessions: [] })
})

afterEach(() => {
  cleanup()
  vi.useRealTimers()
})

describe('MissionsView list', () => {
  it('renders a row per mission with state, cycle, last verdict and age', async () => {
    vi.mocked(listMissions).mockResolvedValue({
      missions: [
        makeRow(),
        makeRow({
          id: '2026-12-18_2339_desktop-sessionui-perf',
          name: '2026-12-18_2339_desktop-sessionui-perf',
          title: 'Desktop session UI perf',
          state: 'escalated',
          cycle: 17,
          last_verdict: 'CONTINUE',
          age_seconds: 120,
          flags: ['PAUSE']
        })
      ]
    })
    vi.mocked(getMission).mockResolvedValue(makeDetail('2026-12-19_0309_missions-view'))

    renderView()
    await flush()

    const first = screen.getByTestId('mission-row-2026-12-19_0309_missions-view')
    expect(within(first).getByText('Desktop Missions view')).toBeTruthy()
    expect(within(first).getByText('running')).toBeTruthy()
    expect(within(first).getByText('cycle 10')).toBeTruthy()
    expect(within(first).getByTestId('mission-verdict').textContent).toBe('CONTINUE')
    expect(within(first).getByTestId('mission-age').textContent).toBe('1h 1m')

    const second = screen.getByTestId('mission-row-2026-12-18_2339_desktop-sessionui-perf')
    expect(within(second).getByText('escalated')).toBeTruthy()
    expect(within(second).getByText('cycle 17')).toBeTruthy()
    expect(within(second).getByTestId('mission-age').textContent).toBe('2m')
  })

  it('polls the list every MISSIONS_POLL_MS while mounted and stops on unmount', async () => {
    vi.useFakeTimers()
    vi.mocked(listMissions)
      .mockResolvedValueOnce({ missions: [makeRow()] })
      .mockResolvedValueOnce({ missions: [makeRow({ state: 'completed', last_verdict: 'GOAL_MET' })] })
    vi.mocked(getMission).mockResolvedValue(makeDetail('2026-12-19_0309_missions-view'))

    renderView()
    await flush()
    expect(screen.getByTestId('mission-row-2026-12-19_0309_missions-view').textContent).toContain('running')

    await act(async () => {
      await vi.advanceTimersByTimeAsync(MISSIONS_POLL_MS)
    })

    expect(vi.mocked(listMissions).mock.calls.length).toBeGreaterThanOrEqual(2)
    expect(screen.getByTestId('mission-row-2026-12-19_0309_missions-view').textContent).toContain('completed')

    cleanup()
    const callsAtUnmount = vi.mocked(listMissions).mock.calls.length

    await act(async () => {
      await vi.advanceTimersByTimeAsync(MISSIONS_POLL_MS * 3)
    })

    expect(vi.mocked(listMissions).mock.calls.length).toBe(callsAtUnmount)
  })

  it('shows an error message when the list request fails', async () => {
    vi.mocked(listMissions).mockRejectedValue(new Error('gateway unreachable'))

    renderView()
    await flush()

    expect(screen.getByTestId('missions-list-error').textContent).toContain('gateway unreachable')
  })
})

describe('MissionsView detail', () => {
  it('auto-selects the first mission and shows header, timeline and supervisor log tail', async () => {
    vi.mocked(listMissions).mockResolvedValue({ missions: [makeRow()] })
    vi.mocked(getMission).mockResolvedValue(
      makeDetail('2026-12-19_0309_missions-view', {
        flags: ['PAUSE'],
        profile: 'mission-executor',
        evaluator_profile: 'mission-evaluator'
      })
    )

    renderView()
    await flush()

    expect(vi.mocked(getMission)).toHaveBeenCalledWith('2026-12-19_0309_missions-view')
    const detail = screen.getByTestId('mission-detail')
    expect(within(detail).getByText('Desktop Missions view')).toBeTruthy()
    expect(within(detail).getByText('flags: PAUSE')).toBeTruthy()
    expect(within(detail).getAllByText('cycle 10').length).toBeGreaterThanOrEqual(1)
    expect(within(detail).getByText('profile mission-executor')).toBeTruthy()
    expect(within(detail).getByText('evaluator mission-evaluator')).toBeTruthy()
    expect(within(detail).getByTestId('mission-directive-10').textContent).toContain('C3 verified all-green')
    expect(within(detail).getByTestId('mission-directive-9').textContent).toContain('Run 5 verdict')
    const tail = within(detail).getByTestId('mission-log-tail').textContent ?? ''
    expect(tail).toContain('verdict | CONTINUE (directive 0010')
    expect(tail).toContain('executor-start | cycle 11')
  })

  it('switches the detail when another row is clicked', async () => {
    const secondId = '2026-12-18_2339_desktop-sessionui-perf'
    vi.mocked(listMissions).mockResolvedValue({
      missions: [makeRow(), makeRow({ id: secondId, name: secondId, title: 'Session UI perf', state: 'escalated' })]
    })
    vi.mocked(getMission).mockImplementation(async (id: string) =>
      makeDetail(id, { goal_title: id === secondId ? 'Second mission' : 'First mission' })
    )

    renderView()
    await flush()
    expect(screen.getByTestId('mission-detail').textContent).toContain('First mission')

    fireEvent.click(screen.getByTestId(`mission-row-${secondId}`))
    await flush()

    expect(vi.mocked(getMission)).toHaveBeenCalledWith(secondId)
    expect(screen.getByTestId('mission-detail').textContent).toContain('Second mission')
  })

  it('reports a detail fetch failure without dropping the list', async () => {
    vi.mocked(listMissions).mockResolvedValue({ missions: [makeRow()] })
    vi.mocked(getMission).mockRejectedValue(new Error('mission gone'))

    renderView()
    await flush()

    expect(screen.getByTestId('mission-detail-error').textContent).toContain('mission gone')
    expect(screen.getByTestId('mission-row-2026-12-19_0309_missions-view')).toBeTruthy()
  })
})

describe('formatAge', () => {
  it.each([
    [null, '-'],
    [0, '0s'],
    [59, '59s'],
    [60, '1m'],
    [3660, '1h 1m'],
    [86400 + 3600, '1d 1h']
  ])('formats %s as %s', (input, expected) => {
    expect(formatAge(input)).toBe(expected)
  })
})
