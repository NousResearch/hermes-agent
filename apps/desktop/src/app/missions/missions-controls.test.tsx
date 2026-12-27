import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import {
  getMission,
  getMissionSessions,
  listMissions,
  pauseMission,
  resumeMission,
  sleepMission,
  startMission,
  wakeMission
} from '@/api/missions'
import { I18nProvider } from '@/i18n'
import type { MissionDetail, MissionRow } from '@/types/missions'

import { controlAvailability, MissionsView } from './index'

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

const ID = '2026-12-19_0309_missions-view'

function makeRow(over: Partial<MissionRow> = {}): MissionRow {
  return {
    id: ID,
    name: ID,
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
    in_flight: null,
    pending_eval: null,
    last_directive: '0010',
    started_at: '2026-12-19T03:09:11',
    updated_at: '2026-12-19T09:59:39',
    last_activity: '2026-12-19T09:59:39',
    ...over
  }
}

function makeDetail(over: Partial<MissionDetail> = {}): MissionDetail {
  return {
    ...makeRow(),
    goal_title: 'Desktop Missions view',
    goal_excerpt: null,
    state_json: {},
    timeline: { directives: [], log_entries: [], supervisor_events: [] },
    supervisor_log_tail: [],
    inbox: [],
    escalation: { present: false, text: null },
    sessions: { executor: 'local-exec', evaluator: [] },
    pause_token: null,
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

function button(testid: string): HTMLButtonElement {
  return screen.getByTestId(testid) as HTMLButtonElement
}

beforeEach(() => {
  vi.mocked(listMissions).mockReset()
  vi.mocked(getMission).mockReset()
  vi.mocked(getMissionSessions).mockReset()
  vi.mocked(getMissionSessions).mockResolvedValue({ mission_id: '', sessions: [] })
  vi.mocked(pauseMission).mockReset()
  vi.mocked(resumeMission).mockReset()
  vi.mocked(sleepMission).mockReset()
  vi.mocked(startMission).mockReset()
  vi.mocked(wakeMission).mockReset()
})

afterEach(() => {
  cleanup()
})

describe('controlAvailability (C29 state matrix)', () => {
  it('maps each state to the allowed controls', () => {
    expect(controlAvailability('running')).toEqual({ start: false, pause: true, resume: false, sleep: true, wake: false })
    expect(controlAvailability('paused')).toEqual({ start: false, pause: false, resume: true, sleep: true, wake: false })
    expect(controlAvailability('escalated')).toEqual({ start: false, pause: false, resume: false, sleep: true, wake: false })
    expect(controlAvailability('sleeping')).toEqual({ start: true, pause: false, resume: false, sleep: false, wake: true })
    expect(controlAvailability('idle')).toEqual({ start: true, pause: false, resume: false, sleep: true, wake: false })
    expect(controlAvailability('completed')).toEqual({ start: false, pause: false, resume: false, sleep: false, wake: false })
  })
})

describe('MissionControls', () => {
  it('renders the buttons disabled/enabled per the running state and posts pause', async () => {
    vi.mocked(listMissions).mockResolvedValue({ missions: [makeRow()] })
    vi.mocked(getMission).mockResolvedValue(makeDetail({ state: 'running' }))
    vi.mocked(pauseMission).mockResolvedValue({ ok: true, paused: true, token: 'tok-1' })
    renderView()
    await flush()
    await flush()
    expect(button('mission-control-start').disabled).toBe(true)
    expect(button('mission-control-pause').disabled).toBe(false)
    expect(button('mission-control-sleep').disabled).toBe(false)
    expect(button('mission-control-wake').disabled).toBe(true)
    expect(screen.queryByTestId('mission-control-resume')).toBeNull()
    fireEvent.click(button('mission-control-pause'))
    await flush()
    expect(vi.mocked(pauseMission)).toHaveBeenCalledWith(ID)
  })

  it('resume needs the surfaced token confirmed, never a one-click release', async () => {
    vi.mocked(listMissions).mockResolvedValue({ missions: [makeRow({ state: 'paused', flags: ['PAUSE'] })] })
    vi.mocked(getMission).mockResolvedValue(
      makeDetail({ state: 'paused', flags: ['PAUSE'], pause_token: 'tok-9' })
    )
    vi.mocked(resumeMission).mockResolvedValue({ ok: true, resumed: true, paused: false })
    renderView()
    await flush()
    await flush()
    fireEvent.click(button('mission-control-resume'))
    const input = screen.getByTestId('mission-resume-token') as HTMLInputElement
    expect(input.value).toBe('tok-9')
    expect(vi.mocked(resumeMission)).not.toHaveBeenCalled()
    fireEvent.click(button('mission-resume-confirm-button'))
    await flush()
    expect(vi.mocked(resumeMission)).toHaveBeenCalledWith(ID, 'tok-9')
  })

  it('sleeping enables start and wake; start posts to the start endpoint', async () => {
    vi.mocked(listMissions).mockResolvedValue({ missions: [makeRow({ state: 'sleeping', flags: ['SLEEP'] })] })
    vi.mocked(getMission).mockResolvedValue(makeDetail({ state: 'sleeping', flags: ['SLEEP'] }))
    vi.mocked(startMission).mockResolvedValue({ ok: true, started: true, spine: 'daemon', pid: 1 })
    renderView()
    await flush()
    await flush()
    expect(button('mission-control-start').disabled).toBe(false)
    expect(button('mission-control-wake').disabled).toBe(false)
    expect(button('mission-control-pause').disabled).toBe(true)
    fireEvent.click(button('mission-control-start'))
    await flush()
    expect(vi.mocked(startMission)).toHaveBeenCalledWith(ID)
  })

  it('completed disables every control', async () => {
    vi.mocked(listMissions).mockResolvedValue({ missions: [makeRow({ state: 'completed' })] })
    vi.mocked(getMission).mockResolvedValue(makeDetail({ state: 'completed' }))
    renderView()
    await flush()
    await flush()
    for (const id of ['mission-control-start', 'mission-control-pause', 'mission-control-sleep', 'mission-control-wake']) {
      expect(button(id).disabled).toBe(true)
    }
  })

  it('surfaces a control error without dropping the detail', async () => {
    vi.mocked(listMissions).mockResolvedValue({ missions: [makeRow()] })
    vi.mocked(getMission).mockResolvedValue(makeDetail({ state: 'running' }))
    vi.mocked(sleepMission).mockRejectedValue(new Error('boom'))
    renderView()
    await flush()
    await flush()
    fireEvent.click(button('mission-control-sleep'))
    await flush()
    expect(screen.getByTestId('mission-controls-error').textContent).toContain('boom')
    expect(screen.getByTestId('mission-detail')).toBeTruthy()
  })
})
