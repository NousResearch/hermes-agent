import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import {
  getMission,
  getMissionSessions,
  getMissionTranscript,
  listMissions,
  postMissionEscalation,
  postMissionInbox
} from '@/api/missions'
import { I18nProvider } from '@/i18n'
import type { MissionDetail, MissionRow, MissionSession } from '@/types/missions'

import { MissionsView } from './index'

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

const MISSION_ID = '2026-12-19_0309_missions-view'

function makeRow(over: Partial<MissionRow> = {}): MissionRow {
  return {
    id: MISSION_ID,
    name: MISSION_ID,
    title: 'Desktop Missions view',
    kind: 'protocol',
    state: 'escalated',
    cycle: 10,
    last_verdict: 'ESCALATE',
    age_seconds: 3660,
    flags: ['PAUSE'],
    profile: 'mission-executor',
    evaluator_profile: 'mission-evaluator',
    executor_session: 'local-exec',
    evaluator_sessions: ['local-eval-1'],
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
    supervisor_log_tail: ['[2026-12-19 09:58:39] verdict | ESCALATE'],
    inbox: [{ timestamp: '2026-12-19 08:00', role: 'human', text: 'seed entry' }],
    escalation: { present: true, text: '# Escalation\nApprove the retry budget?' },
    sessions: { executor: 'local-exec', evaluator: ['local-eval-1'] },
    ...over
  }
}

function makeSession(over: Partial<MissionSession> = {}): MissionSession {
  return {
    session_id: 'local-exec',
    role: 'executor',
    profile: 'mission-executor',
    found: true,
    title: 'mission missions-view — executor cycle 10',
    title_source: 'user',
    source: 'oneshot',
    archived: false,
    auto_archived: false,
    created_at: '2026-12-19T03:09:11',
    ended_at: null,
    message_count: 2,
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
  vi.mocked(getMissionTranscript).mockReset()
  vi.mocked(postMissionInbox).mockReset()
  vi.mocked(postMissionEscalation).mockReset()
  vi.mocked(listMissions).mockResolvedValue({ missions: [makeRow()] })
  vi.mocked(getMissionSessions).mockResolvedValue({
    mission_id: MISSION_ID,
    sessions: [
      makeSession(),
      makeSession({
        session_id: 'local-eval-1',
        role: 'evaluator',
        profile: 'mission-evaluator',
        title: 'mission missions-view — evaluator d0010',
        message_count: 1
      })
    ]
  })
})

afterEach(() => {
  cleanup()
  vi.useRealTimers()
})

describe('MissionsView INBOX compose', () => {
  it('submits an INBOX entry through the gateway and shows the appended entry', async () => {
    vi.mocked(getMission)
      .mockResolvedValueOnce(makeDetail())
      .mockResolvedValueOnce(
        makeDetail({
          inbox: [
            { timestamp: '2026-12-19 08:00', role: 'human', text: 'seed entry' },
            { timestamp: '2026-12-19 12:20', role: 'human', text: 'steer: focus on C7b' }
          ]
        })
      )
    vi.mocked(postMissionInbox).mockResolvedValue({
      ok: true,
      entry: { timestamp: '2026-12-19 12:20', role: 'human', text: 'steer: focus on C7b' }
    })

    renderView()
    await flush()

    const input = screen.getByTestId('mission-inbox-input') as HTMLTextAreaElement
    const submit = screen.getByTestId('mission-inbox-submit') as HTMLButtonElement
    expect(submit.disabled).toBe(true)

    fireEvent.change(input, { target: { value: 'steer: focus on C7b' } })
    expect(submit.disabled).toBe(false)

    await act(async () => {
      fireEvent.click(submit)
    })
    await flush()

    expect(vi.mocked(postMissionInbox)).toHaveBeenCalledWith(MISSION_ID, 'steer: focus on C7b')
    expect(input.value).toBe('')
    expect(screen.getByTestId('mission-inbox-list').textContent).toContain('steer: focus on C7b')
    expect(screen.getByTestId('mission-inbox-list').textContent).toContain('seed entry')
  })

  it('shows the POST error and keeps the text when the gateway rejects the entry', async () => {
    vi.mocked(getMission).mockResolvedValue(makeDetail())
    vi.mocked(postMissionInbox).mockRejectedValue(new Error('INBOX is append-only: empty entry'))

    renderView()
    await flush()

    fireEvent.change(screen.getByTestId('mission-inbox-input'), { target: { value: 'retry me' } })
    await act(async () => {
      fireEvent.click(screen.getByTestId('mission-inbox-submit'))
    })
    await flush()

    expect(screen.getByTestId('mission-inbox-error').textContent).toContain('empty entry')
    expect((screen.getByTestId('mission-inbox-input') as HTMLTextAreaElement).value).toBe('retry me')
  })
})

describe('MissionsView escalation panel', () => {
  it('approves an escalation with an optional answer and shows the resulting state', async () => {
    vi.mocked(getMission)
      .mockResolvedValueOnce(makeDetail())
      .mockResolvedValueOnce(
        makeDetail({
          state: 'running',
          flags: [],
          escalation: { present: false, text: null }
        })
      )
    vi.mocked(postMissionEscalation).mockResolvedValue({
      ok: true,
      decision: 'approve',
      entry: { timestamp: '2026-12-19 12:21', role: 'human', text: 'APPROVED escalation: go ahead' },
      pause_released: true,
      paused: false
    })

    renderView()
    await flush()

    const panel = screen.getByTestId('mission-escalation-panel')
    expect(within(panel).getByTestId('mission-escalation-text').textContent).toContain(
      'Approve the retry budget?'
    )

    fireEvent.change(screen.getByTestId('mission-escalation-answer'), {
      target: { value: 'go ahead' }
    })
    await act(async () => {
      fireEvent.click(screen.getByTestId('mission-escalation-approve'))
    })
    await flush()

    expect(vi.mocked(postMissionEscalation)).toHaveBeenCalledWith(MISSION_ID, 'approve', 'go ahead')
    expect(screen.queryByTestId('mission-escalation-panel')).toBeNull()
    const detail = screen.getByTestId('mission-detail')
    expect(within(detail).getByTestId('mission-state').textContent).toBe('running')
    expect(detail.textContent).toContain('flags: none')
  })

  it('denies an escalation without an answer text', async () => {
    vi.mocked(getMission).mockResolvedValue(makeDetail())
    vi.mocked(postMissionEscalation).mockResolvedValue({
      ok: true,
      decision: 'deny',
      entry: { timestamp: '2026-12-19 12:22', role: 'human', text: 'DENIED escalation' },
      pause_released: false,
      paused: true
    })

    renderView()
    await flush()

    await act(async () => {
      fireEvent.click(screen.getByTestId('mission-escalation-deny'))
    })
    await flush()

    expect(vi.mocked(postMissionEscalation)).toHaveBeenCalledWith(MISSION_ID, 'deny', null)
    expect(screen.getByTestId('mission-escalation-last').textContent).toContain('deny')
  })

  it('hides the escalation panel when the mission has no escalation', async () => {
    vi.mocked(getMission).mockResolvedValue(
      makeDetail({ escalation: { present: false, text: null } })
    )

    renderView()
    await flush()

    expect(screen.queryByTestId('mission-escalation-panel')).toBeNull()
  })
})

describe('MissionsView session deep links', () => {
  it('lists mission sessions and opens the transcript in a mission-scoped panel', async () => {
    vi.mocked(getMission).mockResolvedValue(makeDetail())
    vi.mocked(getMissionTranscript).mockResolvedValue({
      mission_id: MISSION_ID,
      session_id: 'local-exec',
      role: 'executor',
      profile: 'mission-executor',
      found: true,
      messages: [
        { role: 'user', content: 'cycle 10 brief' },
        { role: 'assistant', content: 'cycle 10 done' }
      ],
      count: 2
    })

    renderView()
    await flush()

    expect(screen.getByTestId('mission-session-executor-local-exec').textContent).toContain(
      'mission missions-view — executor cycle 10'
    )
    expect(screen.getByTestId('mission-session-evaluator-local-eval-1').textContent).toContain(
      'evaluator'
    )
    expect(screen.queryByTestId('mission-transcript')).toBeNull()

    await act(async () => {
      fireEvent.click(screen.getByTestId('mission-session-open-executor-local-exec'))
    })
    await flush()

    expect(vi.mocked(getMissionTranscript)).toHaveBeenCalledWith(MISSION_ID, 'local-exec')
    const transcript = screen.getByTestId('mission-transcript')
    expect(transcript.textContent).toContain('cycle 10 brief')
    expect(transcript.textContent).toContain('cycle 10 done')
    expect(transcript.textContent).toContain('local-exec')

    await act(async () => {
      fireEvent.click(screen.getByTestId('mission-transcript-close'))
    })
    await flush()
    expect(screen.queryByTestId('mission-transcript')).toBeNull()
  })

  it('shows the not-found note when the store row is missing', async () => {
    vi.mocked(getMission).mockResolvedValue(makeDetail())
    vi.mocked(getMissionTranscript).mockResolvedValue({
      mission_id: MISSION_ID,
      session_id: 'local-eval-1',
      role: 'evaluator',
      profile: 'mission-evaluator',
      found: false,
      messages: [],
      count: 0
    })

    renderView()
    await flush()

    await act(async () => {
      fireEvent.click(screen.getByTestId('mission-session-open-evaluator-local-eval-1'))
    })
    await flush()

    expect(screen.getByTestId('mission-transcript').textContent).toContain('Session store row not found.')
  })
})
