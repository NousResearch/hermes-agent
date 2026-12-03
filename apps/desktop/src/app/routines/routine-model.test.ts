import { describe, expect, it } from 'vitest'

import type { CronJob, SessionInfo } from '@/hermes'

import {
  applyRoutineFilters,
  deliveryTargets,
  filterRoutines,
  groupRoutines,
  neighbourInList,
  NO_ROUTINE_FILTERS,
  outputRunStatus,
  remembersLastRun,
  routineFrequency,
  routineGroup,
  routineIsFrequent,
  routineIssue,
  routinesInPanelOrder,
  routineStatus,
  routineTitle,
  runChip,
  runLimit,
  toggleDelivery,
  withRememberLastRun
} from './routine-model'

const NOW = Date.parse('2026-11-12T12:00:00Z')

const job = (patch: Partial<CronJob>): CronJob =>
  ({
    enabled: true,
    id: patch.name ?? 'job',
    name: 'Routine',
    next_run_at: '2026-11-13T09:00:00Z',
    profile: 'default',
    state: 'scheduled',
    ...patch
  }) as CronJob

const failedRun = { id: 'x1', status: 'failed' }

describe('needs attention', () => {
  it('flags a failed last run, an undelivered one and an overdue slot, in that order', () => {
    expect(routineIssue(job({ latest_execution: failedRun }), NOW)).toBe('failed')
    expect(routineIssue(job({ last_status: 'error' }), NOW)).toBe('failed')
    expect(routineIssue(job({ latest_execution: { delivery_outcome: 'failed', id: 'x', status: 'completed' } }), NOW)).toBe(
      'delivery'
    )
    expect(routineIssue(job({ next_run_at: '2026-11-12T08:00:00Z' }), NOW)).toBe('overdue')
    expect(routineIssue(job({}), NOW)).toBeNull()
  })

  it('lets a run in flight supersede the previous failure, as the chat sidebar does', () => {
    const running = job({ latest_execution: { id: 'x2', status: 'running' }, last_error: 'boom' })

    expect(routineIssue(running, NOW)).toBeNull()
    expect(routineStatus(running, true, NOW)).toBe('running')
  })

  it('never calls a paused routine overdue', () => {
    expect(routineIssue(job({ next_run_at: '2026-11-01T00:00:00Z', state: 'paused' }), NOW)).toBeNull()
  })
})

describe('grouping by status', () => {
  const jobs = [
    job({ name: 'Weekly review' }),
    job({ latest_execution: failedRun, name: 'Flight price monitor' }),
    job({ enabled: false, name: 'Candidate follow-ups', state: 'paused' }),
    job({ enabled: false, name: 'Switched off', state: null }),
    job({ name: 'Done once', state: 'completed' }),
    job({ name: 'Daily brief' })
  ]

  it('puts every routine in exactly one group, problems first, each sorted by name', () => {
    const groups = groupRoutines(jobs, NOW)

    expect(groups.attention.map(routineTitle)).toEqual(['Flight price monitor'])
    expect(groups.scheduled.map(routineTitle)).toEqual(['Daily brief', 'Weekly review'])
    expect(groups.paused.map(routineTitle)).toEqual(['Candidate follow-ups', 'Switched off'])
    expect(groups.finished.map(routineTitle)).toEqual(['Done once'])
    expect(Object.values(groups).flat()).toHaveLength(jobs.length)
  })

  it('files a failing paused routine under Needs attention, not Paused', () => {
    expect(routineGroup(job({ latest_execution: failedRun, state: 'paused' }), NOW)).toBe('attention')
  })

  it('searches every word in name, instruction or agent', () => {
    const label = (profile: string) => (profile === 'ops' ? 'PED operations' : profile)
    const list = [...jobs, job({ name: 'Inbox sweep', profile: 'ops', prompt: 'Summarize urgent mail' })]

    expect(filterRoutines(list, 'urgent mail', label).map(routineTitle)).toEqual(['Inbox sweep'])
    expect(filterRoutines(list, 'operations', label).map(routineTitle)).toEqual(['Inbox sweep'])
  })

  it('lists routines in the panel’s order, and lands on the next one when one leaves', () => {
    const order = routinesInPanelOrder(jobs, NOW).map(routineTitle)

    expect(order).toEqual(['Flight price monitor', 'Daily brief', 'Weekly review', 'Candidate follow-ups', 'Switched off', 'Done once'])
    expect(neighbourInList(order, title => title === 'Daily brief')).toBe('Weekly review')
    expect(neighbourInList(order, title => title === 'Done once')).toBe('Switched off')
    expect(neighbourInList(['Only'], title => title === 'Only')).toBeNull()
  })
})

describe('filtering the list', () => {
  const cron = (expr: string) => ({ expr, kind: 'cron' as const })
  const hourly = job({ name: 'Hourly poll', schedule: cron('0 * * * *') })
  const everyHalfHour = job({ name: 'Half-hourly', schedule: { kind: 'interval', minutes: 30 } })
  const daily = job({ name: 'Daily brief', schedule: cron('0 7 * * *') })
  const weekdays = job({ name: 'Standup', schedule: cron('0 9 * * 1-5') })
  const weekly = job({ name: 'Weekly review', schedule: cron('0 9 * * 1') })
  const monthly = job({ name: 'Monthly invoice', schedule: cron('0 9 1 * *') })
  const everyTwoDays = job({ name: 'Alternate days', schedule: { kind: 'interval', minutes: 2880 } })
  const once = job({ name: 'One-off', schedule: { kind: 'once', run_at: '2026-12-01T09:00:00' } })
  const paused = job({ name: 'Paused weekly', schedule: cron('0 9 * * 1'), state: 'paused' })
  const switchedOff = job({ enabled: false, name: 'Switched off', schedule: cron('0 9 * * 1'), state: null })
  const names = (jobs: readonly CronJob[]) => jobs.map(routineTitle).sort()

  it('calls a routine frequent when it fires hourly, daily or on weekdays, intervals included', () => {
    expect(names([hourly, everyHalfHour, daily, weekdays, weekly, monthly, everyTwoDays, once].filter(j => routineIsFrequent(j, NOW)))).toEqual([
      'Daily brief',
      'Half-hourly',
      'Hourly poll',
      'Standup'
    ])
    expect(routineFrequency(everyHalfHour, NOW)).toBe('hourly')
    expect(routineFrequency(job({ schedule: undefined }), NOW)).toBe('custom')
    expect(routineIsFrequent(job({ schedule: undefined }), NOW)).toBe(false)
  })

  const all = [hourly, everyHalfHour, daily, weekdays, weekly, monthly, everyTwoDays, once, paused, switchedOff]

  it('hides nothing with no filter on', () => {
    expect(applyRoutineFilters(all, NO_ROUTINE_FILTERS, NOW)).toHaveLength(all.length)
  })

  it('hides paused routines, a switched-off one with them, and nothing else', () => {
    expect(names(applyRoutineFilters(all, { hideFrequent: false, hidePaused: true }, NOW))).toEqual(
      names(all.filter(j => j !== paused && j !== switchedOff))
    )
  })

  it('hides frequent routines so the weekly and monthly ones are what is left', () => {
    expect(names(applyRoutineFilters(all, { hideFrequent: true, hidePaused: false }, NOW))).toEqual([
      'Alternate days',
      'Monthly invoice',
      'One-off',
      'Paused weekly',
      'Switched off',
      'Weekly review'
    ])
  })

  it('composes: both filters leave only the live routines that fire less than daily', () => {
    expect(names(applyRoutineFilters(all, { hideFrequent: true, hidePaused: true }, NOW))).toEqual([
      'Alternate days',
      'Monthly invoice',
      'One-off',
      'Weekly review'
    ])
  })

  // A filter must not become a way to stop seeing a problem: it is filed under Needs attention for the same reason.
  it('never hides a routine that needs attention, whatever its cadence or state', () => {
    const failingHourly = job({ latest_execution: failedRun, name: 'Failing hourly', schedule: cron('0 * * * *') })
    const failingPaused = job({ latest_execution: failedRun, name: 'Failing paused', schedule: cron('0 9 * * 1'), state: 'paused' })
    const overdueDaily = job({ name: 'Overdue daily', next_run_at: '2026-11-12T08:00:00Z', schedule: cron('0 7 * * *') })
    const hide = { hideFrequent: true, hidePaused: true }

    expect(names(applyRoutineFilters([failingHourly, failingPaused, overdueDaily, hourly, paused], hide, NOW))).toEqual([
      'Failing hourly',
      'Failing paused',
      'Overdue daily'
    ])
    expect(groupRoutines(applyRoutineFilters([failingHourly, failingPaused, hourly], hide, NOW), NOW).attention).toHaveLength(2)
  })

  it('composes with search: the filters narrow whatever the words matched', () => {
    const label = (profile: string) => profile
    const searched = filterRoutines(all, 'weekly', label)

    expect(names(searched)).toEqual(['Paused weekly', 'Weekly review'])
    expect(names(applyRoutineFilters(searched, { hideFrequent: false, hidePaused: true }, NOW))).toEqual(['Weekly review'])
  })
})

describe('what the routine is called', () => {
  it("drops the Bots plugin's [bot:name] namespace from the title", () => {
    expect(routineTitle(job({ name: '[bot:ops] Standup digest' }))).toBe('Standup digest')
  })
})

describe('send results to', () => {
  it('reads "local" (save only) as no destination, and an empty selection back as local', () => {
    expect(deliveryTargets('local')).toEqual([])
    expect(deliveryTargets('local,telegram')).toEqual(['telegram'])
    expect(toggleDelivery('local', 'telegram', true)).toBe('telegram')
    expect(toggleDelivery('telegram,bot-chat:ops', 'telegram', false)).toBe('bot-chat:ops')
    expect(toggleDelivery('telegram', 'telegram', false)).toBe('local')
  })
})

describe('remember last run', () => {
  it('is the job feeding its own output back (context_from "self"), keeping any other chain', () => {
    expect(remembersLastRun(job({ context_from: ['self'] }))).toBe(true)
    expect(remembersLastRun(job({ context_from: ['other-job'] }))).toBe(false)
    expect(withRememberLastRun(['other-job'], true)).toEqual(['other-job', 'self'])
    expect(withRememberLastRun(['other-job', 'self'], false)).toEqual(['other-job'])
  })
})

describe('run limit', () => {
  it('is the job’s lifetime run budget (repeat.times), not retries within a run; absent or ≤0 is unlimited', () => {
    expect(runLimit(job({ repeat: { completed: 2, times: 5 } }))).toBe(5)
    expect(runLimit(job({ repeat: { completed: 0, times: null } }))).toBeNull()
    expect(runLimit(job({ repeat: { completed: 0, times: 0 } }))).toBeNull()
    expect(runLimit(job({}))).toBeNull()
  })
})

describe('run chips', () => {
  const run = (patch: Partial<SessionInfo>) => ({ ended_at: 10, id: 'r', source: 'cron', ...patch }) as SessionInfo

  it('shows a live run as running and the newest attempt’s recorded outcome, never a guessed success', () => {
    const subject = job({ latest_execution: { delivery_outcome: 'failed', id: 'exec-2', status: 'completed' } })

    expect(runChip(run({ ended_at: null, scheduler_owned: true }), subject)).toBe('running')
    expect(runChip(run({ cron_execution_id: 'exec-2' }), subject)).toBe('delivery')
    expect(runChip(run({ cron_execution_id: 'exec-2' }), job({ latest_execution: { id: 'exec-2', status: 'completed' } }))).toBe(
      'succeeded'
    )
    expect(runChip(run({ cron_execution_id: 'exec-1' }), subject)).toBeNull()
    expect(runChip(run({}), job({}))).toBeNull()
  })

  it('reads the status the backend titled a session-less run with', () => {
    const output = run({ source: 'cron_output', title: 'FAILED · Script exited with code 1\nstderr: …' })

    expect(runChip(output, job({}))).toBe('failed')
    expect(runChip(run({ source: 'cron_output', title: 'CANCELLED · Stopped' }), job({}))).toBe('stopped')
    expect(runChip(run({ source: 'cron_output', title: 'COMPLETED · Script-only run' }), job({}))).toBe('succeeded')
  })

  it('gives OK and ERROR runs their real outcome, for the newest row and every older one', () => {
    const newest = run({ id: 'cron_output:job:latest', source: 'cron_output', title: 'OK · Finished in 4s' })

    const older = run({
      cron_execution_id: 'exec-old',
      id: 'cron_output:job:exec:1',
      source: 'cron_output',
      started_at: 1,
      title: 'ERROR · RuntimeError: model unreachable\nstderr: …'
    })

    // A newest execution the row does not belong to must not lend it that attempt's verdict.
    const subject = job({ latest_execution: { id: 'exec-new', status: 'completed' } })

    expect(outputRunStatus(newest)).toEqual({ chip: 'succeeded', reason: 'Finished in 4s' })
    expect(runChip(newest, subject)).toBe('succeeded')
    expect(outputRunStatus(older)).toEqual({ chip: 'failed', reason: 'RuntimeError: model unreachable\nstderr: …' })
    expect(runChip(older, subject)).toBe('failed')
    expect(runChip(older, job({}))).toBe('failed')
  })

  it('accepts the status prefix however the backend cased or named it', () => {
    const cases = [
      ['ok · Saved', 'succeeded'],
      ['error · Boom', 'failed'],
      ['SUCCEEDED · Saved', 'succeeded'],
      ['FAILED · Boom', 'failed']
    ] as const

    for (const [title, chip] of cases) {
      expect(runChip(run({ title }), job({}))).toBe(chip)
    }

    expect(runChip(run({ title: 'Weekly report · draft' }), job({}))).toBeNull()
  })

  it('reads an older session row the backend retitled, not just the newest execution', () => {
    const older = run({ title: 'CANCELLED · Stopped by the user' })

    expect(runChip(older, job({ latest_execution: { id: 'exec-new', status: 'failed' } }))).toBe('stopped')
  })
})
