import { describe, expect, it } from 'vitest'

import type { CronJob, CronRunRow } from '@/hermes'

import {
  deliveryTargets,
  filterRoutines,
  groupRoutines,
  neighbourInList,
  outputRunStatus,
  remembersLastRun,
  routineGroup,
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

describe('a fire the pre-run check refused', () => {
  const blocked = '[blocked_config] needs laptop-rig00001, but it has not connected to this Hermes since it started'

  it('is Blocked, not Failed, on the routine and in its history, and still needs attention', () => {
    const subject = job({ failure_streak: 1, last_error: blocked, last_status: 'blocked_config' })
    const row = (title: string) => ({ ended_at: 10, id: 'r', source: 'cron_output', title }) as CronRunRow

    expect(routineIssue(subject, NOW)).toBe('blocked')
    expect(routineStatus(subject, false, NOW)).toBe('blocked')
    expect(routineGroup(subject, NOW)).toBe('attention')
    expect(runChip(row(`FAILED · ${blocked}`), subject)).toBe('blocked')
    expect(runChip(row('BLOCKED CONFIG · needs laptop-rig00001'), subject)).toBe('blocked')
    // A run that really failed keeps its verdict.
    expect(runChip(row('FAILED · Script exited with code 1'), subject)).toBe('failed')
    expect(routineIssue(job({ last_status: 'error' }), NOW)).toBe('failed')
  })

  it("reads each run session's own execution, never the job's newest status", () => {
    const subject = job({ last_error: blocked, last_status: 'blocked_config' })

    const session = (id: string, outcome: CronRunRow['execution_outcome']) =>
      ({ cron_execution_id: id, ended_at: 10, execution_outcome: outcome, id, source: 'cron', title: null }) as CronRunRow

    // The shape the real refused fire lands in: a cron session, no status title, its execution failed + suppressed.
    expect(runChip(session('e3', { blocked: true, delivery_outcome: 'suppressed', status: 'failed' }), subject)).toBe('blocked')
    const latest = { latest_execution: { error: blocked, id: 'e3', status: 'failed' } }
    expect(runChip(session('e3', undefined), latest)).toBe('blocked')
    expect(runChip(session('e2', undefined), latest)).toBeNull()
    // An older real failure under the same now-blocked routine stays Failed; an older success stays Succeeded.
    expect(runChip(session('e2', { delivery_outcome: 'suppressed', status: 'failed' }), subject)).toBe('failed')
    expect(runChip(session('e1', { status: 'completed' }), subject)).toBe('succeeded')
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
  const run = (patch: Partial<CronRunRow>) => ({ ended_at: 10, id: 'r', source: 'cron', ...patch }) as CronRunRow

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

  it('uses each older run’s matched outcome instead of the newest attempt or a status-shaped chat title', () => {
    const subject = job({ latest_execution: { id: 'exec-new', status: 'completed' } })

    expect(
      runChip(
        run({
          cron_execution_id: 'exec-old-failed',
          execution_outcome: { status: 'failed' },
          title: 'COMPLETED · a misleading chat title'
        }),
        subject
      )
    ).toBe('failed')
    expect(
      runChip(
        run({
          cron_execution_id: 'exec-old-delivery',
          execution_outcome: { delivery_outcome: 'failed', status: 'completed' },
          title: 'Older chat'
        }),
        subject
      )
    ).toBe('delivery')
    expect(
      runChip(
        run({
          cron_execution_id: 'exec-old-completed',
          execution_outcome: { status: 'completed' },
          title: 'Older successful chat'
        }),
        subject
      )
    ).toBe('succeeded')
  })

  it('keeps a same-attempt delivery failure when either the row or the job refreshed first', () => {
    const queued = { delivery_outcome: 'queued', status: 'completed' }
    const failed = { delivery_outcome: 'failed', status: 'completed' }
    const chip = (outcome: typeof queued, latest: NonNullable<CronJob['latest_execution']>) =>
      runChip(run({ cron_execution_id: 'exec-1', execution_outcome: outcome }), job({ latest_execution: latest }))

    expect(chip(queued, { ...failed, id: 'exec-1' })).toBe('delivery')
    expect(chip(failed, { ...queued, id: 'exec-1' })).toBe('delivery')
    expect(chip(failed, { id: 'exec-1', status: 'running' })).toBe('delivery')
    expect(chip(queued, { ...failed, id: 'exec-2' })).toBe('succeeded')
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
