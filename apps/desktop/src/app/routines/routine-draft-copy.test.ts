import { describe, expect, it } from 'vitest'

import type { CronJob } from '@/hermes'

import { cronModelChoiceValue } from '../cron/cron-job-model'

import { copyBlocked, copyPayload, draftFromJob, failureOnlyTargets, MODEL_DEFAULT } from './routine-draft'

const NOW = new Date(2026, 10, 12, 12, 0).getTime()

// A routine as the store lists it, with every field a copy to another machine can carry.
const stored = {
  base_url: 'https://llm.example.test/v1',
  catch_up: false,
  context_from: ['self'],
  deliver: 'telegram',
  enabled: true,
  enabled_toolsets: [],
  failure_deliver: 'local',
  grace_minutes: 0,
  id: 'd92f05770964',
  model: 'm-large',
  name: 'Weekly review',
  profile: 'default',
  prompt: 'Summarize what I shipped.',
  provider: 'custom',
  reasoning_effort: 'high',
  repeat: { completed: 2, times: 10 },
  schedule: { expr: '0 16 * * 5', kind: 'cron' },
  skills: ['notes'],
  state: 'scheduled',
  timezone: 'Asia/Tokyo',
  wrap_response: false
} as CronJob

describe('copying a routine to another machine', () => {
  it('carries every field that means the same there, local failure reports included', () => {
    expect(copyPayload(draftFromJob(stored, NOW), stored)).toEqual({
      base_url: 'https://llm.example.test/v1',
      catch_up: false,
      context_from: ['self'],
      deliver: 'telegram',
      enabled_toolsets: [],
      failure_deliver: 'local',
      grace_minutes: 0,
      model: 'm-large',
      name: 'Weekly review',
      prompt: 'Summarize what I shipped.',
      provider: 'custom',
      reasoning_effort: 'high',
      repeat: 10,
      schedule: '0 16 * * 5',
      skills: ['notes'],
      timezone: 'Asia/Tokyo',
      wrap_response: false
    })
  })

  it('keeps an untouched one-shot instant verbatim, and sends a changed one as composed', () => {
    const once = { ...stored, schedule: { kind: 'once', run_at: '2026-11-14T09:30:45+09:00' } } as CronJob
    const draft = draftFromJob(once, NOW)

    expect(copyPayload(draft, once)).toMatchObject({ schedule: '2026-11-14T09:30:45+09:00', timezone: 'Asia/Tokyo' })
    expect(copyPayload(draft, once)).not.toHaveProperty('grace_minutes')
    expect(copyPayload({ ...draft, pick: { ...draft.pick!, time: '07:00' } }, once).schedule).not.toBe(
      '2026-11-14T09:30:45+09:00'
    )
  })

  it('keeps the catch-up window only while the copy stays a cron cadence', () => {
    const draft = draftFromJob(stored, NOW)

    expect(copyPayload({ ...draft, pick: { ...draft.pick!, frequency: 'daily', time: '07:00' } }, stored)).toMatchObject({
      grace_minutes: 0,
      schedule: '0 7 * * *'
    })
    expect(copyPayload({ ...draft, pick: { ...draft.pick!, frequency: 'once' } }, stored)).not.toHaveProperty(
      'grace_minutes'
    )
  })

  it('drops the endpoint with the model it belongs to, and names failure-only channels to check', () => {
    const draft = { ...draftFromJob(stored, NOW), model: MODEL_DEFAULT }

    expect(copyPayload(draft, stored)).not.toHaveProperty('base_url')
    expect(copyPayload({ ...draft, model: cronModelChoiceValue('other', 'm-large') }, stored)).not.toHaveProperty(
      'base_url'
    )
    expect(failureOnlyTargets(draft, stored)).toEqual([])
    expect(failureOnlyTargets({ ...draft, deliver: 'local' }, { ...stored, failure_deliver: 'telegram,discord' })).toEqual([
      'telegram',
      'discord'
    ])
  })

  it('refuses a routine whose runs depend on a script or monitor on this machine', () => {
    for (const extra of [{ script: 'check.sh' }, { monitor_script: 'probe.py' }, { monitor_url: 'https://status.test' }]) {
      const job = { ...stored, ...extra } as CronJob

      expect(copyBlocked(job)).toBe(true)
      expect(() => copyPayload(draftFromJob(job, NOW), job)).toThrow()
    }

    expect(copyBlocked(stored)).toBe(false)
  })
})
