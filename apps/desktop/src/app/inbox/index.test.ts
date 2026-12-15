import { beforeEach, describe, expect, it } from 'vitest'

import type { InboxItem } from '@/store/inbox'
import { $cronRunReadOnlyVerdicts, isCronRunReadOnly } from '@/store/read-only-transcript'

import { openCronRun } from '../cron/open-cron-run'

import { inboxRun } from './open-inbox-alert'

const item = (over: Partial<InboxItem> = {}): InboxItem => ({
  delivered_at: 1_800_000_000,
  job_id: 'job-1',
  job_name: 'Stretch',
  preview: 'Time to stretch',
  running: false,
  session_id: 'local-run-1',
  unread: true,
  ...over
})

beforeEach(() => {
  $cronRunReadOnlyVerdicts.set(new Map())
})

describe('opening an Inbox item', () => {
  it('opens a still-running item view-only: the server continues only a finished run', () => {
    const opened: string[] = []

    openCronRun(inboxRun(item({ running: true }), 'default'), id => opened.push(id))

    expect(opened).toEqual(['local-run-1'])
    expect(isCronRunReadOnly('local-run-1')).toBe(true)
  })

  it('opens a finished item writable, so the first reply continues it', () => {
    openCronRun(inboxRun(item(), 'default'), () => {})

    expect(isCronRunReadOnly('local-run-1')).toBe(false)
  })
})
