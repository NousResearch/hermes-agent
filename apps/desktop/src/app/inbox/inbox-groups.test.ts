import { expect, it } from 'vitest'

import type { InboxRow } from '@/store/inbox'

import { foldedCounts, groupInboxResults } from './inbox-groups'

const row = (id: string, job: string, over: Partial<InboxRow> = {}): InboxRow => ({
  connectionId: 'local',
  delivered_at: 0,
  job_id: job,
  job_name: job,
  key: id,
  preview: '',
  profile: 'default',
  running: false,
  session_id: id,
  unread: false,
  ...over
})

it.each<[string, InboxRow[], string[][]]>([
  ['nothing', [], []],
  [
    'one card per routine, ordered by its newest result',
    [row('a1', 'a'), row('b1', 'b'), row('a2', 'a'), row('c1', 'c'), row('b2', 'b')],
    [['a1', 'a2'], ['b1', 'b2'], ['c1']]
  ],
  [
    'the same job id on another agent or machine is another routine',
    [row('1', 'a'), row('2', 'a', { profile: 'work' }), row('3', 'a', { connectionId: 'lab' }), row('4', 'a')],
    [['1', '4'], ['2'], ['3']]
  ],
  ['results without a job id never group', [row('1', ''), row('2', '')], [['1'], ['2']]]
])('groups %s', (_, items, expected) => {
  const groups = groupInboxResults(items)

  expect(groups.map(group => group.results.map(item => item.session_id))).toEqual(expected)
  expect(new Set(groups.map(group => group.key)).size).toBe(groups.length)
})

it('counts the unread, failed and running results a closed fold hides', () => {
  const older = [
    row('1', 'a', { failed: true, unread: true }),
    row('2', 'a', { failed: true, preview: 'No credits.' }),
    row('3', 'a', { running: true, unread: true }),
    // A report that only reads like a notice; an older gateway says nothing about failure.
    row('4', 'a', { preview: '⚠️ Cron jobs on staging are overdue. Production is healthy.' })
  ]

  expect(foldedCounts(older)).toEqual({ failed: 2, running: 1, unread: 2 })
})
