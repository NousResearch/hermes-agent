import { describe, expect, it } from 'vitest'

import type { InboxItem } from '@/store/inbox'

import { inboxFolders, itemsInFolder } from './folders'

const item = (id: string, job: string, over: Partial<InboxItem> = {}): InboxItem => ({
  delivered_at: 1_800_000_000,
  job_id: job,
  job_name: `Job ${job}`,
  preview: `result ${id}`,
  running: false,
  session_id: id,
  unread: false,
  ...over
})

// Newest first, as `inbox.list` delivers it.
const listed = [
  item('a2', 'alpha', { unread: true }),
  item('b1', 'beta'),
  item('a1', 'alpha'),
  item('c1', 'gamma', { unread: true }),
  item('a0', 'alpha', { unread: true })
]

describe('inbox folders', () => {
  it('groups one folder per job, ordered by its newest result, keeping each folder newest-first', () => {
    const folders = inboxFolders(listed)

    expect(folders.map(folder => folder.id)).toEqual(['alpha', 'beta', 'gamma'])
    expect(folders[0].items.map(entry => entry.session_id)).toEqual(['a2', 'a1', 'a0'])
    expect(folders[0].label).toBe('Job alpha')
  })

  it('counts only the folder’s own unread results', () => {
    const folders = inboxFolders(listed)

    expect(folders.map(folder => folder.unread)).toEqual([2, 0, 1])
  })

  it('shows every result on the All tab and only one job’s inside a folder', () => {
    expect(itemsInFolder(listed, null)).toHaveLength(5)
    expect(itemsInFolder(listed, 'alpha').map(entry => entry.session_id)).toEqual(['a2', 'a1', 'a0'])
    expect(itemsInFolder(listed, 'missing')).toEqual([])
  })

  it('keeps an empty Inbox empty rather than inventing a folder', () => {
    expect(inboxFolders([])).toEqual([])
  })
})
