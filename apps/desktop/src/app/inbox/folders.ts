import type { InboxItem } from '@/store/inbox'

/** One folder of the Inbox: a scheduled job and every result it filed, newest first. */
export interface InboxFolder {
  id: string
  /** The job's display name, from its newest result. */
  label: string
  items: InboxItem[]
  unread: number
}

/** Folders, most recently delivered first. The list is already newest-first, so a folder's
 *  position is the position of its newest item and its own items keep that order. */
export function inboxFolders(items: InboxItem[]): InboxFolder[] {
  const byJob = new Map<string, InboxFolder>()

  for (const item of items) {
    const folder = byJob.get(item.job_id)

    if (folder) {
      folder.items.push(item)
      folder.unread += item.unread ? 1 : 0
    } else {
      byJob.set(item.job_id, { id: item.job_id, label: item.job_name, items: [item], unread: item.unread ? 1 : 0 })
    }
  }

  return [...byJob.values()]
}

/** The items one folder holds; `null` (the "All" tab) keeps every item. */
export function itemsInFolder(items: InboxItem[], folderId: null | string): InboxItem[] {
  return folderId === null ? items : items.filter(item => item.job_id === folderId)
}
