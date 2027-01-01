import type { LibraryItemRow } from '@/api/library-items'

const KINDS: Array<[LibraryItemRow['kind'], RegExp]> = [
  ['image', /\.(?:png|jpe?g|gif|webp|svg)$/i],
  ['video', /\.(?:mp4|mov|webm)$/i],
  ['document', /\.(?:pdf|md|txt|csv|tsv|html?|docx?)$/i]
]

/** One row of the gateway's list (`GET /api/profiles/library-items`) for a test: the file at `value`, made in
 *  the chat the other fields name. The kind follows the file's ending, as the gateway's does. */
export function libraryRow(value: string, row: Partial<LibraryItemRow> = {}): LibraryItemRow {
  return {
    kind: KINDS.find(([, ending]) => ending.test(value))?.[0] ?? 'file',
    last_active: 10,
    message_id: 1,
    profile: 'default',
    session_id: 'chat',
    session_title: 'Chat',
    timestamp: 1000,
    value,
    ...row
  }
}
