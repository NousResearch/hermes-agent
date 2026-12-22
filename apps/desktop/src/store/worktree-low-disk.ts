// A worktree refused for a nearly full disk, from either path that creates one:
// Electron (electron/worktree-disk-space.ts) rejects with
// "worktree_low_disk: {detail}", the REST mirror (hermes_cli/web_git.py) with
// HTTP "507: {"detail": {...}}". ipcRenderer.invoke keeps only the message
// ("Error invoking remote method …: Error: …"), so both are read from the JSON
// after the first "{". The user decides: create it anyway, or cancel.
import { translateNow } from '@/i18n'
import { confirm } from '@/store/confirm'

export interface WorktreeLowDisk {
  code: 'worktree_low_disk'
  path: string
  free_bytes: number
  need_bytes: number
}

const isRecord = (value: unknown): value is Record<string, unknown> =>
  Boolean(value) && typeof value === 'object' && !Array.isArray(value)

function jsonTail(message: string): unknown {
  const start = message.indexOf('{')

  if (start < 0) {
    return null
  }

  try {
    return JSON.parse(message.slice(start))
  } catch {
    return null
  }
}

/** The structured detail an error from either git path carries, or null when it is not *code*. */
export function gitRefusalOf(error: unknown, code: string): null | Record<string, unknown> {
  const parsed = jsonTail(error instanceof Error ? error.message : String(error ?? ''))
  const detail = isRecord(parsed) && isRecord(parsed.detail) ? parsed.detail : parsed

  return isRecord(detail) && detail.code === code ? detail : null
}

/** The refusal an error carries, or null for any other failure. */
export function worktreeLowDiskOf(error: unknown): null | WorktreeLowDisk {
  const detail = gitRefusalOf(error, 'worktree_low_disk')

  return detail &&
    typeof detail.free_bytes === 'number' &&
    typeof detail.need_bytes === 'number'
    ? (detail as unknown as WorktreeLowDisk)
    : null
}

function formatBytes(bytes: number): string {
  const gb = bytes / 1024 ** 3

  return gb >= 1 ? `${gb.toFixed(1)} GB` : `${Math.max(0, Math.round(bytes / 1024 ** 2))} MB`
}

/** Ask whether to create the worktree anyway. `retry` re-sends the same request
 *  with `ignoreDiskSpace: true`; its result is returned, or null on Cancel. */
export async function confirmLowDiskRetry<T>(refusal: WorktreeLowDisk, retry: () => Promise<T>): Promise<null | T> {
  const free = formatBytes(refusal.free_bytes)
  const need = formatBytes(refusal.need_bytes)
  let created: null | T = null

  const accepted = await confirm({
    title: translateNow('sidebar.projects.lowDiskTitle'),
    description: translateNow('sidebar.projects.lowDiskBody', free, need),
    details: [
      { label: translateNow('sidebar.projects.lowDiskFree'), value: free },
      { label: translateNow('sidebar.projects.lowDiskNeeded'), value: need },
      { label: translateNow('sidebar.projects.lowDiskRepo'), value: refusal.path }
    ],
    confirmLabel: translateNow('sidebar.projects.lowDiskCreateAnyway'),
    busyLabel: translateNow('sidebar.projects.lowDiskCreating'),
    cancelLabel: translateNow('common.cancel'),
    onConfirm: async () => {
      created = await retry()
    }
  })

  return accepted ? created : null
}
