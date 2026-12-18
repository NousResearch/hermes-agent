// Quick Entry file staging. A file dropped on the quick window stays a LOCAL
// path held here, behind an owner-bound handle; nothing is uploaded until the
// user sends. Dismissing the window, removing the chip or a send that fails
// validation uploads nothing. At send the path is checked again, so a file
// that was moved or deleted after the drop is named instead of half-sent.

import path from 'node:path'

export const QUICK_ENTRY_MAX_FILES = 10

export interface QuickEntryStagedFile {
  id: string
  label: string
}

export interface QuickEntryFileStat {
  isFile: boolean
}

export interface QuickEntryStagedPath {
  label: string
  path: string
}

export function createQuickEntryFileStage(options: {
  stat: (file: string) => Promise<null | QuickEntryFileStat>
  newId?: () => string
}) {
  const owners = new Map<number, Map<string, QuickEntryStagedPath>>()
  let sequence = 0
  const newId = options.newId ?? (() => `qf-${Date.now().toString(36)}-${++sequence}`)

  const heldCount = (owner: number) => owners.get(owner)?.size ?? 0

  async function readable(file: string) {
    const stat = await options.stat(file).catch(() => null)

    return stat?.isFile === true
  }

  return {
    /** Hold a dropped file for this window. Only absolute paths to existing
     *  regular files are accepted; the renderer never learns anything new. */
    async stage(owner: number, raw: unknown): Promise<null | QuickEntryStagedFile> {
      if (typeof raw !== 'string' || !raw || raw.length > 4096 || raw.includes('\0') || !path.isAbsolute(raw)) {
        return null
      }

      // Share a map across concurrent drops. Clearing the window detaches this
      // exact map, so a late stat cannot publish into a replacement renderer.
      const files = owners.get(owner) ?? new Map<string, QuickEntryStagedPath>()
      owners.set(owner, files)
      if (files.size >= QUICK_ENTRY_MAX_FILES || !(await readable(raw))) {
        return null
      }

      if (owners.get(owner) !== files || files.size >= QUICK_ENTRY_MAX_FILES) {
        return null
      }

      for (const [id, entry] of files) {
        if (entry.path === raw) {
          return { id, label: entry.label }
        }
      }

      const id = newId()
      const label = path.basename(raw)
      files.set(id, { label, path: raw })

      return { id, label }
    },
    release(owner: number, id: unknown) {
      if (typeof id === 'string') {
        owners.get(owner)?.delete(id)
      }
    },
    clear(owner: number) {
      owners.delete(owner)
    },
    /** Resolve handles at send. Every file must still exist; otherwise the
     *  labels of the missing ones come back and nothing is resolved. Handles
     *  stay held, so the draft can be fixed and sent again. */
    async claim(
      owner: number,
      ids: unknown
    ): Promise<{ files: QuickEntryStagedPath[] } | { expired: true } | { missing: string[] }> {
      const files = owners.get(owner)

      if (!Array.isArray(ids) || ids.length > QUICK_ENTRY_MAX_FILES) {
        return { expired: true }
      }

      const resolved: QuickEntryStagedPath[] = []

      for (const id of ids) {
        const entry = typeof id === 'string' ? files?.get(id) : undefined

        if (!entry) {
          return { expired: true }
        }

        resolved.push(entry)
      }

      const missing: string[] = []

      for (const entry of resolved) {
        if (!(await readable(entry.path))) {
          missing.push(entry.label)
        }
      }

      if (owners.get(owner) !== files) {
        return { expired: true }
      }

      return missing.length ? { missing } : { files: resolved }
    },
    heldCount
  }
}
