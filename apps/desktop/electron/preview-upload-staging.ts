// Files the person staged for the in-app Browser, and the consent to send each one to one site.
//
// The agent never names a path: it sees only the short-lived ids of files the person picked here
// (a native open dialog the main process raises itself), and can ask to put one into a file input.
// Every transfer re-reads the file and needs a consent bound to the exact bytes (sha256), their
// size and the page's origin. A file edited after staging is dropped and must be staged again; a
// different site, or different bytes, needs a new yes.

import { createHash, randomUUID } from 'node:crypto'
import path from 'node:path'

export const STAGE_TTL_MS = 10 * 60_000
export const MAX_STAGED_BYTES = 25 * 1024 * 1024
const CONSENT_TTL_MS = 2 * 60_000

export interface StagedFileView {
  expiresInS: number
  id: string
  name: string
  size: number
}

export interface UploadConsentRequest {
  name: string
  origin: string
  sha256: string
  size: number
  token: string
}

export type PrepareResult =
  | { status: 'unknown' }
  | { status: 'changed'; name: string }
  | { status: 'bad-origin' }
  | { status: 'consent'; request: UploadConsentRequest }
  | { status: 'ready'; data: string; name: string; origin: string; size: number }

interface Staged {
  expiresAt: number
  id: string
  name: string
  path: string
  sha256: string
  size: number
}

export interface StagingDeps {
  now?: () => number
  readFile: (file: string) => Promise<Buffer>
}

const digest = (bytes: Buffer) => createHash('sha256').update(bytes).digest('hex')

/** `https://host[:port]` for a web page, null for anything a file must never be sent to. */
export function uploadOrigin(url: string): string | null {
  try {
    const parsed = new URL(url)

    return parsed.protocol === 'https:' || parsed.protocol === 'http:' ? parsed.origin : null
  } catch {
    return null
  }
}

export function createUploadStaging(deps: StagingDeps) {
  const now = deps.now ?? Date.now
  const staged = new Map<string, Staged>()
  // token -> what the person is being asked about; consent key -> expiry of an unused yes.
  const asked = new Map<string, { at: number; key: string }>()
  const granted = new Map<string, number>()
  const keyOf = (sha256: string, size: number, origin: string) => `${sha256}:${size}:${origin}`

  const live = (id: string) => {
    const entry = staged.get(id)

    if (entry && entry.expiresAt <= now()) {
      staged.delete(id)

      return undefined
    }

    return entry
  }

  return {
    /** Stage files the person just picked in the native dialog. */
    async stage(paths: readonly string[]): Promise<{ staged: StagedFileView[]; refused: string[] }> {
      const refused: string[] = []

      for (const file of paths) {
        const bytes = await deps.readFile(file).catch(() => null)

        if (!bytes || bytes.length > MAX_STAGED_BYTES) {
          refused.push(path.basename(file))
          continue
        }

        const id = `f-${randomUUID().slice(0, 8)}`
        staged.set(id, {
          expiresAt: now() + STAGE_TTL_MS,
          id,
          name: path.basename(file),
          path: file,
          sha256: digest(bytes),
          size: bytes.length
        })
      }

      return { refused, staged: this.list() }
    },

    list(): StagedFileView[] {
      return [...staged.keys()]
        .map(live)
        .filter((entry): entry is Staged => Boolean(entry))
        .map(({ expiresAt, id, name, size }) => ({ expiresInS: Math.ceil((expiresAt - now()) / 1000), id, name, size }))
    },

    remove(id: string) {
      staged.delete(id)
    },

    /** Re-read the staged file and decide whether these exact bytes may go to `origin` now. */
    async prepare(id: string, pageUrl: string): Promise<PrepareResult> {
      const entry = live(id)

      if (!entry) {
        return { status: 'unknown' }
      }

      const origin = uploadOrigin(pageUrl)

      if (!origin) {
        return { status: 'bad-origin' }
      }

      const bytes = await deps.readFile(entry.path).catch(() => null)

      if (!bytes || bytes.length !== entry.size || digest(bytes) !== entry.sha256) {
        staged.delete(id)

        return { name: entry.name, status: 'changed' }
      }

      const key = keyOf(entry.sha256, entry.size, origin)
      const until = granted.get(key)

      if (until === undefined || until <= now()) {
        granted.delete(key)
        const token = randomUUID()
        asked.set(token, { at: now(), key })

        return {
          request: { name: entry.name, origin, sha256: entry.sha256, size: entry.size, token },
          status: 'consent'
        }
      }

      // One yes, one transfer: the next upload of this file asks again.
      granted.delete(key)

      return { data: bytes.toString('base64'), name: entry.name, origin, size: entry.size, status: 'ready' }
    },

    /** The person's answer to one consent request. */
    answer(token: string, approve: boolean) {
      const pending = asked.get(token)
      asked.delete(token)

      if (approve && pending && pending.at + CONSENT_TTL_MS > now()) {
        granted.set(pending.key, now() + CONSENT_TTL_MS)
      }
    }
  }
}

export type UploadStaging = ReturnType<typeof createUploadStaging>

interface UploadIpcDeps {
  dialog: { showOpenDialog: (window: any, options: any) => Promise<{ canceled: boolean; filePaths: string[] }> }
  ipcMain: { handle: (channel: string, listener: (event: unknown, ...args: any[]) => unknown) => void }
  window: () => unknown
}

/** The renderer can ask the person to pick files, but can never hand the staging list a path. */
export function registerPreviewUploadIpc(staging: UploadStaging, { dialog, ipcMain, window }: UploadIpcDeps) {
  ipcMain.handle('hermes:previewUploads:pick', async (_event, title?: unknown) => {
    const picked = await dialog.showOpenDialog(window() ?? undefined, {
      properties: ['openFile', 'multiSelections'],
      title: typeof title === 'string' ? title : undefined
    })

    return picked.canceled ? { refused: [], staged: staging.list() } : staging.stage(picked.filePaths)
  })
  ipcMain.handle('hermes:previewUploads:list', () => staging.list())
  ipcMain.handle('hermes:previewUploads:remove', (_event, id: unknown) => staging.remove(String(id)))
  ipcMain.handle('hermes:previewUploads:prepare', (_event, id: unknown, url: unknown) =>
    staging.prepare(String(id), String(url))
  )
  ipcMain.handle('hermes:previewUploads:answer', (_event, token: unknown, approve: unknown) =>
    staging.answer(String(token), approve === true)
  )
}
