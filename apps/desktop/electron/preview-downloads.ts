/**
 * Downloads started inside the in-app browser (`persist:hermes-preview*` guests) wait for the
 * person before anything reaches the Downloads folder.
 *
 * The page there may be driven by the agent, so a link click or a redirect is not consent to save
 * a file. Each download is pointed at an app-private staging file and paused at once; the window
 * hosting that browser gets a review card with the file's name, type, size, the host that serves
 * it and the host it was redirected from. "Save" resumes it and moves the finished file into
 * Downloads under a name that never overwrites; "Discard" cancels it and removes the staged bytes.
 * Files that can run code are flagged on the card and saved only on an explicit "Keep anyway".
 * Nothing here ever opens a download: a saved file can only be shown in the file manager.
 *
 * Only the window that received the card can decide on it, and the guest page never reaches the
 * card (drive_preview acts on the guest page, not the host window). The app's own downloads
 * (`session.defaultSession`, e.g. Save image) keep their existing save dialog.
 */
import { randomUUID } from 'node:crypto'
import fs from 'node:fs'
import path from 'node:path'

import { app, ipcMain, shell } from 'electron'
import type { DownloadItem, IpcMainInvokeEvent, Session, WebContents } from 'electron'

import type { PreviewDownloadAction, PreviewDownloadState, PreviewDownloadView } from './preview-download-types'

export const PREVIEW_DOWNLOAD_CHANNEL = 'hermes:preview-download'
export const PREVIEW_DOWNLOAD_DECIDE = 'hermes:preview-download:decide'
export const PREVIEW_DOWNLOAD_REVEAL = 'hermes:preview-download:reveal'
export const PREVIEW_DOWNLOAD_FORGET = 'hermes:preview-download:forget'

// Programs, installers, scripts, shortcuts and mountable images: opening any of them can run code.
const ACTIVE_EXTENSIONS = new Set([
  'app', 'apk', 'appimage', 'appx', 'appxbundle', 'bash', 'bat', 'bin', 'cmd', 'com', 'command', 'cpl', 'csh',
  'deb', 'desktop', 'dll', 'dmg', 'exe', 'gadget', 'hta', 'img', 'inf', 'ins', 'iso', 'jar', 'js', 'jse', 'ksh',
  'lnk', 'mpkg', 'msc', 'msi', 'msix', 'msixbundle', 'msp', 'pif', 'pkg', 'pl', 'ps1', 'psm1', 'py', 'pyw', 'rb',
  'reg', 'rpm', 'run', 'scf', 'scr', 'sh', 'so', 'tool', 'url', 'vb', 'vbe', 'vbs', 'vhd', 'vhdx', 'workflow',
  'ws', 'wsc', 'wsf', 'wsh', 'xbap', 'zsh'
])

const ACTIVE_MIME = new Set([
  'application/hta',
  'application/java-archive',
  'application/vnd.android.package-archive',
  'application/vnd.debian.binary-package',
  'application/vnd.microsoft.portable-executable',
  'application/x-apple-diskimage',
  'application/x-bat',
  'application/x-elf',
  'application/x-executable',
  'application/x-iso9660-image',
  'application/x-ms-installer',
  'application/x-ms-shortcut',
  'application/x-msdos-program',
  'application/x-msdownload',
  'application/x-msi',
  'application/x-rpm',
  'application/x-sh',
  'application/x-sharedlib',
  'text/x-shellscript'
])

const UNTYPED_MIME = new Set(['', 'application/octet-stream', 'binary/octet-stream'])

/** True when saving `filename` (served as `mimeType`) could hand the person something that runs
 *  code, or when nothing says what it is (no extension and no real type). */
export function isActiveDownload(filename: string, mimeType: string): boolean {
  const extension = path.extname(filename).slice(1).toLowerCase()
  const mime = (mimeType || '').split(';')[0].trim().toLowerCase()

  if (ACTIVE_EXTENSIONS.has(extension) || ACTIVE_MIME.has(mime)) {
    return true
  }

  return !extension && UNTYPED_MIME.has(mime)
}

function hostOf(url: string): string {
  try {
    return new URL(url).host || url
  } catch {
    return url
  }
}

/** The host serving the file and, when a redirect moved it, the host it started from. */
export function downloadSources(urlChain: readonly string[]): { redirectedFrom: null | string; sourceHost: string } {
  const sourceHost = hostOf(urlChain.at(-1) ?? '')
  const firstHost = hostOf(urlChain[0] ?? '')

  return { redirectedFrom: firstHost && firstHost !== sourceHost ? firstHost : null, sourceHost }
}

/** A free path in `dir` for `filename`: `name.ext`, then `name (1).ext`, `name (2).ext`, … */
export function candidateNames(filename: string): (index: number) => string {
  const extension = path.extname(filename)
  const stem = filename.slice(0, filename.length - extension.length) || 'download'

  return index => (index === 0 ? `${stem}${extension}` : `${stem} (${index})${extension}`)
}

const errorCode = (error: unknown) => (error as NodeJS.ErrnoException).code

/** Put `from` at `target` only if nothing is there yet. False when the name is taken. A hard link
 *  refuses an existing target; across filesystems (Downloads on another drive or a network folder)
 *  an exclusive copy does, off the main thread so a large file never stalls the app. */
async function placeAt(from: string, target: string): Promise<boolean> {
  try {
    await fs.promises.link(from, target)

    return true
  } catch (error) {
    if (errorCode(error) === 'EEXIST') {
      return false
    }

    if (!['EXDEV', 'EPERM', 'ENOTSUP'].includes(errorCode(error) ?? '')) {
      throw error
    }
  }

  try {
    await fs.promises.copyFile(from, target, fs.constants.COPYFILE_EXCL)

    return true
  } catch (error) {
    if (errorCode(error) === 'EEXIST') {
      return false
    }

    // The exclusive copy created `target`, so a half-written file there is ours to remove.
    await fs.promises.rm(target, { force: true })
    throw error
  }
}

/** Move `from` into `dir` without ever replacing a file there; resolves to the final path. */
export async function placeWithoutOverwrite(from: string, dir: string, filename: string): Promise<string> {
  const nameAt = candidateNames(path.basename(filename) || 'download')

  for (let index = 0; index < 1000; index += 1) {
    const target = path.join(dir, nameAt(index))

    if (await placeAt(from, target)) {
      await fs.promises.rm(from, { force: true })

      return target
    }
  }

  throw new Error(`no free name for ${filename} in ${dir}`)
}

export interface PreviewDownloadDeps {
  downloadsDir: () => string
  stagingDir: () => string
  reveal: (filePath: string) => void
  registerHandler: (channel: string, handler: (event: IpcMainInvokeEvent, payload: unknown) => unknown) => void
}

interface PendingDownload {
  view: PreviewDownloadView
  /** Dropped once the transfer ends, so a settled card holds no Chromium download. */
  item: DownloadItem | null
  host: WebContents
  stagedPath: string
  stagedComplete: boolean
  savedPath?: string
}

const pending = new Map<string, PendingDownload>()
const reviewedSessions = new WeakSet<Session>()
const watchedHosts = new WeakSet<WebContents>()
let handlersFor: null | PreviewDownloadDeps = null

function electronDeps(): PreviewDownloadDeps {
  return {
    downloadsDir: () => app.getPath('downloads'),
    stagingDir: () => path.join(app.getPath('userData'), 'preview-downloads'),
    reveal: filePath => shell.showItemInFolder(filePath),
    registerHandler: (channel, handler) => ipcMain.handle(channel, handler)
  }
}

function publish(entry: PendingDownload, state: PreviewDownloadState, extra: Partial<PreviewDownloadView> = {}) {
  entry.view = { ...entry.view, ...extra, state }

  if (!entry.host.isDestroyed()) {
    entry.host.send(PREVIEW_DOWNLOAD_CHANNEL, entry.view)
  }
}

async function finishSave(entry: PendingDownload, deps: PreviewDownloadDeps) {
  try {
    entry.savedPath = await placeWithoutOverwrite(entry.stagedPath, deps.downloadsDir(), entry.view.filename)
    publish(entry, 'saved', { savedName: path.basename(entry.savedPath) })
  } catch {
    await fs.promises.rm(entry.stagedPath, { force: true })
    publish(entry, 'failed')
  }
}

function onItemDone(entry: PendingDownload, state: string, deps: PreviewDownloadDeps) {
  entry.item = null

  if (state !== 'completed') {
    fs.rmSync(entry.stagedPath, { force: true })

    if (entry.view.state !== 'discarded') {
      publish(entry, 'failed')
    }

    return
  }

  entry.stagedComplete = true

  // A small file can finish before the pause lands: it stays staged until the person decides.
  if (entry.view.state === 'saving') {
    void finishSave(entry, deps)
  }
}

function decide(entry: PendingDownload, action: PreviewDownloadAction, deps: PreviewDownloadDeps): boolean {
  if (entry.view.state !== 'review') {
    return false
  }

  if (action === 'discard') {
    publish(entry, 'discarded')

    if (entry.stagedComplete) {
      fs.rmSync(entry.stagedPath, { force: true })
    } else {
      entry.item?.cancel()
    }

    return true
  }

  publish(entry, 'saving')

  if (entry.stagedComplete) {
    void finishSave(entry, deps)
  } else {
    entry.item?.resume()
  }

  return true
}

const SETTLED = new Set<PreviewDownloadState>(['discarded', 'failed', 'saved'])

function ownedEntry(event: IpcMainInvokeEvent, payload: unknown): null | PendingDownload {
  const id = typeof (payload as { id?: unknown })?.id === 'string' ? (payload as { id: string }).id : ''
  const entry = pending.get(id)

  // Only the window that received the card may act on it.
  return entry && entry.host.id === event.sender.id ? entry : null
}

function registerHandlers(deps: PreviewDownloadDeps) {
  if (handlersFor) {
    return
  }

  handlersFor = deps
  fs.rmSync(deps.stagingDir(), { force: true, recursive: true })
  deps.registerHandler(PREVIEW_DOWNLOAD_DECIDE, (event, payload) => {
    const entry = ownedEntry(event, payload)
    const action = (payload as { action?: unknown })?.action

    return entry && (action === 'save' || action === 'discard') ? decide(entry, action, deps) : false
  })
  deps.registerHandler(PREVIEW_DOWNLOAD_REVEAL, (event, payload) => {
    const entry = ownedEntry(event, payload)

    if (!entry?.savedPath || !fs.existsSync(entry.savedPath)) {
      return false
    }

    deps.reveal(entry.savedPath)

    return true
  })
  // A dismissed card is forgotten here too, so a long-lived window keeps no settled downloads.
  deps.registerHandler(PREVIEW_DOWNLOAD_FORGET, (event, payload) => {
    const entry = ownedEntry(event, payload)

    if (!entry || !SETTLED.has(entry.view.state)) {
      return false
    }

    pending.delete(entry.view.id)

    return true
  })
}

/** The window is gone, so nobody can answer its cards: undecided downloads are discarded. A save
 *  the person already approved finishes on its own; `finishSave` and `onItemDone` remove its
 *  staged file whichever way it ends, so this never pulls the source out from under a copy. */
function discardForHost(host: WebContents) {
  for (const [id, entry] of pending) {
    if (entry.host === host) {
      pending.delete(id)

      if (entry.view.state === 'review') {
        entry.view = { ...entry.view, state: 'discarded' }
        entry.item?.cancel()
        fs.rmSync(entry.stagedPath, { force: true })
      }
    }
  }
}

function stage(item: DownloadItem, guest: WebContents, host: WebContents, deps: PreviewDownloadDeps) {
  const id = randomUUID()
  const filename = path.basename(item.getFilename() || 'download')
  const mimeType = item.getMimeType() || ''
  const stagingDir = deps.stagingDir()

  fs.mkdirSync(stagingDir, { mode: 0o700, recursive: true })
  const stagedPath = path.join(stagingDir, `${id}.part`)

  item.setSavePath(stagedPath)
  item.pause()

  const entry: PendingDownload = {
    host,
    item,
    stagedComplete: false,
    stagedPath,
    view: {
      active: isActiveDownload(filename, mimeType),
      filename,
      guestId: guest.id,
      id,
      mimeType,
      state: 'review',
      totalBytes: Math.max(0, item.getTotalBytes() || 0),
      ...downloadSources(item.getURLChain?.() ?? [item.getURL()])
    }
  }

  pending.set(id, entry)
  item.once('done', (_event, state) => onItemDone(entry, state, deps))

  if (!watchedHosts.has(host)) {
    watchedHosts.add(host)
    host.once('destroyed', () => discardForHost(host))
  }

  publish(entry, 'review')
}

/** Hold every download a preview guest in `session` starts until its window's person decides. */
export function installPreviewDownloadReview(session: Session, deps: PreviewDownloadDeps = electronDeps()): Session {
  if (reviewedSessions.has(session)) {
    return session
  }

  reviewedSessions.add(session)
  registerHandlers(deps)
  session.on('will-download', (event, item, guest) => {
    const host = guest?.hostWebContents

    if (!host || host.isDestroyed()) {
      // No window to ask: nothing is saved.
      event.preventDefault()

      return
    }

    stage(item, guest, host, handlersFor ?? deps)
  })

  return session
}
