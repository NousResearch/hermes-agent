import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { domainToUnicode } from 'node:url'

import type { Session, WebContents } from 'electron'

import { pathKind } from './fs-probes'
import { resolveRequestedPathForIpc, sensitiveFileBlockReason, sensitiveHermesHomes } from './hardening'

/** Where a preview tab's committed `file://` document lives. `file` is null for a directory listing. */
export interface PreviewFilePin {
  file: null | string
  fileOnly: boolean
  root: string
}

/**
 * Whether a preview guest may load the local file at `target` (already realpath'd, null when it
 * does not resolve or was requested by a credential name). Top-level loads may open any non-sensitive file; everything else the page
 * pulls in (subresources, subframes, fetch/XHR) must sit inside the folder of the document the
 * tab committed, or be that very document when the folder is a shared one (`fileOnly`).
 */
export function previewFileVerdict(
  target: null | string,
  resourceType: string,
  pin: PreviewFilePin | undefined,
  platform: NodeJS.Platform = process.platform
): boolean {
  if (!target || sensitiveFileBlockReason(target)) {
    return false
  }

  if (resourceType === 'mainFrame') {
    return true
  }

  if (!pin) {
    return false
  }

  return pin.fileOnly ? target === pin.file : pathIsWithin(target, pin.root, platform)
}

/**
 * Whether a subresource names a `file://` host other than the one its document was opened from.
 * Windows reads such a URL from a network share, and merely resolving it contacts that host (and
 * offers the user's sign-in) before any folder check could refuse it, so it is refused unresolved.
 * A tab's first page may come from a share (the user's choice), but a tab already showing a `file://`
 * document cannot navigate itself onto a share on another host: that top-level load is refused too.
 */
export function fileUrlHostOutsidePin(url: string, resourceType: string, pin: PreviewFilePin | undefined): boolean {
  if (resourceType === 'mainFrame' && !pin) {
    return false
  }

  let host: string

  try {
    host = domainToUnicode(new URL(url).hostname).toLowerCase()
  } catch {
    return true
  }

  // A pin root on a share is `\\host\share\...` (realpath output); any other root has no host.
  const pinHost = pin?.root.startsWith('\\\\') ? pin.root.slice(2).split('\\', 1)[0].toLowerCase() : ''

  // Leaving a share for a local file contacts no host; that top-level load is judged as usual.
  return host !== pinHost && !(resourceType === 'mainFrame' && !host)
}

// Both sides are fs.promises.realpath output (OS native realpath): absolute, normalized and in the
// on-disk case (canonical case on macOS and Windows), so names compare exactly and are never trimmed or folded.
function pathIsWithin(target: string, root: string, platform: NodeJS.Platform): boolean {
  const separator = platform === 'win32' ? '\\' : '/'

  return target === root || target.startsWith(root.endsWith(separator) ? root : root + separator)
}

// The requested name is checked as well as the real path (the IPC reader does both): a
// `.env` symlink pointing at an innocuously named file must not lose its name.
async function realLocalPath(value: string): Promise<null | string> {
  try {
    const requested = resolveRequestedPathForIpc(value, { purpose: 'Preview file load' })

    return sensitiveFileBlockReason(requested) ? null : await fs.promises.realpath(requested)
  } catch {
    return null
  }
}

// Folders that hold unrelated files side by side: a page opened from one of them may load
// only itself, or it could read its neighbours (the whole home folder, other tasks' temp files).
// Anywhere inside a Hermes or profile home counts: chat attachments, uploads, gateway media
// caches and tool output share flat folders across chats, and nothing there needs a sibling.
async function isSharedFolder(root: string): Promise<boolean> {
  // no-tmp: ok — the system temp folder stays shared even when TMPDIR points at Hermes scratch.
  const folders = [os.homedir(), os.tmpdir(), ...(process.platform === 'win32' ? [] : ['/tmp'])]
  const hermesHomes = [...sensitiveHermesHomes()]

  const [resolvedFolders, homeLists] = await Promise.all([
    Promise.all(folders.map(realFolder)),
    Promise.all(
      hermesHomes.map(async home => {
        let profiles: string[] = []

        try {
          profiles = (await fs.promises.readdir(path.join(home, 'profiles'))).map(name =>
            path.join(home, 'profiles', name)
          )
        } catch {
          // No profiles directory.
        }

        return [home, ...profiles]
      })
    )
  ])

  if (resolvedFolders.includes(root)) {
    return true
  }

  const resolvedHomes = await Promise.all(homeLists.flat().map(realFolder))

  return resolvedHomes.some(home => home !== null && pathIsWithin(root, home, process.platform))
}

// These folders come from the app, not from a page: resolve them as they are on disk, without the
// request parser (which trims, so a home named with a trailing space would never match). An empty
// value (HOME set to '') names no folder; resolving it would pick the working directory.
async function realFolder(folder: string): Promise<null | string> {
  if (!folder) {
    return null
  }

  const fallback = path.resolve(folder)

  try {
    return await fs.promises.realpath(folder)
  } catch {
    return fallback
  }
}

/** The pin for a committed main-frame URL; null for non-file pages and files that no longer resolve. */
export async function previewFilePinFor(url: string): Promise<null | PreviewFilePin> {
  const real = /^file:/i.test(url) ? await realLocalPath(url) : null

  if (!real) {
    return null
  }

  const file = (await pathKind(real)) === 'directory' ? null : real
  const root = file ? path.dirname(real) : real
  const shared = path.parse(root).root === root || (await isSharedFolder(root))

  return { file, fileOnly: shared, root }
}

interface GuestPinState {
  gen: number
  pending: Promise<void> | undefined
  pin: PreviewFilePin | undefined
  wake: (() => void) | undefined
}

const gatedSessions = new WeakSet<Session>()
const guestPins = new Map<number, GuestPinState>()

function settlePending(state: GuestPinState): void {
  const wake = state.wake
  state.pending = undefined
  state.wake = undefined
  wake?.()
}

// The pin moves only on a cross-document commit. `did-navigate-in-page` (history.pushState)
// is ignored on purpose: a page can push any file:// URL, so its current URL never sets the root.
function trackPreviewGuest(guest: WebContents): GuestPinState {
  const id = guest.id
  const existing = guestPins.get(id)

  if (existing) {
    return existing
  }

  const state: GuestPinState = { gen: 0, pending: undefined, pin: undefined, wake: undefined }
  guestPins.set(id, state)

  const onNavigate = (_event: unknown, url: string) => {
    state.gen += 1
    const gen = state.gen
    state.pin = undefined
    settlePending(state)

    if (!/^file:/i.test(url)) {
      return
    }

    const pending = new Promise<void>(resolve => {
      state.wake = resolve
    })
    state.pending = pending

    void previewFilePinFor(url)
      .catch(() => null)
      .then(pin => {
        if (guestPins.get(id) !== state || state.gen !== gen) {
          return
        }

        state.pin = pin ?? undefined
        settlePending(state)
      })
  }

  guest.on('did-navigate', onNavigate)
  guest.once('destroyed', () => {
    guest.removeListener('did-navigate', onNavigate)

    if (guestPins.get(id) === state) {
      guestPins.delete(id)
    }

    state.gen += 1
    state.pin = undefined
    settlePending(state)
  })

  return state
}

async function currentPin(
  id: number,
  state: GuestPinState
): Promise<{ alive: boolean; gen: number; pin: PreviewFilePin | undefined }> {
  while (guestPins.get(id) === state && state.pending) {
    await state.pending
  }

  return guestPins.get(id) === state
    ? { alive: true, gen: state.gen, pin: state.pin }
    : { alive: false, gen: state.gen, pin: undefined }
}

/**
 * Gate every `file://` load on a preview-family session. Install before the guest's first
 * request (at `will-attach-webview`); idempotent per session. Electron keeps a single
 * `onBeforeRequest` and `onHeadersReceived` listener per session and nothing else registers
 * one on the preview family, so a future hook there must be folded into these. A request no
 * tab owns is refused, top-level or not.
 *
 * Worker scripts and every load a worker makes skip `onBeforeRequest` (and a `file`
 * protocol handler) entirely on Electron 44, so a local document may not start workers:
 * `worker-src 'none'` on each `file://` response, which about:blank and data: frames inherit.
 */
export function installPreviewFileScope(session: Session): Session {
  if (gatedSessions.has(session)) {
    return session
  }

  gatedSessions.add(session)
  session.webRequest.onBeforeRequest({ urls: ['file://*/*'] }, (details, callback) => {
    const guest = details.webContents

    if (!guest) {
      return callback({ cancel: true })
    }

    const state = trackPreviewGuest(guest)

    void (async () => {
      try {
        const { alive, gen, pin } = await currentPin(guest.id, state)

        if (!alive || fileUrlHostOutsidePin(details.url, details.resourceType, pin)) {
          return callback({ cancel: true })
        }

        if (details.resourceType !== 'mainFrame' && !pin) {
          return callback({ cancel: true })
        }

        const target = await realLocalPath(details.url)

        if (guestPins.get(guest.id) !== state || state.gen !== gen) {
          return callback({ cancel: true })
        }

        callback({ cancel: !previewFileVerdict(target, details.resourceType, pin) })
      } catch {
        callback({ cancel: true })
      }
    })()
  })
  session.webRequest.onHeadersReceived({ urls: ['file://*/*'] }, (details, callback) =>
    callback({ responseHeaders: { ...details.responseHeaders, 'Content-Security-Policy': ["worker-src 'none'"] } })
  )

  return session
}
