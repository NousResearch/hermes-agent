import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { domainToUnicode } from 'node:url'

import type { OnBeforeRequestListenerDetails, Session, WebContents } from 'electron'

import { resolveRequestedPathForIpc, sensitiveFileBlockReason, sensitiveHermesHomes } from './hardening'

/** Content blocking's say on a non-file request of a preview session: true cancels it. */
export type PreviewRequestBlockPolicy = (details: OnBeforeRequestListenerDetails) => boolean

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

// Both sides are fs.realpathSync.native output: absolute, normalized and in the on-disk case
// (canonical case on macOS and Windows), so names compare exactly and are never trimmed or folded.
function pathIsWithin(target: string, root: string, platform: NodeJS.Platform): boolean {
  const separator = platform === 'win32' ? '\\' : '/'

  return target === root || target.startsWith(root.endsWith(separator) ? root : root + separator)
}

// The requested name is checked as well as the real path (the IPC reader does both): a
// `.env` symlink pointing at an innocuously named file must not lose its name.
function realLocalPath(value: string): null | string {
  try {
    const requested = resolveRequestedPathForIpc(value, { purpose: 'Preview file load' })

    return sensitiveFileBlockReason(requested) ? null : fs.realpathSync.native(requested)
  } catch {
    return null
  }
}

// Folders that hold unrelated files side by side: a page opened from one of them may load
// only itself, or it could read its neighbours (the whole home folder, other tasks' temp files).
// Anywhere inside a Hermes or profile home counts: chat attachments, uploads, gateway media
// caches and tool output share flat folders across chats, and nothing there needs a sibling.
function isSharedFolder(root: string): boolean {
  // no-tmp: ok — the system temp folder stays shared even when TMPDIR points at Hermes scratch.
  const folders = [os.homedir(), os.tmpdir(), ...(process.platform === 'win32' ? [] : ['/tmp'])]
  const homes: string[] = []

  for (const home of sensitiveHermesHomes()) {
    let profiles: string[] = []

    try {
      profiles = fs.readdirSync(path.join(home, 'profiles')).map(name => path.join(home, 'profiles', name))
    } catch {
      // No profiles directory.
    }

    homes.push(home, ...profiles)
  }

  return folders.map(realFolder).includes(root) || homes.map(realFolder).some(home => home !== null && pathIsWithin(root, home, process.platform))
}

// These folders come from the app, not from a page: resolve them as they are on disk, without the
// request parser (which trims, so a home named with a trailing space would never match). An empty
// value (HOME set to '') names no folder; resolving it would pick the working directory.
function realFolder(folder: string): null | string {
  if (!folder) {
    return null
  }

  try {
    return fs.realpathSync.native(folder)
  } catch {
    return path.resolve(folder)
  }
}

/** The pin for a committed main-frame URL; null for non-file pages and files that no longer resolve. */
export function previewFilePinFor(url: string): null | PreviewFilePin {
  const real = /^file:/i.test(url) ? realLocalPath(url) : null

  if (!real) {
    return null
  }

  const file = fs.statSync(real, { throwIfNoEntry: false })?.isDirectory() ? null : real
  const root = file ? path.dirname(real) : real
  const shared = path.parse(root).root === root || isSharedFolder(root)

  return { file, fileOnly: shared, root }
}

const gatedSessions = new WeakSet<Session>()
const blockPolicies = new WeakMap<Session, PreviewRequestBlockPolicy>()
const pins = new Map<number, PreviewFilePin>()
const trackedGuests = new Set<number>()

// The pin moves only on a cross-document commit. `did-navigate-in-page` (history.pushState)
// is ignored on purpose: a page can push any file:// URL, so its current URL never sets the root.
function trackPreviewGuest(guest: WebContents): void {
  const id = guest.id

  if (trackedGuests.has(id)) {
    return
  }

  trackedGuests.add(id)
  guest.on('did-navigate', (_event, url) => {
    const pin = previewFilePinFor(url)

    if (pin) {
      pins.set(id, pin)
    } else {
      pins.delete(id)
    }
  })
  guest.once('destroyed', () => {
    trackedGuests.delete(id)
    pins.delete(id)
  })
}

// Electron keeps one `onBeforeRequest` listener per session, so this is the only place that
// registers one on the preview family. It sees web traffic only while a block policy is set.
function listenForRequests(session: Session): void {
  const urls = blockPolicies.has(session)
    ? ['file://*/*', 'http://*/*', 'https://*/*', 'ws://*/*', 'wss://*/*']
    : ['file://*/*']

  session.webRequest.onBeforeRequest({ urls }, (details, callback) => {
    if (!/^file:/i.test(details.url)) {
      return callback({ cancel: blockPolicies.get(session)?.(details) ?? false })
    }

    const guest = details.webContents

    if (!guest) {
      return callback({ cancel: true })
    }

    trackPreviewGuest(guest)
    const pin = pins.get(guest.id)
    callback({
      cancel:
        fileUrlHostOutsidePin(details.url, details.resourceType, pin) ||
        !previewFileVerdict(realLocalPath(details.url), details.resourceType, pin)
    })
  })
}

/**
 * Gate every `file://` load on a preview-family session. Install before the guest's first
 * request (at `will-attach-webview`); idempotent per session. Electron keeps a single
 * `onBeforeRequest` and `onHeadersReceived` listener per session and nothing else registers
 * one on the preview family: a request rule belongs in a block policy
 * (`setPreviewRequestBlockPolicy`), any other hook must be folded into these. A file request
 * no tab owns is refused, top-level or not.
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
  listenForRequests(session)
  session.webRequest.onHeadersReceived({ urls: ['file://*/*'] }, (details, callback) =>
    callback({ responseHeaders: { ...details.responseHeaders, 'Content-Security-Policy': ["worker-src 'none'"] } })
  )

  return session
}

/** Set or clear (null) content blocking on a preview session, keeping its file gate. */
export function setPreviewRequestBlockPolicy(session: Session, policy: null | PreviewRequestBlockPolicy): void {
  installPreviewFileScope(session)

  if (policy) {
    blockPolicies.set(session, policy)
  } else {
    blockPolicies.delete(session)
  }

  listenForRequests(session)
}
