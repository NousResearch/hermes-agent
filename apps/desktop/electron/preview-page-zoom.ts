/**
 * Page zoom for the in-app Browser's `<webview>` guests, separate from the
 * app's UI scale.
 *
 * Electron copies the embedding window's zoom onto its guests every time that
 * window's zoom is set, and Chromium keeps the result as the page's own
 * per-host zoom. So nothing Chromium remembers can be trusted to be the user's
 * choice: the choice is kept here, per cookie jar and per site, and put back
 * whenever the page or the embedding window may have changed it.
 *
 * Keys pressed inside a guest never reach the renderer, so the zoom chords
 * typed in a page are answered here too, and its other browser keys are passed
 * on.
 */

import fs from 'node:fs'
import path from 'node:path'

import { app, ipcMain, type Session, type WebContents, webContents } from 'electron'

import { isAskingIn } from './app-question'
import { isHardReloadChord } from './preview-guest-escape'
import { findIsUnanswered, GUEST_FIND_CHANNEL, GUEST_FIND_READY_CHANNEL, isFindChord } from './preview-guest-find'
import { GUEST_KEY_CHANNEL, isPageChord, type PageKey, type PageKeyEvent } from './preview-guest-keys'
import { isPreviewGuestSession } from './preview-guest-throttle'
import { installZoomShortcuts, percentToZoomLevel, type ZoomAction } from './zoom'

const DEFAULT_PERCENT = 100

/** The steps every browser offers. */
const ZOOM_PERCENTS = [25, 33, 50, 67, 75, 80, 90, 100, 110, 125, 150, 175, 200, 250, 300, 400, 500]

const ZOOM_FILE = 'page-zoom.json'

const guests = new Set<WebContents>()

/** Sites that are not at 100%, per cookie jar, so agents never share them. */
const jars = new WeakMap<Session, Map<string, number>>()

export function nextPageZoom(percent: number, action: ZoomAction): number {
  if (action === 'zoom-reset') {
    return DEFAULT_PERCENT
  }

  return action === 'zoom-in'
    ? (ZOOM_PERCENTS.find(step => step > percent) ?? ZOOM_PERCENTS.at(-1)!)
    : (ZOOM_PERCENTS.findLast(step => step < percent) ?? ZOOM_PERCENTS[0]!)
}

/** What a zoom is remembered for: the host, as in browsers, or the file. */
export function pageZoomSite(url: string): string {
  try {
    const { hostname, pathname, protocol } = new URL(url)

    return hostname || `${protocol}${pathname}`
  } catch {
    return ''
  }
}

function zoomFile(session: Session): null | string {
  return session.storagePath ? path.join(session.storagePath, ZOOM_FILE) : null
}

function jarFor(session: Session): Map<string, number> {
  let jar = jars.get(session)

  if (!jar) {
    jar = new Map()
    jars.set(session, jar)

    try {
      for (const [site, percent] of Object.entries(JSON.parse(fs.readFileSync(zoomFile(session)!, 'utf8')))) {
        if (ZOOM_PERCENTS.includes(percent as number)) {
          jar.set(site, percent as number)
        }
      }
    } catch {
      // No file yet (or an unreadable one): every site starts at 100%.
    }
  }

  return jar
}

function saveJar(session: Session): void {
  const file = zoomFile(session)

  if (!file) {
    return
  }

  try {
    fs.writeFileSync(`${file}.tmp`, JSON.stringify(Object.fromEntries(jarFor(session))))
    fs.renameSync(`${file}.tmp`, file)
  } catch {
    // The zoom still holds until the app quits.
  }
}

function pageZoomOf(guest: WebContents): number {
  return jarFor(guest.session).get(pageZoomSite(guest.getURL())) ?? DEFAULT_PERCENT
}

function applyPageZoom(guest: WebContents): void {
  const level = percentToZoomLevel(pageZoomOf(guest))

  if (Math.abs(guest.getZoomLevel() - level) > 1e-6) {
    guest.setZoomLevel(level)
  }
}

/** Put every page back at its own zoom. Call after a window's UI scale was, or
 *  may have been, set: that write reaches the pages embedded in it. */
export function reassertPageZooms(): void {
  for (const guest of guests) {
    if (!guest.isDestroyed()) {
      applyPageZoom(guest)
    }
  }
}

function tellHost(guest: WebContents): void {
  const host = guest.hostWebContents

  if (host && !host.isDestroyed()) {
    host.send('hermes:page-zoom:changed', { percent: pageZoomOf(guest), webContentsId: guest.id })
  }
}

function changePageZoom(guest: WebContents, action: ZoomAction): void {
  const site = pageZoomSite(guest.getURL())
  const jar = jarFor(guest.session)
  const next = nextPageZoom(pageZoomOf(guest), action)

  if (!site) {
    return
  }

  if (next === DEFAULT_PERCENT) {
    jar.delete(site)
  } else {
    jar.set(site, next)
  }

  saveJar(guest.session)

  // Every open page of the site follows, in every window.
  for (const other of guests) {
    if (!other.isDestroyed() && other.session === guest.session && pageZoomSite(other.getURL()) === site) {
      applyPageZoom(other)
      tellHost(other)
    }
  }
}

function adoptGuest(guest: WebContents): void {
  if (!isPreviewGuestSession(guest.session)) {
    return
  }

  guests.add(guest)
  guest.once('destroyed', () => guests.delete(guest))

  // Both run as the navigation commits, before the new page has painted.
  const onNavigated = () => {
    applyPageZoom(guest)
    tellHost(guest)
  }

  guest.on('did-navigate', onNavigated)
  guest.on('did-navigate-in-page', (_event, _url, isMainFrame) => {
    if (isMainFrame) {
      onNavigated()
    }
  })

  const isMac = process.platform === 'darwin'

  installZoomShortcuts(guest, isMac, action => changePageZoom(guest, action))

  // A busy page can hand a key over late, when the window around it already asks whether to quit.
  const passOn = (channel: string, ...args: unknown[]) => {
    if (!isAskingIn(guest.hostWebContents)) {
      guest.hostWebContents?.send(channel, ...args)
    }
  }

  // The host sees its `<webview>` element focused, which is what scopes the
  // find bar to this page (store/find-in-page.ts).
  const openFindBar = () => passOn('hermes:open-find-bar')

  // The page had first refusal (preview-guest-find.ts), except in a frame
  // nothing listens in: there the key is claimed before the page sees it.
  // By token: Electron may hand out a new object for the same frame.
  const listening = new Set<string>()

  guest.ipc.on(GUEST_FIND_READY_CHANNEL, ({ senderFrame }) => senderFrame && listening.add(senderFrame.frameToken))
  guest.ipc.on(GUEST_FIND_CHANNEL, openFindBar)

  const sendKey = ({ altKey, code, ctrlKey, key, metaKey, shiftKey }: PageKey) =>
    passOn('hermes:preview-page-key', {
      altKey,
      code,
      ctrlKey,
      key,
      metaKey,
      shiftKey,
      webContentsId: guest.id
    } satisfies PageKeyEvent)

  guest.ipc.on(GUEST_KEY_CHANNEL, (_event, key: PageKey) => sendKey(key))
  guest.on('before-input-event', (event, input) => {
    if (isMac && input.type === 'keyDown') {
      // The View menu's item for this key reloads the whole app. The page still gets the key.
      guest.setIgnoreMenuShortcuts(isHardReloadChord(input))
    }

    if (input.type !== 'keyDown' || input.isAutoRepeat) {
      return
    }

    const { alt: altKey, code, control: ctrlKey, key, meta: metaKey, shift: shiftKey } = input
    const pageKey = { altKey, code, ctrlKey, key, metaKey, shiftKey }

    if (findIsUnanswered(guest.focusedFrame, frame => listening.has(frame.frameToken))) {
      if (isFindChord(input, isMac)) {
        event.preventDefault()
        openFindBar()
      } else if (isPageChord(pageKey, isMac, ctrlKey && altKey)) {
        sendKey(pageKey)
      }
    }
  })
}

const isZoomAction = (value: unknown): value is ZoomAction =>
  value === 'zoom-in' || value === 'zoom-out' || value === 'zoom-reset'

export function installPreviewPageZoom(): void {
  app.on('web-contents-created', (_event, contents) => {
    if (contents.getType() === 'webview') {
      adoptGuest(contents)
    }
  })

  /** One of the asking window's own guests; a renderer speaks for no other. */
  const ownGuest = (sender: WebContents, id: unknown) => {
    const guest = webContents.fromId(Number(id))

    return guest && guests.has(guest) && guest.hostWebContents === sender ? guest : null
  }

  ipcMain.handle('hermes:page-zoom:get', (event, id: unknown) => {
    const guest = ownGuest(event.sender, id)

    return guest ? pageZoomOf(guest) : DEFAULT_PERCENT
  })
  ipcMain.on('hermes:page-zoom:change', (event, id: unknown, action: unknown) => {
    const guest = ownGuest(event.sender, id)

    if (guest && isZoomAction(action)) {
      changePageZoom(guest, action)
    }
  })
}
