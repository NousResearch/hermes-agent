import { BrowserWindow, type BrowserWindowConstructorOptions, screen, type WebContents } from 'electron'

import { watchPreviewGesture } from './preview-guest-gesture'
import { allowPrintNotice, watchPreviewGuestPrint } from './preview-guest-print'
import { blockNativePrint } from './preview-guest-print-block'
import { isPreviewGuestSession } from './preview-guest-throttle'
import { askInOpener } from './preview-popup-handover'
import { createWindowOpenHandler, describeDeniedUrl } from './window-open-policy'

/**
 * What an in-app Browser page may open, and only on the user's own click or key press.
 *
 * GHSA-9f4c-93c8-jc8g: Electron does not tell `setWindowOpenHandler` whether the user did
 * anything, or which frame is asking, so a page could force windows open from a timer and an ad
 * could ride on a click meant for the page. preview-guest-gesture.ts answers both.
 */

export const PREVIEW_GUEST_TAB_CHANNEL = 'hermes:preview-guest-open-tab'
/** Main asks whether the page behind a new popup is in front; the renderer answers only when it is. */
export const PREVIEW_GUEST_POPUP_CHANNEL = 'hermes:preview-guest-popup'

const popups = new WeakSet<BrowserWindow>()

/** The Hermes window in use: a focused sign-in popup is a web page, so its own window stands for it. */
export function focusedAppWindow(): BrowserWindow | null {
  const focused = BrowserWindow.getFocusedWindow()

  return focused && popups.has(focused) ? focused.getParentWindow() : focused
}

const MIN_POPUP = { height: 360, width: 360 }
const MAX_POPUP = { height: 900, width: 1100 }

export type PreviewOpenVerdict = 'deny' | 'external' | 'tab' | 'window'

interface OpenDetails {
  disposition?: string
  features?: string
  postBody?: unknown
  url: string
}

const isBlank = (url: string) => url === '' || url === 'about:blank'
const isWeb = (url: string) => /^https?:\/\//i.test(url) && URL.canParse(url)

/** Where a request goes once the user asked for it. `disposition` comes from the real input event
 *  in Chromium, so a page cannot fake a Ctrl-click with a synthetic one. */
export function previewOpenVerdict(details: OpenDetails): PreviewOpenVerdict {
  const { disposition, features, postBody, url } = details

  if (!isWeb(url) && !isBlank(url)) {
    return 'deny'
  }

  // The opener drives a blank window afterwards, and a form carries a body: neither survives
  // being reopened by address in a tab.
  if (isBlank(url) || postBody) {
    return 'window'
  }

  if (disposition === 'background-tab') {
    return 'external'
  }

  // Shift+click on a link is `new-window` too, but asks for no popup features.
  return disposition === 'new-window' && features ? 'window' : 'tab'
}

export interface PreviewPopupHost {
  log: (line: string) => void
  openExternal: (url: string) => unknown
}

/** Let one Browser page open tabs and sign-in popups; every other guest opens nothing. */
export function installPreviewGuestPopups(guest: WebContents, embedder: WebContents, host: PreviewPopupHost): void {
  if (!isPreviewGuestSession(guest.session)) {
    guest.setWindowOpenHandler(createWindowOpenHandler())

    return
  }

  const openTab = (url: string) => {
    if (!embedder.isDestroyed()) {
      embedder.send(PREVIEW_GUEST_TAB_CHANNEL, { guestId: guest.id, url })
    }
  }

  handleOpens(guest, true)

  function handleOpens(source: WebContents, mayOpenWindow: boolean): void {
    const gesture = watchPreviewGesture(source)

    if (source === guest) {
      watchPreviewGuestPrint(guest, gesture)
    }

    source.setWindowOpenHandler(details => {
      const wanted = previewOpenVerdict(details)
      const verdict = wanted === 'window' && !mayOpenWindow ? 'deny' : wanted

      if (verdict === 'deny' || !gesture.takeForRequest(details)) {
        host.log(`[preview] window denied: ${describeDeniedUrl(details.url)}`)

        return { action: 'deny' }
      }

      if (verdict === 'window') {
        return {
          action: 'allow',
          createWindow: options => {
            const child = openPopup(options, guest, embedder, openTab)
            blockNativePrint(child)
            // The press that opened it is spent, and a page may open a window only to print it.
            allowPrintNotice(guest)
            child.on('before-mouse-event', (_event, { type }) => type === 'mouseDown' && allowPrintNotice(guest))
            // A popup's own links still open as tabs, but it cannot stack more windows.
            handleOpens(child, false)

            return child
          },
          overrideBrowserWindowOptions: {
            webPreferences: {
              contextIsolation: true,
              nodeIntegration: false,
              sandbox: true,
              webSecurity: true,
              webviewTag: false
            }
          }
        }
      }

      if (verdict === 'external') {
        host.openExternal(details.url)
      } else {
        openTab(details.url)
      }

      return { action: 'deny' }
    })
  }
}

const clamp = (value: number | undefined, min: number, max: number) =>
  Math.round(Math.min(Math.max(value || min, min), Math.max(min, max)))

/** The child window for a sign-in popup. The page picks its size and nothing else: Electron also
 *  parses `frame=no` and friends out of the page's feature string, which would hide the origin. */
function openPopup(
  options: BrowserWindowConstructorOptions,
  opener: WebContents,
  embedder: WebContents,
  openTab: (url: string) => void
): WebContents {
  const parent = BrowserWindow.fromWebContents(embedder) ?? undefined
  const around = parent?.getBounds() ?? screen.getPrimaryDisplay().workArea
  const area = screen.getDisplayMatching(around).workArea
  const width = clamp(options.width, MIN_POPUP.width, Math.min(MAX_POPUP.width, area.width))
  const height = clamp(options.height, MIN_POPUP.height, Math.min(MAX_POPUP.height, area.height))

  const popup = new BrowserWindow({
    autoHideMenuBar: true,
    backgroundColor: '#ffffff',
    fullscreenable: false,
    height,
    minHeight: MIN_POPUP.height,
    minWidth: MIN_POPUP.width,
    parent,
    show: false,
    title: 'about:blank',
    // The window Chromium already made for the page; this is what keeps `window.opener` working.
    webContents: (options as { webContents?: WebContents }).webContents,
    width,
    x: clamp(around.x + (around.width - width) / 2, area.x, area.x + area.width - width),
    y: clamp(around.y + (around.height - height) / 2, area.y, area.y + area.height - height)
  } as BrowserWindowConstructorOptions)

  const contents = popup.webContents
  popups.add(popup)
  // App broadcasts go to every window. None of them belongs in a third-party page's process.
  contents.send = () => {}
  popup.setMenu(null)
  let closing = false

  const close = () => {
    closing = true
    popup.hide()
    // Not from inside the popup's own event: Electron is still using its contents there.
    setImmediate(() => popup.destroy())
  }

  askInOpener(contents, opener, {
    close,
    // The tab takes this window's place, so the press that opened the window pays for both.
    move: url => {
      close()
      openTab(url)
    },
    whileAsking: asking => {
      if (closing || popup.isDestroyed() || asking !== popup.isVisible()) {
        return
      }

      if (asking) {
        if (popup.isFocused()) {
          parent?.focus()
        }

        popup.hide()
      } else if (parent?.isFocused()) {
        popup.show()
      } else {
        popup.showInactive()
      }
    }
  })

  // There is no address bar, so the title says who is asking for the password, never the page's own text.
  popup.on('page-title-updated', event => event.preventDefault())
  contents.on('did-navigate', (_event, url) => popup.setTitle(isBlank(url) ? 'about:blank' : new URL(url).origin))
  contents.on('will-navigate', event => {
    if (!isWeb(event.url) && !isBlank(event.url)) {
      event.preventDefault()
    }
  })
  contents.on('content-bounds-updated', event => event.preventDefault())
  // Electron shows no "Leave site?" prompt, so a page with one would make the window impossible to close.
  contents.on('will-prevent-unload', event => event.preventDefault())

  const bringToFront = (_event: unknown, guestId: unknown) => {
    if (guestId === opener.id && parent?.isFocused()) {
      popup.focus()
    }
  }

  const closeWithOpener = () => popup.destroy()
  embedder.ipc.on(PREVIEW_GUEST_POPUP_CHANNEL, bringToFront)
  opener.once('destroyed', closeWithOpener)
  popup.once('closed', () => {
    opener.removeListener('destroyed', closeWithOpener)
    embedder.ipc.removeListener(PREVIEW_GUEST_POPUP_CHANNEL, bringToFront)
  })

  // An agent can click in a page while the user works elsewhere: never take their focus unasked. Only
  // the renderer knows which chat is in front.
  popup.showInactive()
  embedder.send(PREVIEW_GUEST_POPUP_CHANNEL, opener.id)

  return contents
}
