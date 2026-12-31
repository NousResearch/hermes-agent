/**
 * When a page of the in-app Browser may open the save dialog by itself (`window.print()`).
 *
 * As in browsers: only for a press of the user just before it, once per press
 * (`PreviewGesture.takeForPrint`), and never over an open dialog. Once the user cancels one that the
 * page opened on its own account, on a timer say, that page asks no more until it is loaded again or
 * the user prints it. The user's own print, by key or menu, is never held up here.
 */

import type { DownloadItem, Session, WebContents } from 'electron'

import type { PreviewGesture } from './preview-guest-gesture'

export const GUEST_PRINT_PRESS_CHANNEL = 'hermes:preview-guest-print-press'

/** `page`: a click handler of the page. `self`: the page, on its own account. */
export type PrintAsker = 'page' | 'self' | 'user'

/** What the window that shows the page says about a print: it began, it is saved from `url`, or it failed. */
export type PreviewPrintNotice = { by: PrintAsker } | { url: string } | 'failed'

interface Print {
  by?: PrintAsker
  isRefused: boolean
  url?: string
}

const prints = new Map<WebContents, Print>()

export function watchPreviewGuestPrint(guest: WebContents, gesture: PreviewGesture): void {
  const print: Print = { isRefused: false }
  prints.set(guest, print)
  guest.on('did-navigate', () => {
    print.isRefused = false
  })
  guest.once('destroyed', () => prints.delete(guest))

  guest.ipc.on(GUEST_PRINT_PRESS_CHANNEL, (event, isHandler: unknown) => {
    const isFree = !print.by && !print.isRefused
    const press = isFree && event.senderFrame ? gesture.takeForPrint(event.senderFrame) : null
    event.returnValue = press && (isHandler === true || press.isForPrint ? 'page' : 'self')
  })
}

export function notePreviewPrint(sender: WebContents, guest: undefined | WebContents, notice: PreviewPrintNotice): void {
  const print = guest?.hostWebContents === sender ? prints.get(guest) : undefined

  if (!print) {
    return
  }

  if (notice === 'failed') {
    print.by = undefined
  } else if ('url' in notice) {
    print.url = notice.url
  } else {
    print.by = notice.by
    print.isRefused = notice.by !== 'user' && print.isRefused
  }
}

/** The app's own downloads: one of them is the page's PDF, and its end is the end of the dialog. */
export function watchPreviewPrintDialogs(session: Session): void {
  session.on('will-download', (_event, item: DownloadItem) => {
    const print = [...prints.values()].find(({ url }) => url !== undefined && url === item.getURL())

    item.once('done', (_done, state) => {
      if (print) {
        print.isRefused = state === 'cancelled' && print.by === 'self'
        print.by = undefined
        print.url = undefined
      }
    })
  })
}
