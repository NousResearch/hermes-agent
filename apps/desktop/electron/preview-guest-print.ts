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

/** What the window that shows the page says about a print it started: it is saved from `url`, or it failed. */
export type PreviewPrintNotice = { url: string } | 'failed'

interface Print {
  by?: PrintAsker
  isRefused: boolean
  /** A window that the page opened, or a press in it, may bring one notice (no dialog). */
  mayNotice?: boolean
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

  guest.ipc.on(GUEST_PRINT_PRESS_CHANNEL, (event, isHandler: unknown, isPart: unknown) => {
    const isFree = !print.by && !print.isRefused
    const press = isFree && event.senderFrame ? gesture.takeForPrint(event.senderFrame, isPart === true) : null
    const isNotice = isFree && !press && isPart === true && print.mayNotice === true
    print.mayNotice &&= !isNotice
    event.returnValue = isNotice ? 'page' : press && (isHandler === true || press.isForPrint ? 'page' : 'self')
  })
}

export function allowPrintNotice(guest: WebContents): void {
  const print = prints.get(guest)

  if (print) {
    print.mayNotice = true
  }
}

const printOf = (sender: WebContents, guest: undefined | WebContents) =>
  guest?.hostWebContents === sender ? prints.get(guest) : undefined

/** Claims the page for one print, until its dialog ends. False while another one is under way. */
export function startPreviewPrint(sender: WebContents, guest: undefined | WebContents, by: PrintAsker): boolean {
  const print = printOf(sender, guest)

  if (!print || print.by) {
    return !print
  }

  print.by = by
  print.isRefused = by !== 'user' && print.isRefused

  return true
}

export function notePreviewPrint(sender: WebContents, guest: undefined | WebContents, notice: PreviewPrintNotice): void {
  const print = printOf(sender, guest)

  if (print && notice === 'failed') {
    print.by = undefined
  } else if (print && notice !== 'failed') {
    print.url = notice.url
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
