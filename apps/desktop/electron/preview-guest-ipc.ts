import { app, BrowserWindow, ipcMain, session, systemPreferences, webContents } from 'electron'

import { notePreviewNavClaim } from './browser-nav-gestures'
import { askSystemForCapture } from './media-capture-permission'
import { acceptPreviewCertificate, watchPreviewGuestCertificates } from './preview-guest-certificates'
import { readPreviewGuestFrame } from './preview-guest-frames'
import {
  announcePreviewNavigation,
  type PreviewNavigationNotice,
  repeatPreviewStep,
  watchPreviewGuestLeave
} from './preview-guest-leave-question'
import { notePreviewGuestHidden } from './preview-guest-offscreen'
import {
  answerPreviewPermission,
  notePreviewGuestMachine,
  type PreviewCapture,
  stopPreviewCapture,
  watchPreviewGuestPermissions
} from './preview-guest-permissions'
import {
  notePreviewPrint,
  type PreviewPrintNotice,
  type PrintAsker,
  startPreviewPrint,
  watchPreviewPrintDialogs
} from './preview-guest-print'
import { answerPreviewSignIn, watchPreviewGuestSignIn } from './preview-guest-sign-in'
import {
  beginPreviewGuestActivity,
  endPreviewGuestActivity,
  executePreviewGuestScript,
  isPreviewGuestSession
} from './preview-guest-throttle'
import { allPreviewGuests, unsavedAmong } from './preview-guest-unsaved'
import { uploadIntoPreviewGuest } from './preview-guest-upload'
import type { PreviewUploadRequest } from './preview-guest-upload-types'
import { watchPreviewPageIcon } from './preview-page-icon'

/** Windows never asks: it has one switch for all desktop apps, and a page would fail without a word. */
const systemCaptureAccess = async (kind: PreviewCapture) =>
  !(process.platform === 'win32' && systemPreferences.getMediaAccessStatus(kind) === 'denied') &&
  askSystemForCapture(kind, systemPreferences)

export function registerPreviewGuestIpc(holdWindow: (owner: BrowserWindow) => () => void): void {
  // Kept-alive, off-screen pages must not receive focused-guest gestures.
  ipcMain.on('hermes:preview-guest-hidden', (event, payload) => {
    notePreviewGuestHidden(event.sender, webContents.fromId(Number(payload?.webContentsId)), Boolean(payload?.hidden))
  })

  // A macOS swipe focused on the app's own chrome: the renderer reports whether a focused preview
  // pane took it. An unclaimed swipe walks the swiped window's history in main.
  ipcMain.on('hermes:preview-nav-result', (event, requestId, claimed) => {
    if (Number.isSafeInteger(requestId)) {
      notePreviewNavClaim(event.sender, requestId as number, claimed === true)
    }
  })

  ipcMain.handle('hermes:preview-guest-activity:begin', (event, webContentsId: unknown) => {
    if (!Number.isSafeInteger(webContentsId)) {
      throw new Error('Invalid preview guest')
    }

    const owner = BrowserWindow.fromWebContents(event.sender)

    if (!owner) {
      throw new Error('Preview owner window is unavailable')
    }

    return beginPreviewGuestActivity(event.sender, webContents.fromId(webContentsId as number) ?? undefined, () =>
      holdWindow(owner)
    )
  })

  ipcMain.handle('hermes:preview-guest-activity:end', (event, token: unknown) => {
    if (Number.isSafeInteger(token)) {
      endPreviewGuestActivity(event.sender, token as number)
    }
  })

  ipcMain.handle('hermes:preview-guest-activity:script', (event, token: unknown, code: unknown) => {
    if (!Number.isSafeInteger(token) || typeof code !== 'string') {
      throw new Error('Invalid preview script request')
    }

    return executePreviewGuestScript(event.sender, token as number, code)
  })

  ipcMain.handle('hermes:preview-print:start', (event, webContentsId: unknown, by: PrintAsker) =>
    startPreviewPrint(event.sender, webContents.fromId(Number(webContentsId)) ?? undefined, by)
  )

  ipcMain.on('hermes:preview-print', (event, webContentsId: unknown, notice: PreviewPrintNotice) =>
    notePreviewPrint(event.sender, webContents.fromId(Number(webContentsId)) ?? undefined, notice)
  )

  void app.whenReady().then(() => watchPreviewPrintDialogs(session.defaultSession))

  app.on('web-contents-created', (_event, contents) => {
    if (contents.getType() === 'webview' && isPreviewGuestSession(contents.session)) {
      watchPreviewGuestSignIn(contents)
      watchPreviewGuestCertificates(contents)
      watchPreviewGuestLeave(contents)
      watchPreviewPageIcon(contents)
      // The languages of the app's own fields, whose dictionaries are already on this computer.
      contents.session.setSpellCheckerLanguages(session.defaultSession.getSpellCheckerLanguages())
      watchPreviewGuestPermissions(contents, systemCaptureAccess)
    }
  })

  ipcMain.handle('hermes:preview-sign-in:answer', (event, webContentsId: unknown, id: unknown, reply) =>
    answerPreviewSignIn(
      event.sender,
      webContents.fromId(Number(webContentsId)) ?? undefined,
      id,
      reply && reply !== 'unseen'
        ? { password: String(reply.password), username: String(reply.username) }
        : reply || null
    )
  )

  ipcMain.on('hermes:preview-leave:navigation', (event, webContentsId: unknown, notice: PreviewNavigationNotice) =>
    announcePreviewNavigation(event.sender, webContents.fromId(Number(webContentsId)) ?? undefined, notice)
  )

  ipcMain.handle('hermes:preview-leave:step', (event, webContentsId: unknown, question: unknown) =>
    repeatPreviewStep(event.sender, webContents.fromId(Number(webContentsId)) ?? undefined, Number(question))
  )

  // By id for the pages of the asking window, by tab for those in a window of their own (`?tab=`).
  ipcMain.handle('hermes:preview-leave:unsaved', async (event, webContentsIds: unknown, poppedTabIds: unknown) => {
    const isAsked = ({ hostWebContents: owner, id }: Electron.WebContents) =>
      owner === event.sender
        ? Array.isArray(webContentsIds) && webContentsIds.includes(id)
        : Array.isArray(poppedTabIds) &&
          poppedTabIds.includes(URL.parse(owner?.getURL() ?? '')?.searchParams.get('tab') ?? '')

    return (await unsavedAmong(allPreviewGuests().filter(isAsked))).length > 0
  })

  ipcMain.on('hermes:preview-guest-machine', (event, webContentsId: unknown, machine: unknown, tabId: unknown) =>
    notePreviewGuestMachine(
      event.sender,
      webContents.fromId(Number(webContentsId)) ?? undefined,
      machine,
      String(tabId)
    )
  )

  ipcMain.handle('hermes:preview-permission:answer', (event, webContentsId: unknown, id: unknown, allow: unknown) =>
    answerPreviewPermission(
      event.sender,
      webContents.fromId(Number(webContentsId)) ?? undefined,
      id,
      typeof allow === 'boolean' ? allow : null
    )
  )

  ipcMain.handle('hermes:preview-permission:stop', (event, webContentsId: unknown) =>
    stopPreviewCapture(event.sender, webContents.fromId(Number(webContentsId)) ?? undefined)
  )

  ipcMain.handle('hermes:preview-certificate:accept', (event, webContentsId: unknown) =>
    acceptPreviewCertificate(event.sender, webContents.fromId(Number(webContentsId)) ?? undefined)
  )

  ipcMain.handle('hermes:preview-guest-frame:read', (event, webContentsId: unknown, steps: unknown, code: unknown) =>
    readPreviewGuestFrame(event.sender, webContents.fromId(Number(webContentsId)) ?? undefined, steps, code)
  )

  ipcMain.handle('hermes:preview-guest-upload', (event, webContentsId: unknown, request: PreviewUploadRequest) =>
    uploadIntoPreviewGuest(event.sender, webContents.fromId(Number(webContentsId)) ?? undefined, request)
  )
}
