import fs from 'node:fs'
import http from 'node:http'
import os from 'node:os'
import path from 'node:path'

import type { PreviewUblockState } from './preview-ublock'
import type { PreviewUblockPopupParent } from './preview-ublock-popup'
import type { PreviewUblockRuntime } from './preview-ublock-runtime'

interface PreviewUblockVerificationWebContents {
  executeJavaScript(code: string): Promise<unknown>
  id: number
  isDestroyed(): boolean
  once(event: 'destroyed', listener: () => void): unknown
  session?: unknown
}

interface PreviewUblockVerificationGuest extends PreviewUblockVerificationWebContents {
  isDestroyed(): boolean
  isLoading(): boolean
  loadURL(url: string): Promise<void>
  on(event: 'destroyed' | 'did-navigate', listener: () => void): unknown
  removeListener?(event: 'destroyed' | 'did-navigate', listener: () => void): unknown
  reload?(): unknown
}

interface PreviewUblockOwnerWindow extends PreviewUblockPopupParent {
  destroy(): void
  loadURL(url: string): Promise<void>
  webContents: PreviewUblockVerificationWebContents
}

interface PreviewUblockOwnerPopupWindow {
  isDestroyed(): boolean
  loadURL(url: string): Promise<void>
  once(event: 'closed', listener: () => void): unknown
  webContents: PreviewUblockVerificationWebContents
}

export interface PreviewUblockSmokeDependencies {
  createOwnerWindow: () => PreviewUblockOwnerWindow
  findPopupWindow: (owner: PreviewUblockOwnerWindow) => PreviewUblockOwnerPopupWindow | null
  getGuest: (webContentsId: number) => PreviewUblockVerificationGuest | null
  previewSession: unknown
}

function writeRequestBlockerFixture(runtimeProbeUrl: string): string {
  const fixture = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-preview-ublock-request-blocker-'))

  fs.writeFileSync(
    path.join(fixture, 'manifest.json'),
    // Named after uBOL's base list, which is always selected: the blocker applies the selection.
    JSON.stringify({
      declarative_net_request: { rule_resources: [{ enabled: true, id: 'ublock-filters', path: 'rules.json' }] }
    })
  )
  fs.writeFileSync(
    path.join(fixture, 'rules.json'),
    JSON.stringify([
      {
        action: { type: 'block' },
        condition: { resourceTypes: ['image'], urlFilter: `|${runtimeProbeUrl}` },
        id: 1
      }
    ])
  )

  return fixture
}

export async function runPreviewUblockSmoke(
  runtime: PreviewUblockRuntime,
  { createOwnerWindow, findPopupWindow, getGuest, previewSession }: PreviewUblockSmokeDependencies
): Promise<void> {
  let ublockState: PreviewUblockState | null = null
  let ownerWindow: PreviewUblockOwnerWindow | null = null
  let ownerServer: http.Server | null = null
  let requestBlockerFixture: string | null = null
  let runtimeProbeRequests = 0
  let previewGuestId: number | null = null
  let popupWindow: PreviewUblockOwnerPopupWindow | null = null
  let cleanupError: Error | null = null

  try {
    ublockState = await runtime.setEnabled(true)

    if (!ublockState.available || !ublockState.rulesetsReady || !ublockState.dashboardUrl || !ublockState.popupUrl) {
      const reason = ublockState.operation.failure?.message ?? 'no reason reported'
      throw new Error(`uBlock Origin Lite did not become available: ${reason}`)
    }

    ownerWindow = createOwnerWindow()
    ownerServer = http.createServer((request, response) => {
      response.setHeader('content-type', 'text/html; charset=utf-8')

      if (request.url === '/runtime-probe.png') {
        runtimeProbeRequests += 1
        response.end('this request should have been blocked')

        return
      }

      response.end(
        request.url === '/blocked'
          ? '<!doctype html><img src="http://000491b06a.com/blocked.png"><img src="http://127.0.0.1:9/unreachable.png">'
          : request.url === '/runtime-probe-document'
            ? '<!doctype html><img src="/runtime-probe.png">'
            : '<!doctype html><p>clear</p>'
      )
    })
    await new Promise<void>((resolve, reject) => {
      ownerServer!.once('error', reject)
      ownerServer!.listen(0, '127.0.0.1', () => resolve())
    })
    const ownerServerAddress = ownerServer.address()

    if (!ownerServerAddress || typeof ownerServerAddress === 'string') {
      throw new Error('uBlock Origin Lite owner-window server did not bind')
    }

    const blockedDocument = `http://127.0.0.1:${ownerServerAddress.port}/blocked`
    const clearDocument = `http://127.0.0.1:${ownerServerAddress.port}/clear`
    const runtimeProbeDocument = `http://127.0.0.1:${ownerServerAddress.port}/runtime-probe-document`
    const runtimeProbeUrl = `http://127.0.0.1:${ownerServerAddress.port}/runtime-probe.png`
    // The webview's first navigation is the blocked page itself: nothing is registered by hand, so
    // this passes only if main.ts filters and counts from the first request.
    const hostDocument = `data:text/html,${encodeURIComponent(
      ['persist:hermes-preview', 'persist:hermes-preview-smoke']
        .map(
          (partition, index) =>
            `<webview id="preview-guest-${index}" partition="${partition}" src="${blockedDocument}" style="width:1px;height:1px"></webview>`
        )
        .join('')
    )}`
    await ownerWindow.loadURL(hostDocument)

    // Index 0 is the default profile's session, index 1 a named profile's.
    const filteredGuest = async (index: number): Promise<PreviewUblockVerificationGuest> => {
      for (let attempt = 0; attempt < 100; attempt += 1) {
        const guestId = await ownerWindow!.webContents.executeJavaScript(
          `(() => { try { return document.querySelector('#preview-guest-${index}').getWebContentsId() } catch { return null } })()`
        )
        const found = typeof guestId === 'number' ? getGuest(guestId) : null

        // Also wait for the load to end: navigating over it would abort it.
        if (found && !found.isDestroyed() && !found.isLoading() && runtime.getBlockedRequestCount(found.id) > 0) {
          return found
        }

        await new Promise(resolve => setTimeout(resolve, 50))
      }

      throw new Error(`Preview guest ${index}'s first navigation was not filtered and counted`)
    }

    const guest = await filteredGuest(0)
    const profileGuest = await filteredGuest(1)

    if (profileGuest.session === guest.session) {
      throw new Error('the named profile shares the default Preview session')
    }

    previewGuestId = guest.id

    // Lists changed on the dashboard must reach the request blocker, which reads them from there.
    const applyLists = async (lists: unknown): Promise<unknown> => {
      await guest.loadURL(ublockState!.dashboardUrl!)
      const before = await guest.executeJavaScript(`chrome.runtime.sendMessage({ what: 'getEnabledRulesets' })`)
      await guest.executeJavaScript(
        `chrome.runtime.sendMessage({ what: 'applyRulesets', enabledRulesets: ${JSON.stringify(lists)} })`
      )
      await new Promise(resolve => setTimeout(resolve, 1500))

      return before
    }

    const cancelledByBlockedPage = async (): Promise<number> => {
      const before = runtime.getRequestBlockerBlockedRequestCount()
      await guest.loadURL(blockedDocument)
      await new Promise(resolve => setTimeout(resolve, 250))

      return runtime.getRequestBlockerBlockedRequestCount() - before
    }

    const selectedLists = await applyLists([])

    if ((await cancelledByBlockedPage()) !== 0) {
      throw new Error('a turned-off filter list is still applied by the request blocker')
    }

    await applyLists(selectedLists)

    if ((await cancelledByBlockedPage()) === 0) {
      throw new Error('a turned-on filter list is not applied by the request blocker')
    }

    await guest.loadURL(clearDocument)

    requestBlockerFixture = writeRequestBlockerFixture(runtimeProbeUrl)

    if (!runtime.loadRules(requestBlockerFixture)) {
      throw new Error('the Preview request blocker could not load its local verification rule')
    }

    await guest.loadURL(runtimeProbeDocument)
    await new Promise(resolve => setTimeout(resolve, 250))

    if (
      runtimeProbeRequests !== 0 ||
      runtime.getRequestBlockerBlockedRequestCount() === 0 ||
      runtime.getBlockedRequestCount(guest.id) === 0
    ) {
      throw new Error('the Preview request blocker did not cancel and count a webview request')
    }

    // The popup closes itself on blur, so nothing may touch the webviews from here on.
    await runtime.openPopup(ownerWindow)
    popupWindow = findPopupWindow(ownerWindow)

    if (!popupWindow || popupWindow.isDestroyed() || popupWindow.webContents.session !== previewSession) {
      throw new Error('uBlock Origin Lite popup window was not created in the Preview session')
    }

    const popupExtensionId = await popupWindow.webContents.executeJavaScript('chrome.runtime.id')

    if (popupExtensionId !== ublockState.extensionId) {
      throw new Error('uBlock Origin Lite popup could not access the extension runtime')
    }

    // Probe the object uBOL itself reads: newer Chromium has a `browser` namespace of its own.
    const permissionProbe = await popupWindow.webContents.executeJavaScript(
      `(async () => {
        const api = self.browser || self.chrome
        const request = api.permissions?.request
        if (typeof request !== 'function') {
          return { available: false, coveredOrigin: false, unsupportedPermissionRejected: false }
        }
        const coveredOrigin = await request({ origins: ['<all_urls>'] })
        let unsupportedPermissionRejected = false
        try {
          await request({ origins: ['<all_urls>'], permissions: ['tabs'] })
        } catch {
          unsupportedPermissionRejected = true
        }
        return { available: true, coveredOrigin, unsupportedPermissionRejected }
      })()`
    )

    if (
      !(permissionProbe as { available?: unknown })?.available ||
      (permissionProbe as { coveredOrigin?: unknown }).coveredOrigin !== true ||
      !(permissionProbe as { unsupportedPermissionRejected?: unknown })?.unsupportedPermissionRejected
    ) {
      throw new Error(
        `uBlock Origin Lite popup permission compatibility is incomplete: ${JSON.stringify(permissionProbe)}`
      )
    }

    const completeLevel = await popupWindow.webContents.executeJavaScript(
      `(async () => chrome.runtime.sendMessage({ what: 'setDefaultFilteringMode', level: 3 }))()`
    )

    if (completeLevel !== 3) {
      throw new Error('uBlock Origin Lite could not persist complete default filtering mode')
    }

    await popupWindow.loadURL(ublockState.popupUrl)
    const persistedLevel = await popupWindow.webContents.executeJavaScript(
      `(async () => chrome.runtime.sendMessage({ what: 'getDefaultFilteringMode' }))()`
    )

    if (persistedLevel !== 3) {
      throw new Error('uBlock Origin Lite default filtering mode did not persist after popup reload')
    }

    await popupWindow.loadURL(ublockState.dashboardUrl)
    const matchResult = await popupWindow.webContents.executeJavaScript(
      `(async () => chrome.declarativeNetRequest.testMatchOutcome({
        url: 'http://000491b06a.com/blocked.png',
        initiator: 'http://localhost/',
        method: 'get',
        type: 'image'
      }))()`
    )
    const matchedRules = (matchResult as { matchedRules?: unknown[] })?.matchedRules

    if (!Array.isArray(matchedRules) || matchedRules.length === 0) {
      throw new Error('the known blocked URL did not match a uBlock ruleset')
    }
  } finally {
    if (ownerServer) {
      await new Promise<void>(resolve => ownerServer!.close(() => resolve()))
    }
    if (requestBlockerFixture) {
      fs.rmSync(requestBlockerFixture, { force: true, recursive: true })
    }
    if (ownerWindow && !ownerWindow.isDestroyed()) {
      ownerWindow.destroy()
    }

    const popupClosed =
      popupWindow && !popupWindow.isDestroyed()
        ? new Promise<void>(resolve => popupWindow!.once('closed', () => resolve()))
        : Promise.resolve()
    await runtime.setEnabled(false).catch(() => undefined)
    await runtime.dispose()
    await popupClosed

    if (popupWindow && !popupWindow.isDestroyed()) {
      cleanupError = new Error('uBlock Origin Lite popup was not cleaned up')
    }
  }

  if (cleanupError) {
    throw cleanupError
  }
}
