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
  removeAllListeners(event: 'blur'): unknown
  webContents: PreviewUblockVerificationWebContents
}

export interface PreviewUblockSmokeDependencies {
  createOwnerWindow: () => PreviewUblockOwnerWindow
  findPopupWindow: (owner: PreviewUblockOwnerWindow) => PreviewUblockOwnerPopupWindow | null
  getGuest: (webContentsId: number) => PreviewUblockVerificationGuest | null
  previewSession: unknown
}

interface SmokeServer {
  close(): Promise<void>
  probeRequests(): number
  url(path: string): string
}

const BLOCKED_PAGE =
  '<!doctype html><img src="http://000491b06a.com/blocked.png"><img src="http://127.0.0.1:9/unreachable.png">'

const PAGES: Record<string, string> = {
  '/blocked': BLOCKED_PAGE,
  '/runtime-probe-document': '<!doctype html><img src="/runtime-probe.png">'
}

const pause = (milliseconds: number): Promise<void> => new Promise(resolve => setTimeout(resolve, milliseconds))

async function startSmokeServer(): Promise<SmokeServer> {
  let probeRequests = 0

  const server = http.createServer((request, response) => {
    response.setHeader('content-type', 'text/html; charset=utf-8')

    if (request.url === '/runtime-probe.png') {
      probeRequests += 1
      response.end('this request should have been blocked')

      return
    }

    response.end(PAGES[request.url ?? ''] ?? '<!doctype html><p>clear</p>')
  })

  await new Promise<void>((resolve, reject) => {
    server.once('error', reject)
    server.listen(0, '127.0.0.1', () => resolve())
  })
  const address = server.address()

  if (!address || typeof address === 'string') {
    throw new Error('uBlock Origin Lite owner-window server did not bind')
  }

  return {
    close: () => new Promise<void>(resolve => server.close(() => resolve())),
    probeRequests: () => probeRequests,
    url: pathname => `http://127.0.0.1:${address.port}${pathname}`
  }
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

/**
 * The webviews' first navigation is the blocked page itself: nothing is registered by hand, so this
 * passes only if main.ts filters and counts from the first request, in a named profile too.
 */
async function checkFirstNavigation(
  runtime: PreviewUblockRuntime,
  ownerWindow: PreviewUblockOwnerWindow,
  getGuest: PreviewUblockSmokeDependencies['getGuest'],
  blockedDocument: string
): Promise<PreviewUblockVerificationGuest> {
  const hostDocument = `data:text/html,${encodeURIComponent(
    ['persist:hermes-preview', 'persist:hermes-preview-smoke']
      .map(
        (partition, index) =>
          `<webview id="preview-guest-${index}" partition="${partition}" src="${blockedDocument}" style="width:1px;height:1px"></webview>`
      )
      .join('')
  )}`

  await ownerWindow.loadURL(hostDocument)

  const filteredGuest = async (index: number): Promise<PreviewUblockVerificationGuest> => {
    for (let attempt = 0; attempt < 100; attempt += 1) {
      const guestId = await ownerWindow.webContents.executeJavaScript(
        `(() => { try { return document.querySelector('#preview-guest-${index}').getWebContentsId() } catch { return null } })()`
      )

      const found = typeof guestId === 'number' ? getGuest(guestId) : null

      // Also wait for the load to end: navigating over it would abort it.
      if (found && !found.isDestroyed() && !found.isLoading() && runtime.getBlockedRequestCount(found.id) > 0) {
        return found
      }

      await pause(50)
    }

    throw new Error(`Preview guest ${index}'s first navigation was not filtered and counted`)
  }

  // Index 0 is the default profile's session, index 1 a named profile's.
  const guest = await filteredGuest(0)
  const profileGuest = await filteredGuest(1)

  if (profileGuest.session === guest.session) {
    throw new Error('the named profile shares the default Preview session')
  }

  return guest
}

/** Lists changed on the dashboard must reach the request blocker, which reads them from there. */
async function checkListChanges(
  runtime: PreviewUblockRuntime,
  guest: PreviewUblockVerificationGuest,
  dashboardUrl: string,
  blockedDocument: string
): Promise<void> {
  const applyLists = async (lists: unknown): Promise<unknown> => {
    await guest.loadURL(dashboardUrl)
    const before = await guest.executeJavaScript(`chrome.runtime.sendMessage({ what: 'getEnabledRulesets' })`)
    await guest.executeJavaScript(
      `chrome.runtime.sendMessage({ what: 'applyRulesets', enabledRulesets: ${JSON.stringify(lists)} })`
    )
    await pause(1500)

    return before
  }

  const cancelledByBlockedPage = async (): Promise<number> => {
    const before = runtime.getRequestBlockerBlockedRequestCount()
    await guest.loadURL(blockedDocument)
    await pause(250)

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
}

async function checkRequestCancellation(
  runtime: PreviewUblockRuntime,
  guest: PreviewUblockVerificationGuest,
  server: SmokeServer,
  fixture: string
): Promise<void> {
  if (!runtime.loadRules(fixture)) {
    throw new Error('the Preview request blocker could not load its local verification rule')
  }

  await guest.loadURL(server.url('/runtime-probe-document'))
  await pause(250)

  if (
    server.probeRequests() !== 0 ||
    runtime.getRequestBlockerBlockedRequestCount() === 0 ||
    runtime.getBlockedRequestCount(guest.id) === 0
  ) {
    throw new Error('the Preview request blocker did not cancel and count a webview request')
  }
}

async function checkPermissionShim(popup: PreviewUblockOwnerPopupWindow): Promise<void> {
  // Probe the object uBOL itself reads: newer Chromium has a `browser` namespace of its own.
  const probe = (await popup.webContents.executeJavaScript(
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
  )) as { available?: unknown; coveredOrigin?: unknown; unsupportedPermissionRejected?: unknown } | null

  if (!probe?.available || probe.coveredOrigin !== true || !probe.unsupportedPermissionRejected) {
    throw new Error(`uBlock Origin Lite popup permission compatibility is incomplete: ${JSON.stringify(probe)}`)
  }
}

async function checkExtensionPages(popup: PreviewUblockOwnerPopupWindow, state: PreviewUblockState): Promise<void> {
  if ((await popup.webContents.executeJavaScript('chrome.runtime.id')) !== state.extensionId) {
    throw new Error('uBlock Origin Lite popup could not access the extension runtime')
  }

  await checkPermissionShim(popup)

  const completeLevel = await popup.webContents.executeJavaScript(
    `(async () => chrome.runtime.sendMessage({ what: 'setDefaultFilteringMode', level: 3 }))()`
  )

  if (completeLevel !== 3) {
    throw new Error('uBlock Origin Lite could not persist complete default filtering mode')
  }

  await popup.loadURL(state.popupUrl!)

  const persistedLevel = await popup.webContents.executeJavaScript(
    `(async () => chrome.runtime.sendMessage({ what: 'getDefaultFilteringMode' }))()`
  )

  if (persistedLevel !== 3) {
    throw new Error('uBlock Origin Lite default filtering mode did not persist after popup reload')
  }

  await popup.loadURL(state.dashboardUrl!)

  const matchResult = await popup.webContents.executeJavaScript(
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
}

export async function runPreviewUblockSmoke(
  runtime: PreviewUblockRuntime,
  { createOwnerWindow, findPopupWindow, getGuest, previewSession }: PreviewUblockSmokeDependencies
): Promise<void> {
  let ownerWindow: PreviewUblockOwnerWindow | null = null
  let server: SmokeServer | null = null
  let fixture: string | null = null
  let popupWindow: PreviewUblockOwnerPopupWindow | null = null
  let cleanupError: Error | null = null

  try {
    const state = await runtime.setEnabled(true)

    if (!state.available || !state.rulesetsReady || !state.dashboardUrl || !state.popupUrl) {
      const reason = state.operation.failure?.message ?? 'no reason reported'
      throw new Error(`uBlock Origin Lite did not become available: ${reason}`)
    }

    ownerWindow = createOwnerWindow()
    server = await startSmokeServer()

    const blockedDocument = server.url('/blocked')
    const guest = await checkFirstNavigation(runtime, ownerWindow, getGuest, blockedDocument)

    await checkListChanges(runtime, guest, state.dashboardUrl, blockedDocument)
    await guest.loadURL(server.url('/clear'))
    fixture = writeRequestBlockerFixture(server.url('/runtime-probe.png'))
    await checkRequestCancellation(runtime, guest, server, fixture)

    // The popup closes itself on blur, so nothing may touch the webviews from here on.
    await runtime.openPopup(ownerWindow)
    popupWindow = findPopupWindow(ownerWindow)

    if (!popupWindow || popupWindow.isDestroyed() || popupWindow.webContents.session !== previewSession) {
      throw new Error('uBlock Origin Lite popup window was not created in the Preview session')
    }

    // A click elsewhere during the checks would close the popup and leave them waiting forever.
    // Closing on blur is covered by preview-ublock-popup.test.ts.
    popupWindow.removeAllListeners('blur')
    await checkExtensionPages(popupWindow, state)
  } finally {
    await server?.close()

    if (fixture) {
      fs.rmSync(fixture, { force: true, recursive: true })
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
