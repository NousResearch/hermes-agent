/**
 * The in-app Browser's user agent: the Chromium it is, without the app and
 * Electron names. Also bundled into the guest preload, so no Electron or Node
 * imports here.
 */

import type { Session } from 'electron'

import { afterPrintBlock } from './preview-guest-print-block'

/**
 * Electron builds its default user agent as Chrome's plus `<app name>/<version>`
 * before `Chrome/` and `Electron/<version>` after it. Drop every product token
 * between the engine and `Chrome/` (whatever the app is named: packaged, dev,
 * nightly or a renamed build) and the `Electron/` token; leave the rest as-is.
 */
export function chromiumUserAgent(userAgent: string): string {
  if (!/\sChrome\/\d+(?:\.\d+)+\s/.test(userAgent)) {
    return userAgent
  }

  return userAgent
    .replace(/(\(KHTML, like Gecko\))(?:\s+(?!Chrome\/)\S+)+(?=\s+Chrome\/)/, '$1')
    .replace(/\s+Electron\/\S+/g, '')
}

export type PreviewWorkerSession = Partial<Pick<Session, 'registerPreloadScript' | 'webRequest'>>

/**
 * `session.setUserAgent` does not reach service and shared workers: Chromium
 * starts those with the process-wide user agent. `app.userAgentFallback` would
 * change that one, for the workers of every other session too, so correct this
 * session's workers instead: the header as a request leaves, and what a service
 * worker reads through a preload. Electron has no preload for shared workers.
 *
 * The first page of a popup starts that way too. A preload set on its window does
 * not run there; one registered on the session does, before the page's scripts.
 */
export function applyPreviewWorkerUserAgent(
  session: PreviewWorkerSession,
  electronUserAgent: string,
  preloadPath: string
): void {
  session.webRequest?.onBeforeSendHeaders({ urls: ['http://*/*', 'https://*/*', 'ws://*/*', 'wss://*/*'] }, (details, callback) => {
    const name = Object.keys(details.requestHeaders).find(header => header.toLowerCase() === 'user-agent')

    const answer =
      name && details.requestHeaders[name] === electronUserAgent
        ? { requestHeaders: { ...details.requestHeaders, [name]: chromiumUserAgent(electronUserAgent) } }
        : {}

    afterPrintBlock(details.webContents, details.resourceType, () => callback(answer))
  })
  session.registerPreloadScript?.({ filePath: preloadPath, type: 'service-worker' })
  session.registerPreloadScript?.({ filePath: preloadPath.replace('guest-preload', 'popup-preload'), type: 'frame' })
}

interface WorkerBridge {
  executeInMainWorld(script: { args?: unknown[]; func: (...args: never[]) => unknown }): unknown
}

/** Runs in a preload, before the first script of a service worker or of a popup's first page. */
export function correctUserAgent(bridge: WorkerBridge): void {
  const current = bridge.executeInMainWorld({ func: () => navigator.userAgent }) as string

  // Serialized into that world, so it may use only its arguments. A nested function must be a
  // method: the bundler wraps any other kind in a helper that does not exist there.
  bridge.executeInMainWorld({
    args: [chromiumUserAgent(current)],
    func: (userAgent: string) => {
      const prototype = Object.getPrototypeOf(navigator) as object
      const values = { appVersion: userAgent.replace(/^Mozilla\//, ''), userAgent }

      for (const [name, value] of Object.entries(values)) {
        Object.defineProperty(prototype, name, {
          ...Object.getOwnPropertyDescriptor(prototype, name),
          get() {
            return value
          }
        })
      }
    }
  })
}
