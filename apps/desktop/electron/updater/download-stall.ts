import type { AppUpdater } from 'electron-updater'
import type { ElectronHttpExecutor } from 'electron-updater/out/electronHttpExecutor'

/** An update download fails after this long without a byte, never for being slow. */
export const DOWNLOAD_STALL_MS = 120_000

/**
 * electron-updater arms its own timeout on Node's 'socket' event, which Electron's requests never
 * emit, so a connection that goes quiet would leave its update waiting for ever.
 */
export function failStalledDownloads(updater: AppUpdater): void {
  // AppUpdater initializes this with its own session, but omits it from its .d.ts. A test updater may have none.
  const executor = (updater as unknown as { httpExecutor?: ElectronHttpExecutor | null }).httpExecutor

  if (!executor?.addErrorAndTimeoutHandlers) {
    return
  }

  const upstream = executor.addErrorAndTimeoutHandlers.bind(executor)

  executor.addErrorAndTimeoutHandlers = (request: Electron.ClientRequest, reject: (error: Error) => void): void => {
    upstream(request, reject)

    const idle = setTimeout(() => {
      reject(new Error(`The update download stopped: nothing arrived for ${DOWNLOAD_STALL_MS / 1000} seconds.`))
      request.abort()
    }, DOWNLOAD_STALL_MS)

    const settle = (): void => clearTimeout(idle)

    // Electron emits the request's 'close' before its response arrives, so that can't end the wait.
    request.once('abort', settle)
    request.once('error', settle)
    request.once('response', response => {
      response.on('data', () => idle.refresh())
      response.once('end', settle)
      response.once('error', settle)
      response.once('aborted', settle)
    })
  }
}
