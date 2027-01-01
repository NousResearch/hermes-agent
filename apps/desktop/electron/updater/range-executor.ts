import type { RequestOptions } from 'node:http'

import type { Logger } from 'electron-updater'
import type { DownloadUpdateOptions } from 'electron-updater/out/AppUpdater'
import { ElectronHttpExecutor } from 'electron-updater/out/electronHttpExecutor'

type UpdateFile = 'macOS ZIP' | 'Linux AppImage'

const MAX_RANGE_ATTEMPTS = 3

// electron-updater's differential downloaders don't abort a request on cancellation, and Electron
// never emits the Node 'socket' event that arms its timeout. Guard just the range requests.
class RangeExecutor extends ElectronHttpExecutor {
  rangeIgnored = false
  readonly os: string

  constructor(
    private readonly file: UpdateFile,
    private readonly transport: ElectronHttpExecutor,
    private readonly token: DownloadUpdateOptions['cancellationToken']
  ) {
    super()
    this.os = file.split(' ')[0]
  }

  override createRequest(options: RequestOptions, callback: (response: Electron.IncomingMessage) => void) {
    return this.transport.createRequest(options, callback)
  }

  override addErrorAndTimeoutHandlers(request: Electron.ClientRequest, reject: (error: Error) => void): void {
    this.transport.addErrorAndTimeoutHandlers(request, reject)
    const stop = (reason: string) => {
      reject(new Error(reason))
      request.abort()
    }
    const cancel = () => stop(`${this.os} delta cancelled`)
    const idle = setTimeout(() => stop(`${this.os} delta stalled`), 120_000)

    const settle = () => {
      clearTimeout(idle)
      this.token.removeListener('cancel', cancel)
    }

    // Electron emits the request's 'close' before its response arrives, so that can't end the guard.
    request.once('abort', settle)
    request.once('error', settle)
    request.once('response', response => {
      response.once('end', settle)
      response.once('error', settle)
      response.once('aborted', settle)
      response.once('error', reject)
      response.once('aborted', () => reject(new Error(`${this.os} range response aborted`)))
      // A proxy can ignore Range and return the entire file. Don't drain that body in parallel
      // with the updater's verified full download.
      if (response.statusCode !== 206) {
        this.rangeIgnored = response.statusCode === 200
        stop(`Expected a partial ${this.file}, got HTTP ${response.statusCode}`)

        return
      }

      response.on('data', () => idle.refresh())
    })

    if (this.token.cancelled) {
      queueMicrotask(cancel)
    } else {
      this.token.once('cancel', cancel)
    }
  }
}

/** Run a delta whose range requests stop at the first answer that is not partial content. */
export async function downloadRanges(
  file: UpdateFile,
  transport: ElectronHttpExecutor,
  token: DownloadUpdateOptions['cancellationToken'],
  logger: Logger,
  download: (ranges: ElectronHttpExecutor) => Promise<void>
): Promise<void> {
  // The CDN sometimes answers a range request with the whole file. The next request usually works.
  for (let attempt = 1; ; attempt++) {
    const ranges = new RangeExecutor(file, transport, token)

    try {
      await download(ranges)

      return
    } catch (error) {
      if (!ranges.rangeIgnored || attempt === MAX_RANGE_ATTEMPTS || token.cancelled) {
        throw error
      }

      logger.warn(`The server ignored a ${ranges.os} range request, retrying the delta: ${error}`)
    }
  }
}
