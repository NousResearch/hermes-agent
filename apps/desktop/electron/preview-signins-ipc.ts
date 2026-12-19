import path from 'node:path'

import { ipcMain, session } from 'electron'

import { previewPartitionForProfile } from './preview-guest-throttle'
import type * as PreviewSigninsModule from './preview-signins'

type PreviewSigninsHandler = (event: Electron.IpcMainInvokeEvent, payload: unknown) => unknown

const PREVIEW_SIGNINS_CHANNELS = [
  'hermes:preview-signins:sync',
  'hermes:preview-signins:profile-renamed',
  'hermes:preview-signins:profile-deleted'
] as const

/** Lazily registers the preview-signins IPC handlers so `preview-signins.ts` stays off Electron main boot. */
export function registerLazyPreviewSignins(opts: {
  userData: string
  resolveRoute: PreviewSigninsModule.PreviewSigninsDeps['resolveRoute']
  exportSignins: (
    profile: string,
    runSigninExport: typeof PreviewSigninsModule.runSigninExport
  ) => ReturnType<PreviewSigninsModule.PreviewSigninsDeps['exportSignins']>
  log: PreviewSigninsModule.PreviewSigninsDeps['log']
}): void {
  let handlersPromise: Promise<Map<string, PreviewSigninsHandler>> | null = null

  const loadHandlers = () => {
    if (!handlersPromise) {
      handlersPromise = import('./preview-signins').then(mod => {
        const handlers = new Map<string, PreviewSigninsHandler>()

        mod.registerPreviewSigninsIpc(
          {
            handle: (channel: string, handler: PreviewSigninsHandler) => {
              handlers.set(channel, handler)
            }
          } as Pick<Electron.IpcMain, 'handle'>,
          {
            session: (profile: string) => session.fromPartition(previewPartitionForProfile(profile)),
            store: new mod.PreviewSigninsRecord(path.join(opts.userData, mod.PREVIEW_SIGNINS_RECORD_FILE)),
            resolveRoute: opts.resolveRoute,
            exportSignins: profile => opts.exportSignins(profile, mod.runSigninExport),
            log: opts.log
          }
        )

        return handlers
      })
    }

    return handlersPromise
  }

  for (const channel of PREVIEW_SIGNINS_CHANNELS) {
    ipcMain.handle(channel, async (event, payload) => {
      const handlers = await loadHandlers()
      const handler = handlers.get(channel)

      return handler ? handler(event, payload) : undefined
    })
  }
}
