import { useCallback, useState } from 'react'

import { useI18n } from '@/i18n'
import { downloadBlob, downloadFilename, imageFilename } from '@/lib/download'
import { notify, notifyError } from '@/store/notifications'

function isMissingIpcHandler(error: unknown): boolean {
  const message = error instanceof Error ? error.message : typeof error === 'string' ? error : ''

  return message.includes("No handler registered for 'hermes:saveImageFromUrl'")
}

/** The main process can only resolve data:, file: and http(s) URLs. Anything
 *  else (a renderer-only blob: from a pasted or generated image) has to be
 *  read here, or the bridge rejects it with ERR_INVALID_PROTOCOL. */
function canSaveThroughIpc(src: string): boolean {
  return /^(data:|file:|https?:)/i.test(src)
}

async function startBrowserDownload(src: string) {
  const response = await fetch(src)

  if (!response.ok) {
    throw new Error(`Could not fetch image: ${response.status}`)
  }

  const blob = await response.blob()
  downloadBlob(blob, downloadFilename(src, blob.type))
}

/** Save an image to disk via the desktop IPC bridge, falling back to a browser
 *  download when the handler is unavailable (older shell / web preview). */
export function useImageDownload(src?: string) {
  const { t } = useI18n()
  const copy = t.desktop
  const [saving, setSaving] = useState(false)

  const download = useCallback(async () => {
    if (!src || saving) {
      return
    }

    setSaving(true)

    try {
      if (window.hermesDesktop?.saveImageFromUrl && canSaveThroughIpc(src)) {
        if (await window.hermesDesktop.saveImageFromUrl(src)) {
          notify({ kind: 'success', title: copy.imageSaved, message: imageFilename(src) })
        }

        return
      }

      await startBrowserDownload(src)
    } catch (error) {
      if (isMissingIpcHandler(error)) {
        try {
          await startBrowserDownload(src)
          notify({ kind: 'info', title: copy.downloadStarted, message: copy.restartToUseSaveImage })
        } catch (fallbackError) {
          notifyError(fallbackError, copy.restartToSaveImages, { durationMs: 0 })
        }

        return
      }

      notifyError(error, copy.imageDownloadFailed, { durationMs: 0 })
    } finally {
      setSaving(false)
    }
  }, [copy, saving, src])

  return { download, saving }
}
