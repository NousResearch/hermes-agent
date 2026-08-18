import { useCallback, useState } from 'react'

import { useI18n } from '@/i18n'
import { downloadBlob, downloadFilename, imageFilename } from '@/lib/download'
import { notify, notifyError } from '@/store/notifications'

function isMissingIpcHandler(error: unknown): boolean {
  const message = error instanceof Error ? error.message : typeof error === 'string' ? error : ''

  return message.includes("No handler registered for 'hermes:saveImageFromUrl'")
}

async function startBrowserDownload(src: string, preferredFilename?: string) {
  const response = await fetch(src)

  if (!response.ok) {
    throw new Error(`Could not fetch image: ${response.status}`)
  }

  const blob = await response.blob()
  downloadBlob(blob, downloadFilename(src, blob.type, preferredFilename))
}

/** Save an image to disk via the desktop IPC bridge, falling back to a browser
 *  download when the handler is unavailable (older shell / web preview). */
export function useImageDownload(src?: string, preferredFilename?: string) {
  const { t } = useI18n()
  const copy = t.desktop
  const [saving, setSaving] = useState(false)

  const download = useCallback(async () => {
    if (!src || saving) {
      return
    }

    setSaving(true)

    try {
      if (window.hermesDesktop?.saveImageFromUrl) {
        if (
          await window.hermesDesktop.saveImageFromUrl({
            url: src,
            suggestedName: imageFilename(src, preferredFilename)
          })
        ) {
          notify({ kind: 'success', title: copy.imageSaved, message: imageFilename(src, preferredFilename) })
        }

        return
      }

      await startBrowserDownload(src, preferredFilename)
    } catch (error) {
      if (isMissingIpcHandler(error)) {
        try {
          await startBrowserDownload(src, preferredFilename)
          notify({ kind: 'info', title: copy.downloadStarted, message: copy.restartToUseSaveImage })
        } catch (fallbackError) {
          notifyError(fallbackError, copy.restartToSaveImages)
        }

        return
      }

      notifyError(error, copy.imageDownloadFailed)
    } finally {
      setSaving(false)
    }
  }, [copy, preferredFilename, saving, src])

  return { download, saving }
}
