import { fileUrlToNativePath } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { useCallback, useEffect, useMemo, useState } from 'react'

import { sessionFileOwnerScope } from '@/api/client'
import type { Translations } from '@/i18n'
import { desktopFsCacheKey, isDesktopFsRemoteMode, isReadFileErrorResult, readDesktopFileDataUrl } from '@/lib/desktop-fs'
import { hostHas } from '@/lib/host-capabilities'
import { remoteHtmlPreviewDocument, validatedRemoteHtmlDataUrl } from '@/lib/local-preview'
import type { PreviewTarget } from '@/store/preview'
import { $connection } from '@/store/session'

import { compactUrl } from './preview-console'
import type { ConsoleEntry } from './preview-console-state'

const FILE_RELOAD_DEBOUNCE_MS = 200

/** Watch a file preview for on-disk edits (Electron native fs.watch on local gateways,
 *  or server-backed `/api/fs/stat` polling in the browser Webapp) and coalesce bursts. */
export function usePreviewFileWatch(
  target: PreviewTarget,
  sessionId: string | undefined,
  copy: Translations['preview']['web'],
  appendConsoleEntry: (entry: Omit<ConsoleEntry, 'id'>) => void,
  reloadPreview: () => void
): void {
  const fsScopeKey = desktopFsCacheKey(useStore($connection))

  useEffect(() => {
    const serverBacked = hostHas('serverBackedPreviewWatch')

    if (
      target.kind !== 'file' ||
      (!serverBacked && isDesktopFsRemoteMode()) ||
      !window.hermesDesktop?.watchPreviewFile ||
      !window.hermesDesktop?.onPreviewFileChanged
    ) {
      return
    }

    let active = true
    let pendingReloadCount = 0
    let pendingReloadUrl = ''
    let reloadTimer: ReturnType<typeof setTimeout> | null = null
    let watchId = ''

    const flushReload = () => {
      if (!active || pendingReloadCount === 0) {
        return
      }

      const changedCount = pendingReloadCount
      const changedUrl = pendingReloadUrl

      pendingReloadCount = 0
      pendingReloadUrl = ''

      appendConsoleEntry({
        level: 1,
        message:
          changedCount === 1
            ? copy.fileChanged(compactUrl(changedUrl))
            : copy.filesChanged(changedCount, compactUrl(changedUrl))
      })

      reloadPreview()
    }

    const unsubscribe = window.hermesDesktop.onPreviewFileChanged(payload => {
      if (!active || payload.id !== watchId) {
        return
      }

      pendingReloadCount += 1
      pendingReloadUrl = payload.url

      if (reloadTimer) {
        clearTimeout(reloadTimer)
      }

      reloadTimer = setTimeout(() => {
        reloadTimer = null
        flushReload()
      }, FILE_RELOAD_DEBOUNCE_MS)
    })

    const owner = serverBacked && sessionId ? sessionFileOwnerScope(sessionId) : null
    const started = owner
      ? window.hermesDesktop.watchPreviewFile(target.url, { ...owner, sessionId })
      : window.hermesDesktop.watchPreviewFile(target.url)

    void started
      .then(watch => {
        // The file was already gone when the watch was requested (a restored
        // tab probing a deleted path): structured data, not a rejection. The
        // read below surfaces the tombstone; nothing to watch.
        if (isReadFileErrorResult(watch)) {
          return
        }

        if (!active) {
          void window.hermesDesktop?.stopPreviewFileWatch?.(watch.id)

          return
        }

        watchId = watch.id
      })
      .catch(error => {
        appendConsoleEntry({
          level: 2,
          message: copy.watchFailed(error instanceof Error ? error.message : String(error))
        })
      })

    return () => {
      active = false
      unsubscribe()

      if (reloadTimer) {
        clearTimeout(reloadTimer)
      }

      if (watchId) {
        void window.hermesDesktop?.stopPreviewFileWatch?.(watchId)
      }
    }
  }, [appendConsoleEntry, copy, fsScopeKey, reloadPreview, sessionId, target.kind, target.url])
}

/** Keeps an authenticated remote/browser HTML preview's sanitized `srcDoc` fresh
 *  when `reload()` is called after a file-change event, without mutating `$previewTabs`. */
export function useRemoteHtmlPreviewData(
  target: PreviewTarget,
  isRemoteHtml: boolean,
  sessionId?: string
): {
  dataUrl: string | undefined
  document: null | string
  reload: () => void
} {
  const fsScopeKey = desktopFsCacheKey(useStore($connection))
  const key = `${target.url}\0${target.dataUrl ?? ''}\0${sessionId ?? ''}\0${fsScopeKey}`
  const [reloadState, setReloadState] = useState<{ forKey: string; seq: number }>({ forKey: '', seq: 0 })
  const [refreshed, setRefreshed] = useState<{ dataUrl: string; forKey: string } | null>(null)

  const reload = useCallback(() => {
    setReloadState(prev => ({ forKey: key, seq: prev.seq + 1 }))
  }, [key])

  useEffect(() => {
    if (!isRemoteHtml || reloadState.seq === 0 || reloadState.forKey !== key) {
      return
    }

    let active = true
    const filePath = target.path || fileUrlToNativePath(target.url) || target.source

    void readDesktopFileDataUrl(filePath, { sessionId })
      .then(raw => {
        if (!active) {
          return
        }

        const validated = validatedRemoteHtmlDataUrl(raw)

        if (validated) {
          setRefreshed({ dataUrl: validated, forKey: key })
        }
      })
      .catch(() => {
        // Keep the last rendered snapshot on a transient read error; the next edit or reload retries.
      })

    return () => {
      active = false
    }
  }, [isRemoteHtml, key, reloadState.forKey, reloadState.seq, sessionId, target.path, target.source, target.url])

  const dataUrl = refreshed?.forKey === key ? refreshed.dataUrl : target.dataUrl
  const document = useMemo(() => (isRemoteHtml && dataUrl ? remoteHtmlPreviewDocument(dataUrl) : null), [dataUrl, isRemoteHtml])

  return { dataUrl, document, reload }
}
