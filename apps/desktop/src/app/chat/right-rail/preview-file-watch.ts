import { fileUrlToNativePath } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { type RefObject, useCallback, useEffect, useMemo, useState } from 'react'

import { sessionFileOwnerScope } from '@/api/client'
import type { Translations } from '@/i18n'
import {
  desktopFsCacheKey,
  type DesktopFsSessionScope,
  isDesktopFsRemoteMode,
  isReadFileErrorResult,
  previewFileScope,
  readDesktopFileDataUrl
} from '@/lib/desktop-fs'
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
  const documentScope = target.documentScope

  useEffect(() => {
    const scope = previewFileScope(sessionId, documentScope)
    const serverBacked = hostHas('serverBackedPreviewWatch')

    if (
      target.kind !== 'file' ||
      (!serverBacked && isDesktopFsRemoteMode(scope)) ||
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

    const watchSession = scope.sessionId || undefined
    const owner = serverBacked && (scope.owner ?? (watchSession ? sessionFileOwnerScope(watchSession) : null))
    const started = owner
      ? window.hermesDesktop.watchPreviewFile(target.url, { ...owner, sessionId: watchSession })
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

        // Reconcile once after establishing a server-backed watch: an edit that
        // landed between the pre-mount/parallel initial read and the first
        // `/api/fs/stat` baseline would otherwise never trigger a stamp delta.
        if (serverBacked) {
          reloadPreview()
        }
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
  }, [appendConsoleEntry, copy, documentScope, fsScopeKey, reloadPreview, sessionId, target.kind, target.url])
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
  const documentScope = target.documentScope
  const scope = useMemo(() => previewFileScope(sessionId, documentScope), [sessionId, documentScope])
  const fsScopeKey = desktopFsCacheKey(useStore($connection))
  const key = `${target.url}\0${target.dataUrl ?? ''}\0${JSON.stringify(scope)}\0${fsScopeKey}`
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

    void readDesktopFileDataUrl(filePath, scope)
      .then(raw => {
        if (!active) {
          return
        }

        const validated = validatedRemoteHtmlDataUrl(raw)

        if (validated) {
          setRefreshed(prev => {
            const current = prev?.forKey === key ? prev.dataUrl : target.dataUrl

            return validated === current ? prev : { dataUrl: validated, forKey: key }
          })
        }
      })
      .catch(() => {
        // Keep the last rendered snapshot on a transient read error; the next edit or reload retries.
      })

    return () => {
      active = false
    }
  }, [isRemoteHtml, key, reloadState.forKey, reloadState.seq, scope, target.dataUrl, target.path, target.source, target.url])

  const dataUrl = refreshed?.forKey === key ? refreshed.dataUrl : target.dataUrl
  const document = useMemo(() => (isRemoteHtml && dataUrl ? remoteHtmlPreviewDocument(dataUrl) : null), [dataUrl, isRemoteHtml])

  return { dataUrl, document, reload }
}

/** Handles watch-driven background refreshes for `LocalFilePreview`: while the
 *  spot editor is open, checks for stale-on-disk divergence and surfaces the
 *  conflict banner without closing the editor or discarding unsaved drafts;
 *  otherwise triggers a quiet reload that preserves the selected view mode. */
export function useLocalFileAutoRefresh(
  autoReloadKey: number,
  filePath: string,
  scope: DesktopFsSessionScope,
  editingRef: RefObject<boolean>,
  baselineRef: RefObject<string>,
  setConflict: (value: boolean) => void,
  setSelfReload: (updater: (n: number) => number) => void,
  readText: (filePath: string, scope: DesktopFsSessionScope) => Promise<{ binary?: boolean; text?: string }>
): void {
  useEffect(() => {
    if (autoReloadKey === 0) {
      return
    }

    if (!editingRef.current) {
      setSelfReload(n => n + 1)

      return
    }

    let active = true

    void readText(filePath, scope)
      .then(current => {
        if (active && editingRef.current && !current.binary && (current.text ?? '') !== baselineRef.current) {
          setConflict(true)
        }
      })
      .catch(() => {
        // Keep the editor and unsaved draft intact on transient read errors; Save still checks disk.
      })

    return () => {
      active = false
    }
  }, [autoReloadKey, baselineRef, editingRef, filePath, readText, scope, setConflict, setSelfReload])
}

export async function resolveBinaryPreviewDataUrl(
  filePath: string,
  initialDataUrl: string | undefined,
  forceRefresh: boolean,
  sessionId?: string
): Promise<string> {
  if (!forceRefresh && initialDataUrl) {
    return initialDataUrl
  }

  if (filePath && !/^(?:data:|blob:)/i.test(filePath)) {
    return readDesktopFileDataUrl(filePath, { sessionId })
  }

  return initialDataUrl || ''
}

export function usePreviewReloads(
  setLoadError: (error: null) => void,
  isRemoteHtml: boolean,
  isRemoteHtmlTarget: boolean,
  isWebPreview: boolean,
  navigationRef: RefObject<{ reload?: () => void } | null>,
  reloadRemoteHtml: () => void,
  targetUrl: string,
  webviewRef: RefObject<{ reloadIgnoringCache?: () => void } | null>
) {
  const [localReloadKey, setLocalReloadKey] = useState(0)
  const [localAutoReload, setLocalAutoReload] = useState<{ forUrl: string; seq: number }>({ forUrl: '', seq: 0 })

  const trigger = useCallback(
    (preserveEditor: boolean) => {
      setLoadError(null)

      if (isRemoteHtmlTarget) {
        reloadRemoteHtml()
      }

      if (!isWebPreview) {
        if (preserveEditor) {
          setLocalAutoReload(prev => ({ forUrl: targetUrl, seq: prev.forUrl === targetUrl ? prev.seq + 1 : 1 }))
        } else {
          setLocalReloadKey(key => key + 1)
        }

        return
      }

      if (isRemoteHtml) {
        return
      }

      if (webviewRef.current?.reloadIgnoringCache) {
        webviewRef.current.reloadIgnoringCache()
      } else {
        navigationRef.current?.reload?.()
      }
    },
    [isRemoteHtml, isRemoteHtmlTarget, isWebPreview, navigationRef, reloadRemoteHtml, setLoadError, targetUrl, webviewRef]
  )

  const reloadPreview = useCallback(() => trigger(false), [trigger])
  const autoRefreshPreview = useCallback(() => trigger(true), [trigger])

  return {
    autoRefreshPreview,
    localAutoReloadKey: localAutoReload.forUrl === targetUrl ? localAutoReload.seq : 0,
    localReloadKey,
    reloadPreview
  }
}
