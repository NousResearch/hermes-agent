import { fileUrlToNativePath } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { type RefObject, useCallback, useEffect, useMemo, useState } from 'react'

import { sessionFileOwnerScope } from '@/api/client'
import type { Translations } from '@/i18n'
import {
  desktopFsCacheKey,
  isDesktopFsRemoteMode,
  isReadFileErrorResult,
  readDesktopFileDataUrl,
  readDesktopFileText
} from '@/lib/desktop-fs'
import { hostHas } from '@/lib/host-capabilities'
import { composeRemotePreview, decodeRemoteHtml, validatedRemoteHtmlDataUrl } from '@/lib/local-preview'
import type { PreviewTarget } from '@/store/preview'
import { $connection } from '@/store/session'

import { compactUrl } from './preview-console'
import type { ConsoleEntry } from './preview-console-state'
import type { DiskText } from './preview-disk-conflict'

const FILE_RELOAD_DEBOUNCE_MS = 200

/** Whether `usePreviewFileWatch` can report edits to this chat's files. Not for the Desktop app on a
 *  remote gateway, where a file can change unseen. */
export function previewFileIsWatched(sessionId: string | undefined): boolean {
  return Boolean(
    (hostHas('serverBackedPreviewWatch') || !isDesktopFsRemoteMode({ sessionId })) &&
    typeof window.hermesDesktop?.watchPreviewFile === 'function' &&
    typeof window.hermesDesktop.onPreviewFileChanged === 'function'
  )
}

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

    if (target.kind !== 'file' || !previewFileIsWatched(sessionId) || !window.hermesDesktop) {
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
  }, [appendConsoleEntry, copy, fsScopeKey, reloadPreview, sessionId, target.kind, target.url])
}

// Transient targets start in source mode. Only an explicit Preview selection
// requests full markup. Never put that payload in the tab store or editor.
function useFullHtml(target: PreviewTarget, key: string, enabled: boolean, reload: number, sessionId?: string) {
  const [snapshot, setSnapshot] = useState<{ key: string; preview: ReturnType<typeof composeRemotePreview> }>()

  useEffect(() => {
    if (!enabled) {
      return
    }

    let active = true

    const accept = (preview: ReturnType<typeof composeRemotePreview>) => {
      if (active) {
        // As with inline HTML, a failed refresh keeps this file's last good
        // document. Never reuse it across files, sessions or connections.
        setSnapshot(previous => (!preview && previous?.key === key ? previous : { key, preview }))
      }
    }

    void readDesktopFileText(target.path || target.source, { sessionId }, true)
      .then(result => {
        // An older gateway ignores full_html and sends only the first 512 KiB.
        const valid = !result.truncated && !result.binary && result.mimeType === 'text/html'

        accept(active && valid ? composeRemotePreview(result.text) : null)
      })
      .catch(() => accept(null))

    return () => {
      active = false
    }
  }, [enabled, key, reload, sessionId, target.path, target.source])

  return snapshot?.key === key ? snapshot : undefined
}

/** Keeps an authenticated remote/browser HTML preview's isolated `srcDoc` fresh
 *  when `reload()` is called after a file-change event, without mutating `$previewTabs`. */
export function useRemoteHtmlPreviewData(
  target: PreviewTarget,
  isRemoteHtml: boolean,
  sessionId?: string
): {
  dataUrl: string | undefined
  document: null | string
  scripts: boolean
  fullRead: boolean
  reload: () => void
} {
  const fsScopeKey = desktopFsCacheKey(useStore($connection))
  const key = `${target.url}\0${target.dataUrl ?? ''}\0${sessionId ?? ''}\0${fsScopeKey}`
  const [reloadState, setReloadState] = useState<{ forKey: string; seq: number }>({ forKey: '', seq: 0 })
  const [refreshed, setRefreshed] = useState<{ dataUrl: string; forKey: string } | null>(null)

  const full = useFullHtml(target, key, isRemoteHtml && !target.dataUrl, reloadState.seq, sessionId)

  const reload = useCallback(() => {
    setReloadState(prev => ({ forKey: key, seq: prev.seq + 1 }))
  }, [key])

  useEffect(() => {
    if (!isRemoteHtml || !target.dataUrl || reloadState.seq === 0 || reloadState.forKey !== key) {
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
  }, [
    isRemoteHtml,
    key,
    reloadState.forKey,
    reloadState.seq,
    sessionId,
    target.dataUrl,
    target.path,
    target.source,
    target.url
  ])

  const dataUrl = refreshed?.forKey === key ? refreshed.dataUrl : target.dataUrl
  const inline = useMemo(
    () => (isRemoteHtml && dataUrl ? composeRemotePreview(decodeRemoteHtml(dataUrl)) : null),
    [dataUrl, isRemoteHtml]
  )
  const preview = full?.preview ?? inline

  return {
    dataUrl,
    document: preview?.document ?? null,
    scripts: preview?.scripts ?? false,
    fullRead: Boolean(full),
    reload
  }
}

/** Handles watch-driven background refreshes for `LocalFilePreview`: while the
 *  spot editor is open, checks for stale-on-disk divergence and surfaces the
 *  conflict banner without closing the editor or discarding unsaved drafts;
 *  otherwise triggers a quiet reload that preserves the selected view mode. */
export function useLocalFileAutoRefresh(
  autoReloadKey: number,
  filePath: string,
  sessionId: string | undefined,
  editingRef: RefObject<boolean>,
  savingRef: RefObject<boolean>,
  baselineRef: RefObject<string>,
  onDiskChanged: (disk: DiskText) => void,
  setSelfReload: (updater: (n: number) => number) => void,
  readText: (filePath: string, sessionId?: string) => Promise<NonNullable<DiskText>>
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

    // The editor stays open over its own saves, and each one brings this check. A save in flight compares
    // the disk itself, and one that landed during the read makes what was read our own older text: read again.
    const check = async (): Promise<void> => {
      const baseline = baselineRef.current
      const current = await readText(filePath, sessionId)

      if (!active || !editingRef.current || savingRef.current || current.binary) {
        return
      }

      if (baselineRef.current !== baseline) {
        return check()
      }

      if ((current.text ?? '') !== baseline) {
        onDiskChanged(current)
      }
    }

    void check().catch(() => {
      // Keep the editor and unsaved draft intact on transient read errors; Save still checks disk.
    })

    return () => {
      active = false
    }
  }, [autoReloadKey, baselineRef, editingRef, filePath, onDiskChanged, readText, savingRef, sessionId, setSelfReload])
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
    (preserveEditor: boolean, cached = false) => {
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

      try {
        if (!cached && webviewRef.current?.reloadIgnoringCache) {
          webviewRef.current.reloadIgnoringCache()
        } else {
          navigationRef.current?.reload?.()
        }
      } catch {
        // Electron throws until the guest attaches. Its first load is still
        // ahead, so there is nothing stale to reload.
      }
    },
    [
      isRemoteHtml,
      isRemoteHtmlTarget,
      isWebPreview,
      navigationRef,
      reloadRemoteHtml,
      setLoadError,
      targetUrl,
      webviewRef
    ]
  )

  const reloadPreview = useCallback((cached?: unknown) => trigger(false, cached === true), [trigger])
  const autoRefreshPreview = useCallback(() => trigger(true), [trigger])

  return {
    autoRefreshPreview,
    localAutoReloadKey: localAutoReload.forUrl === targetUrl ? localAutoReload.seq : 0,
    localReloadKey,
    reloadPreview
  }
}
