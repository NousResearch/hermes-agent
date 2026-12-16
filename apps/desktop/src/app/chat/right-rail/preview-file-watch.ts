import { fileUrlToNativePath } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { type RefObject, useCallback, useEffect, useEffectEvent, useMemo, useRef, useState } from 'react'

import { sessionFileOwnerScope } from '@/api/client'
import type { Translations } from '@/i18n'
import {
  desktopFsCacheKey,
  type DesktopFsSessionScope,
  isDesktopFsRemoteMode,
  isReadFileErrorResult,
  previewFileScope,
  readDesktopFileDataUrl,
  readDesktopFileText
} from '@/lib/desktop-fs'
import { hostHas } from '@/lib/host-capabilities'
import { composeRemotePreview, decodeRemoteHtml, validatedRemoteHtmlDataUrl } from '@/lib/local-preview'
import type { PreviewTarget } from '@/store/preview'
import { $connection } from '@/store/session'

import type { PreviewNavigationSurface } from './preview-browser-frame'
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
  reloadPreview: (reopen?: AbortSignal) => void
): void {
  const fsScopeKey = desktopFsCacheKey(useStore($connection))
  const documentScope = target.documentScope
  const reopenDocument = useEffectEvent((signal: AbortSignal) => reloadPreview(signal))

  // Each card click captures a fresh scope. A mounted guest may have followed
  // a link, or the previous watch may still have a disk change queued.
  useEffect(() => {
    if (documentScope && target.previewKind === 'html' && target.renderMode !== 'source') {
      const controller = new AbortController()
      reopenDocument(controller.signal)
      return () => controller.abort()
    }
  }, [documentScope, target.previewKind, target.renderMode])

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

// Transient targets start in source mode. Only an explicit Preview selection
// requests full markup. Never put that payload in the tab store or editor.
function useFullHtml(target: PreviewTarget, key: string, enabled: boolean, reload: number, scope: DesktopFsSessionScope) {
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

    void readDesktopFileText(target.path || target.source, scope, true)
      .then(result => {
        // An older gateway ignores full_html and sends only the first 512 KiB.
        const valid = !result.truncated && !result.binary && result.mimeType === 'text/html'

        accept(active && valid ? composeRemotePreview(result.text) : null)
      })
      .catch(() => accept(null))

    return () => {
      active = false
    }
  }, [enabled, key, reload, scope, target.path, target.source])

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
  const documentScope = target.documentScope
  const scope = useMemo(() => previewFileScope(sessionId, documentScope), [sessionId, documentScope])
  const fsScopeKey = desktopFsCacheKey(useStore($connection))
  const key = `${target.url}\0${target.dataUrl ?? ''}\0${JSON.stringify(scope)}\0${fsScopeKey}`
  const [reloadState, setReloadState] = useState<{ forKey: string; seq: number }>({ forKey: '', seq: 0 })
  const [refreshed, setRefreshed] = useState<{ dataUrl: string; forKey: string } | null>(null)

  const full = useFullHtml(target, key, isRemoteHtml && !target.dataUrl, reloadState.seq, scope)

  const reload = useCallback(() => {
    setReloadState(prev => ({ forKey: key, seq: prev.seq + 1 }))
  }, [key])

  useEffect(() => {
    if (!isRemoteHtml || !target.dataUrl || reloadState.seq === 0 || reloadState.forKey !== key) {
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
  const inline = useMemo(() => (isRemoteHtml && dataUrl ? composeRemotePreview(decodeRemoteHtml(dataUrl)) : null), [dataUrl, isRemoteHtml])
  const preview = full?.preview ?? inline

  return { dataUrl, document: preview?.document ?? null, scripts: preview?.scripts ?? false, fullRead: Boolean(full), reload }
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
  scope: DesktopFsSessionScope
): Promise<string> {
  if (!forceRefresh && initialDataUrl) {
    return initialDataUrl
  }

  if (filePath && !/^(?:data:|blob:)/i.test(filePath)) {
    return readDesktopFileDataUrl(filePath, scope)
  }

  return initialDataUrl || ''
}

/** A native file's address bar and its document card share one pending load.
 * Electron may start accepting loadURL before the first dom-ready event, so
 * even a successful call must retire an earlier deferred navigation. */
function queueFileNavigation(ref: RefObject<PreviewNavigationSurface | null>) {
  const guest = ref.current
  if (!(guest instanceof HTMLElement)) {
    return
  }

  let cancel: (() => void) | undefined
  const surface: PreviewNavigationSurface = {
    reload: () => guest.reload?.(),
    loadURL(url) {
      cancel?.()
      try {
        return guest.loadURL?.(url) ?? Promise.resolve()
      } catch {
        return new Promise<void>((resolve, reject) => {
          const ready = () => {
            cancel = undefined
            try {
              resolve(guest.loadURL?.(url))
            } catch (error) {
              reject(error)
            }
          }
          cancel = () => {
            cancel = undefined
            guest.removeEventListener('dom-ready', ready)
            resolve()
          }
          guest.addEventListener('dom-ready', ready, { once: true })
        })
      }
    }
  }
  ref.current = surface
  return {
    surface,
    unbind() {
      cancel?.()
      if (ref.current === surface) {
        ref.current = guest
      }
    }
  }
}

function useFileNavigation(ref: RefObject<PreviewNavigationSurface | null>, enabled: boolean) {
  const binding = useRef<ReturnType<typeof queueFileNavigation>>(undefined)
  const unbind = useCallback(() => {
    binding.current?.unbind()
    binding.current = undefined
  }, [])
  const bind = useCallback(() => {
    if (!enabled || binding.current?.surface === ref.current) {
      return
    }
    unbind()
    binding.current = queueFileNavigation(ref)
  }, [enabled, ref, unbind])

  // PreviewPane installs its guest later in the effect pass. It can replace
  // that guest even at the same URL (e.g. after a locale change).
  useEffect(() => {
    if (!enabled) {
      return
    }
    let active = true
    queueMicrotask(() => {
      if (active) {
        bind()
      }
    })
    return () => {
      active = false
    }
  })
  useEffect(() => (enabled ? unbind : undefined), [enabled, unbind])
  return bind
}

export function usePreviewReloads(
  setLoadError: (error: { description: string; url: string } | null) => void,
  isRemoteHtml: boolean,
  isRemoteHtmlTarget: boolean,
  isWebPreview: boolean,
  navigationRef: RefObject<PreviewNavigationSurface | null>,
  reloadRemoteHtml: () => void,
  targetUrl: string,
  webviewRef: RefObject<{ reloadIgnoringCache?: () => void } | null>
) {
  const [localReloadKey, setLocalReloadKey] = useState(0)

  const bindFileNavigation = useFileNavigation(navigationRef, isWebPreview && !isRemoteHtmlTarget && targetUrl.startsWith('file:'))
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

      try {
        if (webviewRef.current?.reloadIgnoringCache) {
          webviewRef.current.reloadIgnoringCache()
        } else {
          navigationRef.current?.reload?.()
        }
      } catch {
        // Electron throws until the guest attaches. Its first load is still
        // ahead, so there is nothing stale to reload.
      }
    },
    [isRemoteHtml, isRemoteHtmlTarget, isWebPreview, navigationRef, reloadRemoteHtml, setLoadError, targetUrl, webviewRef]
  )

  const reloadPreview = useCallback(() => trigger(false), [trigger])
  const autoRefreshPreview = useCallback(
    (reopen?: AbortSignal) => {
      if (!reopen) {
        trigger(true)
        return
      }

      bindFileNavigation()
      const guest = navigationRef.current
      if (!isWebPreview || isRemoteHtmlTarget || !guest?.loadURL) {
        return
      }
      setLoadError(null)
      void guest.loadURL(targetUrl)?.catch(error => {
        if (!reopen.aborted && navigationRef.current === guest && error?.code !== 'ERR_ABORTED') {
          setLoadError({ description: error instanceof Error ? error.message : String(error), url: targetUrl })
        }
      })
    },
    [bindFileNavigation, isRemoteHtmlTarget, isWebPreview, navigationRef, setLoadError, targetUrl, trigger]
  )

  return {
    autoRefreshPreview,
    localAutoReloadKey: localAutoReload.forUrl === targetUrl ? localAutoReload.seq : 0,
    localReloadKey,
    reloadPreview
  }
}