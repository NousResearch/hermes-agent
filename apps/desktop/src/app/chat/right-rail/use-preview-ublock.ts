import { useStore } from '@nanostores/react'
import { type RefObject, useCallback, useEffect, useState } from 'react'

import { $previewUblock, $previewUblockBlockedRequestCounts, loadPreviewUblock } from '@/store/preview-ublock'

type PreviewGuestElement = EventTarget & { getWebContentsId?: () => number }

interface UsePreviewUblockOptions {
  failedToLoad: string
  isWebPreview: boolean
  setLoadError: (error: { description: string; url: string } | null) => void
  setLoading: (loading: boolean) => void
  webviewRef: RefObject<{ loadURL?: (url: string) => Promise<void> } | null>
}

/** One Preview tab's share of uBlock Origin Lite: its badge count, dashboard and popup. */
export function usePreviewUblock({
  failedToLoad,
  isWebPreview,
  setLoadError,
  setLoading,
  webviewRef
}: UsePreviewUblockOptions) {
  const { available, dashboardUrl, popupUrl, rulesetsReady } = useStore($previewUblock)
  const blockedRequestCounts = useStore($previewUblockBlockedRequestCounts)
  const [guestWebContentsId, setGuestWebContentsId] = useState<number | null>(null)

  useEffect(() => {
    if (isWebPreview) {
      void loadPreviewUblock()
    }
  }, [isWebPreview])

  // Only picks this tab's badge count; the main process counts from the guest's first request.
  const followGuest = useCallback((webview: PreviewGuestElement) => {
    setGuestWebContentsId(null)
    const note = () => setGuestWebContentsId(webview.getWebContentsId?.() ?? null)
    webview.addEventListener('dom-ready', note)

    return () => {
      webview.removeEventListener('dom-ready', note)
      setGuestWebContentsId(null)
    }
  }, [])

  const openDashboard = useCallback(() => {
    if (!dashboardUrl || !webviewRef.current?.loadURL) {
      return
    }

    setLoadError(null)
    setLoading(true)
    void webviewRef.current.loadURL(dashboardUrl).catch((error: unknown) => {
      setLoading(false)
      setLoadError({ description: error instanceof Error ? error.message : failedToLoad, url: dashboardUrl })
    })
  }, [dashboardUrl, failedToLoad, setLoadError, setLoading, webviewRef])

  const openPopup = useCallback(async () => {
    const open = window.hermesDesktop?.previewUblock?.openPopup

    if (!open || guestWebContentsId === null) {
      throw new Error('Preview uBlock popup is unavailable')
    }

    const result = await open(guestWebContentsId)

    if (!result?.ok) {
      throw new Error('Preview uBlock popup could not be opened')
    }
  }, [guestWebContentsId])

  const ready = available && rulesetsReady

  return {
    followUblockGuest: followGuest,
    ublockToolbarProps: {
      blockedRequestCount: guestWebContentsId === null ? 0 : (blockedRequestCounts[guestWebContentsId] ?? 0),
      onOpenUblockDashboard: ready && dashboardUrl ? openDashboard : undefined,
      onOpenUblockPopup: ready && popupUrl ? openPopup : undefined
    }
  }
}
