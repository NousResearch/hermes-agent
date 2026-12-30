/**
 * The Browser page's own zoom, as the pane sees it. Main owns the value (per
 * site, see electron/preview-page-zoom.ts) and answers the keys typed inside
 * the page; this mirrors it for the bar and scales what the pane draws over
 * the page.
 */

import { type RefObject, useCallback, useEffect, useState } from 'react'

import { Codicon } from '@/components/ui/codicon'
import { DropdownMenuItem, DropdownMenuSeparator } from '@/components/ui/dropdown-menu'
import { useI18n } from '@/i18n'

import { guestId, type OffscreenGuest } from './preview-guest-offscreen'

type PageZoomAction = 'zoom-in' | 'zoom-out' | 'zoom-reset'

export interface PageZoom {
  change: (action: PageZoomAction) => void
  percent: number
}

/** `zoom` is undefined with no page open, and where pages have no zoom of their
 *  own (the web app). `noteGuestReady` is the `dom-ready` listener, which also
 *  runs `onReady`: a guest has no id before that. */
export function usePageZoom(
  webviewRef: RefObject<null | OffscreenGuest>,
  url: string,
  onReady: () => void
): { noteGuestReady: () => void; zoom: PageZoom | undefined } {
  const [percent, setPercent] = useState(100)

  useEffect(
    () =>
      window.hermesDesktop?.pageZoom?.onChanged(payload => {
        if (payload.webContentsId === guestId(webviewRef.current)) {
          setPercent(payload.percent)
        }
      }),
    [webviewRef]
  )

  const noteGuestReady = useCallback(() => {
    onReady()
    const id = guestId(webviewRef.current)

    if (id !== null) {
      void window.hermesDesktop?.pageZoom?.get(id).then(setPercent)
    }
  }, [onReady, webviewRef])

  const change = useCallback(
    (action: PageZoomAction) => {
      const id = guestId(webviewRef.current)

      if (id !== null) {
        window.hermesDesktop?.pageZoom?.change(id, action)
      }
    },
    [webviewRef]
  )

  const hasZoom = Boolean(url) && !/^about:blank\/?$/i.test(url) && Boolean(window.hermesDesktop?.pageZoom)

  return { noteGuestReady, zoom: hasZoom ? { change, percent } : undefined }
}

/** A rect measured inside the page, in the pane's own CSS pixels. */
export function pageRectInPane<T extends { height: number; width: number; x: number; y: number }>(
  rect: T,
  zoom: PageZoom | undefined
): T {
  const scale = zoom ? zoom.percent / 100 / (window.hermesDesktop?.zoom?.factor?.() || 1) : 1

  return { ...rect, height: rect.height * scale, width: rect.width * scale, x: rect.x * scale, y: rect.y * scale }
}

const stepClass = 'justify-center px-1.5'

/** Minus, percent (resets), plus. The menu stays open while stepping. */
export function PageZoomMenuRow({ change, percent }: PageZoom) {
  const { t } = useI18n()
  const copy = t.preview.web

  const step = (action: PageZoomAction) => (event: Event) => {
    event.preventDefault()
    change(action)
  }

  return (
    <>
      <DropdownMenuSeparator />
      <div aria-label={copy.zoom} className="flex items-center pl-2 text-xs" data-slot="preview-page-zoom" role="group">
        <span className="flex-1">{copy.zoom}</span>
        <DropdownMenuItem aria-label={copy.zoomOut} className={stepClass} onSelect={step('zoom-out')}>
          <Codicon name="chrome-minimize" size="0.8125rem" />
        </DropdownMenuItem>
        <DropdownMenuItem
          aria-label={copy.resetZoom(percent)}
          className={`${stepClass} min-w-11 tabular-nums`}
          onSelect={step('zoom-reset')}
        >
          {percent}%
        </DropdownMenuItem>
        <DropdownMenuItem aria-label={copy.zoomIn} className={stepClass} onSelect={step('zoom-in')}>
          <Codicon name="add" size="0.8125rem" />
        </DropdownMenuItem>
      </div>
    </>
  )
}
