/**
 * Applies a tab's temporary viewport (`preview-viewport.ts`) to its page and
 * shows the user that the size is borrowed.
 *
 * Two halves: main lays the guest page out at exactly W×H CSS px (device
 * emulation on the guest's own WebContents, the only place Chromium takes a
 * layout viewport from), and the element hosting it is sized to the same box
 * and scaled down to fit the pane, so the user sees the whole page at that
 * shape. Clearing the lease drops both and hands the page back to the pane.
 */

import { useStore } from '@nanostores/react'
import { type RefObject, useLayoutEffect } from 'react'

import { Codicon } from '@/components/ui/codicon'
import { useI18n } from '@/i18n'

import { $previewViewports, clearPreviewViewport } from './preview-viewport'

const LEASE_STYLE = [
  'width',
  'height',
  'left',
  'top',
  'right',
  'bottom',
  'transform',
  'transformOrigin',
  'boxShadow'
] as const

type ViewportGuest = HTMLElement & { getWebContentsId?: () => number }

/** Fit `width`×`height` CSS px into a frame, never enlarging. */
export function viewportFit(frame: { height: number; width: number }, width: number, height: number) {
  const scale = Math.min(1, frame.width / width, frame.height / height)

  return { left: Math.max(0, (frame.width - width * scale) / 2), scale }
}

function emulateGuest(guest: null | ViewportGuest, size: null | { height: number; scale?: number; width: number }) {
  const emulate = window.hermesDesktop?.setPreviewGuestViewport
  let id: number | undefined

  try {
    id = guest?.getWebContentsId?.()
  } catch {
    // Not attached yet: nothing to emulate on (or to restore).
  }

  if (!emulate || id === undefined) {
    return
  }

  void emulate(id, size).catch(error => console.warn('Could not set the preview viewport', error))
}

export function usePreviewViewportFrame(
  tabId: string | undefined,
  frameRef: RefObject<HTMLElement | null>,
  hostRef: RefObject<HTMLElement | null>,
  guestRef: RefObject<null | ViewportGuest>
): void {
  const lease = useStore($previewViewports)[tabId ?? '']
  const width = lease?.width
  const height = lease?.height
  const scale = lease?.scale

  useLayoutEffect(() => {
    const frame = frameRef.current
    const host = hostRef.current

    if (!frame || !host || !width || !height) {
      return
    }

    const guest = guestRef.current
    emulateGuest(guest, { height, scale, width })

    const fit = () => {
      const { left, scale: shrink } = viewportFit(
        { height: frame.clientHeight, width: frame.clientWidth },
        width,
        height
      )
      Object.assign(host.style, {
        bottom: 'auto',
        boxShadow: '0 0 0 1px var(--border)',
        height: `${height}px`,
        left: `${left}px`,
        right: 'auto',
        top: '0px',
        transform: `scale(${shrink})`,
        transformOrigin: '0 0',
        width: `${width}px`
      })
    }

    fit()
    const observer = new ResizeObserver(fit)
    observer.observe(frame)

    return () => {
      observer.disconnect()
      emulateGuest(guest, null)

      for (const key of LEASE_STYLE) {
        host.style[key] = ''
      }
    }
  }, [frameRef, guestRef, height, hostRef, scale, width])
}

/** "Viewport 390 × 844 @3x · Restore" on the pane while a temporary viewport
 *  is applied: the size the page itself measured once it is known. */
export function PreviewViewportBadge({ tabId }: { tabId: string | undefined }) {
  const { t } = useI18n()
  const lease = useStore($previewViewports)[tabId ?? '']

  if (!tabId || !lease) {
    return null
  }

  const seen = lease.measured

  return (
    <div className="pointer-events-none absolute inset-x-0 bottom-3 z-10 flex justify-center px-3">
      <div
        className="pointer-events-auto flex items-center gap-1.5 rounded-full border border-border/70 bg-background/95 py-1 pr-1 pl-2.5 text-xs text-foreground shadow-lg"
        data-preview-viewport={`${lease.width}x${lease.height}`}
        data-preview-viewport-measured={seen ? `${seen.width}x${seen.height}@${seen.dpr}` : undefined}
      >
        <Codicon name="device-mobile" size="0.8125rem" />
        <span className="font-medium tabular-nums">
          {t.preview.viewportBadge(seen?.width ?? lease.width, seen?.height ?? lease.height)}
        </span>
        {seen && <span className="text-muted-foreground tabular-nums">@{seen.dpr}x</span>}
        <button
          className="rounded-full px-2 py-0.5 font-medium text-muted-foreground hover:bg-accent hover:text-foreground"
          onClick={() => clearPreviewViewport(tabId)}
          type="button"
        >
          {t.preview.viewportRestore}
        </button>
      </div>
    </div>
  )
}
