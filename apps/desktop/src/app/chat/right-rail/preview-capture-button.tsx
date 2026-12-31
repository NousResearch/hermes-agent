import { type ComponentProps, type ComponentType, useEffect, useMemo, useRef } from 'react'

import { Codicon } from '@/components/ui/codicon'
import type { PaneStripGlyph } from '@/components/ui/pane-tab'
import { useI18n } from '@/i18n'
import { type CaptureUse, notePageCapture, setPageCaptureSeen } from '@/store/preview-captures'

export const captureIcon = (use: CaptureUse) => (use === 'microphone' ? 'mic' : 'device-camera-video')

/** Out of sight this long before the app-wide notice takes over: a menu crossing the bar is not leaving. */
const UNSEEN_MS = 400

/** Occlusion tracking, which TypeScript's DOM library does not know yet. */
interface VisibilityObserverInit extends IntersectionObserverInit {
  delay: number
  trackVisibility: boolean
}

/** What a page was given, for the bar of its tab. */
export interface BarCapture {
  inUse: CaptureUse | null
  site: string
  stop: () => void
  tabId: string
}

/**
 * The camera or microphone a page was given, and the way to take it back. While this button itself is
 * not on screen, whatever covers or hides it, the notice strip shows the same (capture-butterbar.tsx).
 */
export function PreviewCaptureButton({
  capture: { inUse, site, stop, tabId },
  glyph: Glyph
}: {
  capture: BarCapture
  glyph: ComponentType<ComponentProps<typeof PaneStripGlyph>>
}) {
  const copy = useI18n().t.preview.web
  const buttonRef = useRef<HTMLSpanElement | null>(null)
  const stopRef = useRef(stop)
  stopRef.current = stop

  const capture = useMemo(
    () => (inUse ? { site, stop: () => stopRef.current(), tabId, use: inUse } : null),
    [inUse, site, tabId]
  )

  useEffect(() => {
    const button = buttonRef.current

    if (!capture || !button) {
      return
    }

    const end = notePageCapture(capture)
    let timer: number | undefined

    // Chromium also reports a button that something else covers, a full page or the narrow sheet.
    const observer = new IntersectionObserver(
      entries => {
        const seen = (entries.at(-1) as IntersectionObserverEntry & { isVisible: boolean }).isVisible

        window.clearTimeout(timer)
        timer = window.setTimeout(() => setPageCaptureSeen(capture, seen), seen ? 0 : UNSEEN_MS)
      },
      { delay: 100, threshold: 1, trackVisibility: true } as VisibilityObserverInit
    )

    observer.observe(button)

    return () => {
      observer.disconnect()
      window.clearTimeout(timer)
      end()
    }
  }, [capture])

  return inUse ? (
    <span className="flex shrink-0" ref={buttonRef}>
      <Glyph
        active
        icon={<Codicon name={captureIcon(inUse)} size="0.8125rem" />}
        label={copy.captureStop[inUse]}
        onSelect={stop}
      />
    </span>
  ) : null
}
