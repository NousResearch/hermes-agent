import { type FocusEvent, type RefObject, useCallback, useLayoutEffect, useMemo, useRef } from 'react'

/** Keeps `data-surface-focused` on the composer dock equal to
 *  `portal && surfaceRef.current.contains(document.activeElement)` without extra
 *  React re-renders or `:has(:focus-within)` invalidation across the composer.
 *  Attaches a MutationObserver only while focused so removing or disabling the
 *  focused control (e.g. swapping to PortalVoiceStrip) clears the attribute even
 *  when the browser skips `blur`. */
export function useComposerSurfaceFocus({
  dockRef,
  portal,
  surfaceRef
}: {
  dockRef: RefObject<HTMLDivElement | null>
  portal: boolean
  surfaceRef: RefObject<HTMLDivElement | null>
}) {
  const observerRef = useRef<MutationObserver | null>(null)
  const portalRef = useRef(portal)

  const sync = useCallback(() => {
    const dock = dockRef.current
    const surface = surfaceRef.current
    const active = typeof document !== 'undefined' ? document.activeElement : null
    const disabled = active instanceof Element && active.hasAttribute('disabled')
    const focused = Boolean(portalRef.current && surface && active && !disabled && surface.contains(active))

    if (dock) {
      if (focused) {
        dock.setAttribute('data-surface-focused', '')
      } else {
        dock.removeAttribute('data-surface-focused')
      }
    }

    if (focused && surface && typeof MutationObserver !== 'undefined') {
      if (!observerRef.current) {
        const observer = new MutationObserver(() => {
          const current = surfaceRef.current
          const nextActive = typeof document !== 'undefined' ? document.activeElement : null
          const nextDisabled = nextActive instanceof Element && nextActive.hasAttribute('disabled')

          if (!portalRef.current || !current || !nextActive || nextDisabled || !current.contains(nextActive)) {
            dockRef.current?.removeAttribute('data-surface-focused')
            observer.disconnect()
            observerRef.current = null
          }
        })

        observer.observe(surface, {
          attributeFilter: ['disabled', 'hidden', 'inert'],
          attributes: true,
          childList: true,
          subtree: true
        })
        observerRef.current = observer
      }
    } else if (observerRef.current) {
      observerRef.current.disconnect()
      observerRef.current = null
    }
  }, [dockRef, surfaceRef])

  // Sync ref and attribute synchronously when `portal` flips, and release observer on unmount.
  useLayoutEffect(() => {
    portalRef.current = portal
    sync()

    return () => {
      observerRef.current?.disconnect()
      observerRef.current = null
    }
  }, [portal, sync])

  return useMemo(
    () => ({
      onBlur: (event: FocusEvent<HTMLDivElement>) => {
        const next = event.relatedTarget

        if (!(next instanceof Node) || !event.currentTarget.contains(next)) {
          dockRef.current?.removeAttribute('data-surface-focused')
          observerRef.current?.disconnect()
          observerRef.current = null
        }
      },
      onFocus: (event: FocusEvent<HTMLDivElement>) => {
        // React focus events bubble through portals (e.g. attach/more/voice dropdowns);
        // ignore targets outside the real DOM subtree of composer-surface.
        if (event.target instanceof Node && event.currentTarget.contains(event.target)) {
          sync()
        }
      }
    }),
    [dockRef, sync]
  )
}
