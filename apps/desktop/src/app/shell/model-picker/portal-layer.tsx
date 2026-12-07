import { type HTMLAttributes, type ReactNode, type RefObject, useLayoutEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'

import { usePopoverPortalContainer } from '@/components/ui/dialog-portal-context'
import { browserUiScale, layoutRect, layoutViewport, onBrowserZoomSettled, toLayoutRect } from '@/lib/browser-zoom'

type PortalVariant = 'help' | 'menu'

type PortalPlacement = 'left-above' | 'left-below' | 'right-above' | 'right-below'

interface ModelPickerPortalProps extends Omit<HTMLAttributes<HTMLDivElement>, 'style'> {
  anchorRef: RefObject<HTMLElement | null>
  children: ReactNode
  layer: 'filter' | 'help' | 'provider'
  open: boolean
  /** Shared with the owning menu so its outside-click check can see the portal. */
  panelRef?: { current: HTMLDivElement | null }
  variant: PortalVariant
}

const VIEWPORT_PADDING = 8
const MENU_GAP = 6
const HELP_GAP = 8

/**
 * Floating Portal layers must not live inside `DropdownMenuContent`: Radix
 * clips that surface (`overflow-x-hidden overflow-y-auto`) and its Dismissable
 * Layer treats any sibling as outside. This portals to body with fixed
 * viewport coordinates, flips at the edges, and marks itself so the shared
 * menu's outside handlers can keep the parent picker open.
 */
export function ModelPickerPortal({
  anchorRef,
  children,
  className,
  layer,
  open,
  panelRef,
  variant,
  ...props
}: ModelPickerPortalProps) {
  const internalRef = useRef<HTMLDivElement>(null)
  const portalTarget = usePopoverPortalContainer() ?? document.body
  const [placement, setPlacement] = useState<PortalPlacement>('right-below')
  const [position, setPosition] = useState<{ left: number; top: number } | null>(null)

  useLayoutEffect(() => {
    if (!open) {
      setPosition(null)

      return
    }

    const measure = () => {
      const anchorEl = anchorRef.current
      const panelEl = internalRef.current

      if (!anchorEl || !panelEl) {
        return
      }

      const anchor = layoutRect(anchorEl)
      const panel = layoutRect(panelEl)
      const { height: viewportHeight, width: viewportWidth } = layoutViewport(
        {
          height: document.documentElement.clientHeight || window.innerHeight,
          width: document.documentElement.clientWidth || window.innerWidth
        },
        panelEl
      )
      const width = panel.width
      const height = panel.height

      if (variant === 'help') {
        let left = anchor.right + HELP_GAP
        let horizontal: 'left' | 'right' = 'right'

        if (left + width > viewportWidth - VIEWPORT_PADDING) {
          left = anchor.left - width - HELP_GAP
          horizontal = 'left'
        }

        left = Math.max(VIEWPORT_PADDING, Math.min(left, viewportWidth - width - VIEWPORT_PADDING))

        let top = anchor.top
        let vertical: 'above' | 'below' = 'below'

        if (top + height > viewportHeight - VIEWPORT_PADDING) {
          top = anchor.bottom - height
          vertical = 'above'
        }

        top = Math.max(VIEWPORT_PADDING, Math.min(top, viewportHeight - height - VIEWPORT_PADDING))
        setPlacement(`${horizontal}-${vertical}`)
        setPosition(toContainerCoordinates(left, top, portalTarget))

        return
      }

      let left = anchor.left

      if (left + width > viewportWidth - VIEWPORT_PADDING) {
        left = anchor.right - width
      }

      left = Math.max(VIEWPORT_PADDING, Math.min(left, viewportWidth - width - VIEWPORT_PADDING))

      let top = anchor.bottom + MENU_GAP

      if (top + height > viewportHeight - VIEWPORT_PADDING) {
        top = Math.max(VIEWPORT_PADDING, anchor.top - height - MENU_GAP)
      }

      setPosition(toContainerCoordinates(left, top, portalTarget))
    }

    measure()
    window.addEventListener('resize', measure)
    window.addEventListener('scroll', measure, true)
    const unsubscribeZoom = onBrowserZoomSettled(measure)

    return () => {
      unsubscribeZoom()
      window.removeEventListener('resize', measure)
      window.removeEventListener('scroll', measure, true)
    }
  }, [anchorRef, open, portalTarget, variant])

  if (!open || typeof document === 'undefined') {
    return null
  }

  return createPortal(
    <div
      {...props}
      className={className}
      data-model-picker-layer={layer}
      data-model-picker-portal="true"
      data-placement={placement}
      ref={node => {
        internalRef.current = node

        if (panelRef) {
          panelRef.current = node
        }
      }}
      style={{
        left: position?.left ?? 0,
        pointerEvents: 'auto',
        position: 'fixed',
        top: position?.top ?? 0,
        visibility: position ? 'visible' : 'hidden'
      }}
    >
      {children}
    </div>,
    portalTarget
  )
}

/**
 * A dialog's content can establish the containing block for `position: fixed`
 * (transform, contain, filter). Measure a zero-size fixed probe inside the
 * actual portal target so viewport coordinates are translated to that block.
 */
function toContainerCoordinates(left: number, top: number, container: HTMLElement) {
  if (container === document.body) {
    return { left, top }
  }

  const probe = document.createElement('span')

  probe.style.cssText =
    'position:fixed;left:0;top:0;width:0;height:0;visibility:hidden;pointer-events:none;contain:strict'
  container.appendChild(probe)

  const offset = toLayoutRect(probe.getBoundingClientRect(), browserUiScale(probe))

  probe.remove()

  return { left: left - offset.left, top: top - offset.top }
}
