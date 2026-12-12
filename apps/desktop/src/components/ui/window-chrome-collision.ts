import { useStore } from '@nanostores/react'
import * as React from 'react'

import { $windowControlsRect, type WindowControlsRect } from '@/store/native-chrome'

export type CollisionPadding = number | Partial<Record<'bottom' | 'left' | 'right' | 'top', number>>

/** Raise a popper's top collision padding to the window-controls band. Radix shifts and sizes a
 *  menu inside its padded viewport; with the plain 8px edge a tall menu opening upward from a
 *  sidebar card grows into the window's top strip and lands under the macOS traffic lights. */
export function clearWindowControls(padding: CollisionPadding, nativeTop: number): CollisionPadding {
  if (nativeTop <= 0) {
    return padding
  }

  if (typeof padding === 'number') {
    return { bottom: padding, left: padding, right: padding, top: Math.max(padding, nativeTop) }
  }

  return { ...padding, top: Math.max(padding.top ?? 0, nativeTop) }
}

/** Whether a box's horizontal span enters the controls' column: the leading `start` px (macOS
 *  lights) or the trailing `end` px (Windows/Linux buttons) of a `viewportWidth`-wide window. */
export function reachesControlsColumn(
  box: Pick<DOMRect, 'left' | 'right'>,
  controls: WindowControlsRect,
  viewportWidth: number
): boolean {
  return (
    (controls.start > 0 && box.left < controls.start) || (controls.end > 0 && box.right > viewportWidth - controls.end)
  )
}

/** The caller's collision padding, kept below the live window controls only when this popper's
 *  box reaches their column. A menu elsewhere keeps the caller's edge: the band would only shrink
 *  or flip it. Radix shifts the box along its alignment axis from the left/right padding only, so
 *  the top band leaves its horizontal span alone apart from a rare start/end swap on a best-fit
 *  flip; the column test reads the placed box, and once a box reaches the column it stays clear for
 *  this mount, so a re-placement can never toggle the band back and forth. */
export function useWindowChromeCollisionPadding(padding: CollisionPadding, node: HTMLElement | null): CollisionPadding {
  const controls = useStore($windowControlsRect)
  const [reachingNode, setReachingNode] = React.useState<HTMLElement | null>(null)
  const reaches = node !== null && reachingNode === node

  React.useLayoutEffect(() => {
    // Radix places the content inside its own positioned wrapper; that wrapper's box is the
    // menu's, without the content's enter zoom.
    const wrapper = node?.parentElement

    if (!node || !wrapper || !controls || reaches) {
      return
    }

    const check = () => {
      const box = wrapper.getBoundingClientRect()

      // Radix parks an unplaced popper above the window (`translate(0, -200%)`) while it measures;
      // only a placed box says where the menu opens.
      if (box.bottom > 0 && reachesControlsColumn(box, controls, document.documentElement.clientWidth)) {
        setReachingNode(node)
      }
    }

    // Placement lands as a style write on the wrapper; the observer's microtask runs before paint.
    const observer = new MutationObserver(check)
    observer.observe(wrapper, { attributeFilter: ['style'], attributes: true })
    check()

    return () => observer.disconnect()
  }, [controls, node, reaches])

  return controls && reaches ? clearWindowControls(padding, controls.bottom) : padding
}

/** useWindowChromeCollisionPadding for a primitive that does not hold its content node yet: the
 *  returned ref captures it and forwards to the caller's own `ref`. */
export function useWindowChromeCollision<T extends HTMLElement>(
  padding: CollisionPadding,
  externalRef: React.Ref<T> | undefined
): { collisionPadding: CollisionPadding; ref: React.RefCallback<T> } {
  const [node, setNode] = React.useState<T | null>(null)

  const ref = React.useCallback(
    (element: T | null) => {
      setNode(element)

      if (typeof externalRef === 'function') {
        const cleanup = externalRef(element)

        return typeof cleanup === 'function'
          ? () => {
              setNode(null)
              cleanup()
            }
          : undefined
      }

      if (externalRef) {
        externalRef.current = element
      }
    },
    [externalRef]
  )

  return { collisionPadding: useWindowChromeCollisionPadding(padding, node), ref }
}
