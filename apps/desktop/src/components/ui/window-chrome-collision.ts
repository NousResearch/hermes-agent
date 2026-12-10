import { useStore } from '@nanostores/react'

import { $nativeChromeTop } from '@/store/native-chrome'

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

/** The caller's collision padding, kept below the live window controls. */
export function useWindowChromeCollisionPadding(padding: CollisionPadding): CollisionPadding {
  return clearWindowControls(padding, useStore($nativeChromeTop))
}
