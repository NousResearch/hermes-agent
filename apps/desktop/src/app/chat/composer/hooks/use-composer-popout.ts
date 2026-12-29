import { useStore } from '@nanostores/react'
import { type RefObject, useCallback, useLayoutEffect, useMemo, useState } from 'react'

import { useResizeObserver } from '@/hooks/use-resize-observer'
import { triggerHaptic } from '@/lib/haptics'
import {
  $composerPopout,
  $composerPopoutGesturesEnabled,
  clampPopoutPosition,
  type PopoutPosition,
  type PopoutSize,
  setComposerPoppedOut
} from '@/store/composer-popout'
import { isSecondaryWindow } from '@/store/windows'

import { claimFloatingComposer } from '../floating-target'
import { requestComposerFocus } from '../focus'
import { useComposerSurfaceId } from '../scope'
import { useComposerVisible } from '../visibility'

import { useComposerPopoutGestures } from './use-popout-drag'

interface UseComposerPopoutOptions {
  composerRef: RefObject<HTMLFormElement | null>
}

interface PopoutMeasurement extends PopoutSize {
  viewportHeight: number
  viewportWidth: number
}

/** Only the visible recipient measures its box. Placement is viewport-wide;
 * hidden tabs must not overwrite the shared drag intent. */
function usePopoutPlacement(
  composerRef: RefObject<HTMLFormElement | null>,
  intent: PopoutPosition,
  poppedOut: boolean
): PopoutPosition {
  const [size, setSize] = useState<null | PopoutMeasurement>(null)
  const visible = useComposerVisible()
  const live = poppedOut && visible

  const measure = useCallback(() => {
    const el = composerRef.current

    if (!el) {
      return
    }

    const { offsetHeight: height, offsetWidth: width } = el
    const { innerHeight: viewportHeight, innerWidth: viewportWidth } = window

    setSize(prev =>
      prev?.height === height &&
      prev.width === width &&
      prev.viewportHeight === viewportHeight &&
      prev.viewportWidth === viewportWidth
        ? prev
        : { height, viewportHeight, viewportWidth, width }
    )
  }, [composerRef])

  // A growing draft must stay within the viewport too.
  useResizeObserver(
    useCallback(() => {
      if (live) {
        measure()
      }
    }, [live, measure]),
    composerRef
  )

  // useLayoutEffect, not useEffect: a tab revealed after the box was dragged in
  // another one must not paint a frame at its stale placement before catching
  // up. Runs before paint, and no-ops for hidden tabs (`live`).
  useLayoutEffect(() => {
    if (!live) {
      return undefined
    }

    measure()
    // A second pass after layout settles (sidebar widths, fonts): anyone
    // restored out of bounds is pulled back even if the first measure was
    // premature.
    const raf = requestAnimationFrame(measure)
    window.addEventListener('resize', measure)

    return () => {
      cancelAnimationFrame(raf)
      window.removeEventListener('resize', measure)
    }
  }, [live, measure])

  // The grab origin and the rendered box must agree even when the window is smaller than the saved layout.
  return useMemo(() => (live && size ? clampPopoutPosition(intent, size) : intent), [intent, live, size])
}

/** Window-wide dock/float gestures. Secondary scratch/watch windows stay docked. */
export function useComposerPopout({ composerRef }: UseComposerPopoutOptions) {
  const surfaceId = useComposerSurfaceId()
  const gesturesEnabled = useStore($composerPopoutGesturesEnabled)
  const popoutAllowed = gesturesEnabled && !isSecondaryWindow()
  const state = useStore($composerPopout)
  const poppedOut = state.poppedOut && popoutAllowed
  const popoutPosition = usePopoutPlacement(composerRef, state.position, poppedOut)

  const handleComposerPopOut = useCallback(() => {
    triggerHaptic('open')

    if (surfaceId) {
      claimFloatingComposer(surfaceId)
    }

    setComposerPoppedOut(true)
    requestComposerFocus()
  }, [surfaceId])

  const handleComposerDock = useCallback(() => {
    triggerHaptic('success')
    setComposerPoppedOut(false)
  }, [])

  // Double-click the grab area toggles dock/float. Undocking restores the last
  // position (docking never clears the shared placement).
  const handleComposerToggle = useCallback(() => {
    poppedOut ? handleComposerDock() : handleComposerPopOut()
  }, [handleComposerDock, handleComposerPopOut, poppedOut])

  const {
    dockProximity,
    dragging,
    onPointerDown: onComposerGesturePointerDown
  } = useComposerPopoutGestures({
    composerRef,
    onDock: handleComposerDock,
    onPopOut: handleComposerPopOut,
    poppedOut,
    position: popoutPosition
  })

  return {
    dockProximity,
    dragging,
    handleComposerToggle,
    onComposerGesturePointerDown,
    popoutAllowed,
    popoutPosition,
    poppedOut
  }
}
