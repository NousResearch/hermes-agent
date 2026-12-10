/** Run a pointer drag until pointerup or pointercancel, then unbind all listeners.
 *
 *  Capture-phase, on `window`, so the drag keeps tracking when the pointer
 *  leaves the element it started on. Forgetting one half of the teardown leaks
 *  a live pointermove handler for the rest of the session, which is why the
 *  unbinding lives here rather than at each call site.
 *
 *  The drag binds to the first pointer that moves: a second pointer (another
 *  finger, a stray mouse) must not drive or end someone else's drag. A system
 *  cancel (touch takeover, capture stolen, alt-tab mid-drag) ends the drag like
 *  a release, and a move with no button held does too — both mean the gesture
 *  was taken away from us, so tracking it further would teleport the target. */
export function startPointerDrag(
  onMove: (event: PointerEvent) => void,
  onEnd?: (event: PointerEvent) => void
): () => void {
  let pointerId: number | null = null

  const finish = (event: PointerEvent) => {
    window.removeEventListener('pointermove', move, true)
    window.removeEventListener('pointerup', up, true)
    window.removeEventListener('pointercancel', cancel, true)
    onEnd?.(event)
  }

  const owned = (event: PointerEvent) => pointerId === null || event.pointerId === pointerId

  const move = (event: PointerEvent) => {
    if (!owned(event)) {
      return
    }

    pointerId = event.pointerId

    // The press was already taken from us; treat it as an end, not a jump.
    if (event.buttons === 0) {
      finish(event)
      return
    }

    onMove(event)
  }

  const up = (event: PointerEvent) => {
    if (owned(event)) {
      finish(event)
    }
  }

  const cancel = (event: PointerEvent) => {
    if (owned(event)) {
      finish(event)
    }
  }

  window.addEventListener('pointermove', move, true)
  window.addEventListener('pointerup', up, true)
  window.addEventListener('pointercancel', cancel, true)

  return () => {
    window.removeEventListener('pointermove', move, true)
    window.removeEventListener('pointerup', up, true)
    window.removeEventListener('pointercancel', cancel, true)
  }
}
