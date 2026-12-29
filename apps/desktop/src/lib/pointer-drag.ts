export interface PointerDragOptions {
  /** The `pointerId` of the pointerdown that started the gesture. Only that pointer drives or ends it. */
  pointerId: number
  /** The owning pointer was released: the gesture completed. */
  onEnd?: (event: PointerEvent) => void
  /** The gesture was taken away (system cancel, or a move with no button held). Clear transient
   *  UI here; never commit the edit the gesture was building. */
  onCancel?: (event: PointerEvent) => void
}

/** Run a pointer drag until the owning pointer is released or the gesture is cancelled, then
 *  unbind all listeners.
 *
 *  Capture-phase, on `window`, so the drag keeps tracking when the pointer
 *  leaves the element it started on. Forgetting one half of the teardown leaks
 *  a live pointermove handler for the rest of the session, which is why the
 *  unbinding lives here rather than at each call site.
 *
 *  The drag is bound to the pointer that pressed: a second pointer (another
 *  finger, a stray mouse) can neither drive nor end it. A system cancel (touch
 *  takeover, capture stolen, alt-tab mid-drag) and a move with no button held
 *  both mean the gesture was taken away from us. They end the drag through
 *  `onCancel`, never `onEnd`, so a cancelled press cannot commit what a
 *  completed one would. */
export function startPointerDrag(
  onMove: (event: PointerEvent) => void,
  { onCancel, onEnd, pointerId }: PointerDragOptions
): () => void {
  const unbind = () => {
    window.removeEventListener('pointermove', move, true)
    window.removeEventListener('pointerup', up, true)
    window.removeEventListener('pointercancel', cancel, true)
  }

  const owned = (event: PointerEvent) => event.pointerId === pointerId

  const move = (event: PointerEvent) => {
    if (!owned(event)) {
      return
    }

    // The press was already taken from us; treat it as a cancel, not a jump.
    if (event.buttons === 0) {
      unbind()
      onCancel?.(event)

      return
    }

    onMove(event)
  }

  const up = (event: PointerEvent) => {
    if (owned(event)) {
      unbind()
      onEnd?.(event)
    }
  }

  const cancel = (event: PointerEvent) => {
    if (owned(event)) {
      unbind()
      onCancel?.(event)
    }
  }

  window.addEventListener('pointermove', move, true)
  window.addEventListener('pointerup', up, true)
  window.addEventListener('pointercancel', cancel, true)

  return unbind
}
