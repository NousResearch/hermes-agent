import { haptic, isEditableTarget, isImeComposing, OVERLAY_SURFACE_SELECTOR } from '@hermes/plugin-sdk'
import { type RefObject, useEffect, useRef } from 'react'

interface RoomEscapeStop {
  /** The room can be stopped now: it is working, Stop is offered and not already in flight. */
  canStop: boolean
  /** A dictation take is recording: Escape is its strip's (it cancels the take). */
  dictating: boolean
  /** The room waits on the user (a pending approval), which owns Escape. */
  needsYou: boolean
  onStop: () => void
  /** Keep a dictation that was sent off, still being written down, as a draft. */
  takeBackSend: () => boolean
}

/**
 * Escape stops a running group chat by the rules a normal chat stops its turn by (#166715): from the
 * room's composer, or with focus in no text field inside the room (or nowhere, after the room was
 * last clicked). Any other field (an inline rename box) keeps the key, as do an IME composition, a
 * handler that already used it (the @mention list closing) and an open overlay.
 */
export function useRoomEscapeStop(
  surface: RefObject<HTMLElement | null>,
  composer: RefObject<HTMLElement | null>,
  stop: RoomEscapeStop
) {
  const latest = useRef(stop)
  latest.current = stop

  useEffect(() => {
    let lastPointerInRoom = false

    const onPointerDown = (event: PointerEvent) => {
      // A click in a dialog or menu opened over the room is not a click outside it.
      if (event.target instanceof Element && event.target.closest(OVERLAY_SURFACE_SELECTOR)) {
        return
      }

      lastPointerInRoom = Boolean(surface.current?.contains(event.target as Node))
    }

    const fromRoom = (room: HTMLElement, target: Element | null) => {
      if (target && target === composer.current) {
        return true
      }

      if (isEditableTarget(target)) {
        return false
      }

      return target && target !== document.body ? room.contains(target) : lastPointerInRoom
    }

    const onKeyDown = (event: KeyboardEvent) => {
      const room = surface.current
      const { canStop, dictating, needsYou, onStop, takeBackSend } = latest.current

      if (event.key !== 'Escape' || event.repeat || event.defaultPrevented || isImeComposing(event) || !room || dictating || needsYou) {
        return
      }

      if (!fromRoom(room, event.target instanceof Element ? event.target : null)) {
        return
      }

      if (document.querySelector(OVERLAY_SURFACE_SELECTOR)) {
        return
      }

      const tookBack = takeBackSend()

      if (!canStop && !tookBack) {
        return
      }

      event.preventDefault()
      haptic('cancel')

      if (canStop) {
        onStop()
      }
    }

    window.addEventListener('pointerdown', onPointerDown, true)
    window.addEventListener('keydown', onKeyDown)

    return () => {
      window.removeEventListener('pointerdown', onPointerDown, true)
      window.removeEventListener('keydown', onKeyDown)
    }
  }, [composer, surface])
}
