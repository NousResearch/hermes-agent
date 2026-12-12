import { haptic } from '@hermes/plugin-sdk'
import { type RefObject, useEffect, useRef } from 'react'

// Overlays that own Escape (dialogs, menus, listboxes, popper layers): the same set a normal chat
// stands down for, so Escape closes them and never also stops the room behind them.
const OVERLAY_SURFACE =
  '[role="dialog"],[role="alertdialog"],[role="menu"],[role="listbox"],[data-radix-popper-content-wrapper],[data-overlay-surface]:not([data-in-tile])'

interface RoomEscapeStop {
  /** The room can be stopped now: it is working, Stop is offered and not already in flight. */
  canStop: boolean
  /** The room waits on the user (a pending approval), which owns Escape. */
  needsYou: boolean
  onStop: () => void
}

/**
 * Escape stops a running group chat the way it stops a normal chat's turn (#166715): from the
 * room's composer, or once the room was last clicked and focus is not in another field. A handler
 * that already used the key (the @mention list closing) or an open overlay keeps it.
 */
export function useRoomEscapeStop(surface: RefObject<HTMLElement | null>, stop: RoomEscapeStop) {
  const latest = useRef(stop)
  latest.current = stop

  useEffect(() => {
    let lastPointerInRoom = false

    const onPointerDown = (event: PointerEvent) => {
      lastPointerInRoom = Boolean(surface.current?.contains(event.target as Node))
    }

    const onKeyDown = (event: KeyboardEvent) => {
      const room = surface.current
      const { canStop, needsYou, onStop } = latest.current

      if (event.key !== 'Escape' || event.defaultPrevented || !room || !canStop || needsYou) {
        return
      }

      const target = event.target instanceof Element ? event.target : null
      const unfocused = !target || target === document.body

      if (!(target && room.contains(target)) && !(unfocused && lastPointerInRoom)) {
        return
      }

      if (document.querySelector(OVERLAY_SURFACE)) {
        return
      }

      event.preventDefault()
      haptic('cancel')
      onStop()
    }

    window.addEventListener('pointerdown', onPointerDown, true)
    window.addEventListener('keydown', onKeyDown)

    return () => {
      window.removeEventListener('pointerdown', onPointerDown, true)
      window.removeEventListener('keydown', onKeyDown)
    }
  }, [surface])
}
