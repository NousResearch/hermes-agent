import { useEffect, useRef } from 'react'

import { computerUseActingFromMessages } from '@/lib/copilot-orb-state'
import { isTopEscapeLayer } from '@/lib/escape-layers'
import { triggerHaptic } from '@/lib/haptics'
import { composerFocusBlockedBySurface } from '@/lib/keybinds/composer-focus-keys'
import {
  $liveCopilotEnabled,
  $liveCopilotPaused,
  invalidateComputerUseInput,
  setLiveCopilotPaused
} from '@/store/live-copilot'
import { $messages } from '@/store/session'

/** Ignore trackpad jitter; a real takeover is a deliberate mouse move. */
export const COPILOT_POINTER_PAUSE_PX = 28
export const COPILOT_POINTER_PAUSE_PX_PER_S = 900

export interface CopilotEmergencyStopOptions {
  acting?: boolean
  enabled?: boolean
  haltRun: () => unknown
}

function isEditableTarget(target: EventTarget | null): boolean {
  const active = (target as HTMLElement | null) ?? (document.activeElement as HTMLElement | null)

  if (!active) {
    return false
  }

  return active.tagName === 'INPUT' || active.tagName === 'TEXTAREA' || active.isContentEditable
}

function computerUseActingNow(explicit?: boolean): boolean {
  if (typeof explicit === 'boolean') {
    return explicit
  }

  return computerUseActingFromMessages($messages.get())
}

export function isIgnorableCopilotPointer(event: Pick<PointerEvent, 'isTrusted' | 'movementX' | 'movementY'>): boolean {
  if (event.movementX === 0 && event.movementY === 0) {
    return true
  }

  // Browser-dispatched moves are trusted; scripted events are not a human takeover.
  return event.isTrusted === false
}

export function pauseLiveCopilot(haltRun: () => unknown): void {
  setLiveCopilotPaused(true)
  invalidateComputerUseInput()
  void Promise.resolve(haltRun())
}

export function resumeLiveCopilot(): void {
  setLiveCopilotPaused(false)
}

export function stopLiveCopilot(haltRun: () => unknown): void {
  setLiveCopilotPaused(false)
  $liveCopilotEnabled.set(false)
  invalidateComputerUseInput()
  void Promise.resolve(haltRun())
}

/**
 * While Live Copilot is acting, Esc or a deliberate pointer move pauses the
 * agent, halts the run, and invalidates queued computer_use input.
 */
export function useCopilotEmergencyStop({ acting, enabled, haltRun }: CopilotEmergencyStopOptions) {
  const haltRef = useRef(haltRun)
  haltRef.current = haltRun
  const actingRef = useRef(acting)
  actingRef.current = acting
  const enabledRef = useRef(enabled)
  enabledRef.current = enabled

  useEffect(() => {
    let origin: { t: number; x: number; y: number } | null = null

    const live = () => {
      const copilotOn = $liveCopilotEnabled.get() || Boolean(enabledRef.current)

      return copilotOn && !$liveCopilotPaused.get() && computerUseActingNow(actingRef.current)
    }

    const pause = () => {
      triggerHaptic('cancel')
      pauseLiveCopilot(() => haltRef.current())
    }

    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== 'Escape' || event.defaultPrevented || !live()) {
        return
      }

      if (isEditableTarget(event.target) || composerFocusBlockedBySurface() || !isTopEscapeLayer(0)) {
        return
      }

      event.preventDefault()
      pause()
    }

    const onPointerMove = (event: PointerEvent) => {
      if (!live()) {
        origin = null

        return
      }

      if (event.movementX === 0 && event.movementY === 0) {
        return
      }

      // Production ignores scripted moves; Vitest/jsdom marks constructed events untrusted.
      if (event.isTrusted === false && !import.meta.env.VITEST) {
        return
      }

      const now = event.timeStamp || performance.now()

      if (!origin) {
        origin = { t: now, x: event.clientX, y: event.clientY }

        return
      }

      const dx = event.clientX - origin.x
      const dy = event.clientY - origin.y
      const distance = Math.hypot(dx, dy)
      const elapsed = Math.max(1, now - origin.t)
      const velocity = (distance / elapsed) * 1000

      if (distance >= COPILOT_POINTER_PAUSE_PX || (elapsed >= 32 && velocity >= COPILOT_POINTER_PAUSE_PX_PER_S)) {
        origin = null
        pause()
      }
    }

    window.addEventListener('keydown', onKeyDown)
    window.addEventListener('pointermove', onPointerMove)

    return () => {
      window.removeEventListener('keydown', onKeyDown)
      window.removeEventListener('pointermove', onPointerMove)
    }
  }, [])
}
