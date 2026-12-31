import { type PointerEvent as ReactPointerEvent, type RefObject, useCallback, useEffect, useRef } from 'react'

import { Codicon } from '@/components/ui/codicon'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  dropdownMenuRow,
  DropdownMenuSeparator,
  DropdownMenuTrigger
} from '@/components/ui/dropdown-menu'
import { useI18n } from '@/i18n'
import { iconSize, Layers3, Square } from '@/lib/icons'
import { isEditableTarget } from '@/lib/keybinds/combo'
import { isTouchInteraction } from '@/lib/touch-interaction'
import { cn } from '@/lib/utils'

import { focusComposerInput } from '../focus'
import type { usePaneGatedMenu } from '../use-pane-gated-menu'

// Under the 600 ms a touch tap may last (touch-send-tap.ts) and Android's own long press.
const HOLD_MS = 400
const HOLD_MAX_MOVE_PX = 10

/**
 * Press and hold, for mouse, pen and touch. `onHold` fires while the button is still down;
 * `swallowClick` then drops the click that letting go produces, so a hold never also sends.
 */
export function useHoldPress(enabled: boolean, onHold: () => void) {
  const latest = useRef({ enabled, onHold })
  latest.current = { enabled, onHold }

  const press = useRef<{ timer: number; x: number; y: number } | null>(null)
  const held = useRef(false)

  const cancel = useCallback(() => {
    window.clearTimeout(press.current?.timer)
    press.current = null
  }, [])

  useEffect(() => cancel, [cancel])

  return {
    cancel,
    /** The menu opened from this press by another route (a long press's own `contextmenu`). */
    claim: () => {
      cancel()
      held.current = true
    },
    /** Any new press on the slot ends the last hold, whose release may never have clicked. */
    forget: () => {
      held.current = false
    },
    onPointerDown: (event: ReactPointerEvent) => {
      cancel()
      held.current = false

      if (!enabled || event.button !== 0 || !event.isPrimary) {
        return
      }

      const timer = window.setTimeout(() => {
        press.current = null

        if (latest.current.enabled) {
          held.current = true
          latest.current.onHold()
        }
      }, HOLD_MS)

      press.current = { timer, x: event.clientX, y: event.clientY }
    },
    onPointerMove: (event: ReactPointerEvent) => {
      const from = press.current

      if (from && Math.hypot(event.clientX - from.x, event.clientY - from.y) > HOLD_MAX_MOVE_PX) {
        cancel()
      }
    },
    /** True when this click is the release of a hold. Keyboard clicks (detail 0) never are. */
    swallowClick: (event: { detail: number; preventDefault: () => void }) => {
      const release = held.current && event.detail !== 0
      held.current = false

      if (release) {
        event.preventDefault()
      }

      return release
    }
  }
}

interface PortalSendMenuProps {
  editorRef?: RefObject<HTMLDivElement | null>
  menu: ReturnType<typeof usePaneGatedMenu>
  /** Absent when the text cannot be parked (a waiting card takes it as its answer). */
  onQueue?: () => void
  /** Absent when the running turn cannot take this draft (attachments, a pending approval, …). */
  onSteer?: () => void
  onStop: () => void
}

/** What holding (or right-clicking) Send offers while a turn runs. */
export function PortalSendMenu({ editorRef, menu, onQueue, onSteer, onStop }: PortalSendMenuProps) {
  const { t } = useI18n()
  const c = t.composer

  return (
    <DropdownMenu onOpenChange={menu.setOpen} open={menu.open}>
      {/* Only an anchor at Send's right edge: the button itself keeps its click for sending. */}
      <DropdownMenuTrigger asChild>
        <span
          aria-hidden
          className="pointer-events-none -ms-0.5 h-(--composer-control-size) w-0 shrink-0"
          tabIndex={-1}
        />
      </DropdownMenuTrigger>
      <DropdownMenuContent
        align="end"
        aria-label={c.moreOptions}
        aria-labelledby={undefined}
        className="min-w-52"
        data-testid="composer-send-menu"
        onCloseAutoFocus={event => {
          event.preventDefault()

          if (menu.paneVisible && !isTouchInteraction() && !isEditableTarget(document.activeElement)) {
            focusComposerInput(editorRef?.current ?? null)
          }
        }}
        side="top"
        sideOffset={14}
      >
        {onSteer && (
          <DropdownMenuItem className={dropdownMenuRow} onSelect={onSteer}>
            <Codicon name="debug-step-over" size="0.875rem" />
            <span>{c.steer}</span>
          </DropdownMenuItem>
        )}
        {onQueue && (
          <DropdownMenuItem className={dropdownMenuRow} onSelect={onQueue}>
            <Layers3 className={iconSize.sm} />
            <span>{c.queueMessage}</span>
          </DropdownMenuItem>
        )}
        {(onSteer || onQueue) && <DropdownMenuSeparator />}
        <DropdownMenuItem className={dropdownMenuRow} onSelect={onStop}>
          <Square className={cn('fill-current', iconSize.sm)} />
          <span>{c.stop}</span>
        </DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
  )
}
