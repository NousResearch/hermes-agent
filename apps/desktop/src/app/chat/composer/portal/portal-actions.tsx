import type { MouseEvent as ReactMouseEvent, PointerEvent as ReactPointerEvent, RefObject } from 'react'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { HERMES_CONTEXT_MENU_TRIGGER_ATTR } from '@/components/ui/context-menu'
import { Tip, TipKeybindLabel } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { hostHas } from '@/lib/host-capabilities'
import { AudioLines, iconSize, Layers3, Square } from '@/lib/icons'
import { cn } from '@/lib/utils'
import { recordAction } from '@/store/desktop-metrics'

import { composerSendLabel } from '../busy-submit-state'
import { GHOST_ICON_BTN, PRIMARY_ICON_BTN } from '../control-classes'
import { useVoiceLivePrewarm } from '../hooks/use-voice-live-prewarm'
import { sendButtonDisabled } from '../paused-reply'
import { useTouchSendTap } from '../touch-send-tap'
import { usePaneGatedMenu } from '../use-pane-gated-menu'

import { PortalSendMenu, useHoldPress } from './portal-send-menu'
import { PORTAL_TIP_DELAY } from './tip'
import type { PortalBusyAction } from './turn-controls'

/** Browser-hosted Desktop keeps the editor focused through a press (an iOS tap would drop the
 *  on-screen keyboard); native keeps the press's blur, which closes an open completion list. */
function keepEditorFocus(event: { preventDefault: () => void }) {
  if (hostHas('keepFocusOnPress')) {
    event.preventDefault()
  }
}

interface PortalPrimaryActionsProps {
  busy: boolean
  /** What Enter does to the running turn (the busy-input setting); Send does the same. */
  busyAction?: PortalBusyAction
  canSteer: boolean
  canSubmit: boolean
  cardWaiting: boolean
  disabled: boolean
  editorRef?: RefObject<HTMLDivElement | null>
  hasComposerPayload: boolean
  onQueue: () => void
  onStartConversation: () => void
  onSteer?: () => void
  onStop: () => void
}

/**
 * The right edge: one 36px primary circle (brand-blue Send ↑ while there is a payload, the
 * high-contrast Talk / Stop circle otherwise), plus the flat icon buttons a live turn earns: Steer
 * and Queue, minus the one Send itself does. While a turn runs, holding Send opens every choice.
 */
export function PortalPrimaryActions({
  busy,
  busyAction = 'interrupt',
  canSteer,
  canSubmit,
  cardWaiting,
  disabled,
  editorRef,
  hasComposerPayload,
  onQueue,
  onStartConversation,
  onSteer,
  onStop
}: PortalPrimaryActionsProps) {
  const { t } = useI18n()
  const c = t.composer
  // Mint the live engine's session grant while the user reaches for Talk.
  const prewarmVoice = useVoiceLivePrewarm(!disabled && !busy)

  const touchSend = useTouchSendTap(() => recordAction('composer.send', 'click'))

  const sendsIntoTurn = busy && hasComposerPayload
  const steer = busy && canSteer ? onSteer : undefined
  const queue = sendsIntoTurn && !cardWaiting ? onQueue : undefined
  const menu = usePaneGatedMenu({ shut: !sendsIntoTurn || disabled })

  const hold = useHoldPress(sendsIntoTurn && !disabled, () => {
    // The finger is still down: its release must not count as a tap on Send.
    touchSend.onPointerCancel()
    menu.setOpen(true)
  })

  // The primary slot is one React element in every state: after a touch send
  // submits, React re-renders Stop (or Talk) into the same DOM button, and the
  // trailing click would act on it. Drop that click — it belongs to the send.
  const primaryClick = (event: ReactMouseEvent<HTMLButtonElement>, act: () => void) => {
    if (hold.swallowClick(event) || touchSend.swallowTrailingClick(event)) {
      return
    }

    act()
  }

  const touchPress = {
    onPointerCancel: touchSend.onPointerCancel,
    onPointerDown: (event: ReactPointerEvent<HTMLButtonElement>) => {
      hold.forget()
      touchSend.onPointerDown(event)
    },
    onPointerUp: touchSend.onPointerUp
  }

  return (
    <>
      {steer && busyAction !== 'steer' && (
        <Tip delayDuration={PORTAL_TIP_DELAY} hoverable label={c.steer} placement="control">
          <Button
            aria-label={c.steer}
            className={GHOST_ICON_BTN}
            disabled={disabled}
            onClick={steer}
            size="icon"
            type="button"
            variant="ghost"
          >
            <Codicon name="debug-step-over" size="0.875rem" />
          </Button>
        </Tip>
      )}
      {queue && busyAction !== 'queue' && (
        <Tip
          delayDuration={PORTAL_TIP_DELAY}
          hoverable
          label={<TipKeybindLabel actionId="composer.queue" text={c.queueMessage} />}
          placement="control"
        >
          <Button
            aria-label={c.queueMessage}
            className={cn(GHOST_ICON_BTN, 'portal-composer-queue')}
            disabled={disabled}
            onClick={queue}
            size="icon"
            type="button"
            variant="ghost"
          >
            <Layers3 className={iconSize.sm} />
          </Button>
        </Tip>
      )}
      {hasComposerPayload ? (
        renderSendButton({
          disabled: sendButtonDisabled(disabled, canSubmit),
          hold,
          holdHint: c.holdForOptions,
          label: busyAction === 'send' || cardWaiting ? c.send : composerSendLabel(busy, busyAction, c),
          onClick: event => primaryClick(event, () => recordAction('composer.send', 'click')),
          onOpenMenu: sendsIntoTurn ? () => menu.setOpen(true) : undefined,
          touchPress
        })
      ) : busy ? (
        <Tip delayDuration={PORTAL_TIP_DELAY} hoverable label={c.stop} placement="control">
          <Button
            aria-label={c.stop}
            className={cn(PRIMARY_ICON_BTN, 'portal-composer-stop')}
            disabled={disabled}
            onClick={event =>
              primaryClick(event, () => {
                recordAction('composer.cancel', 'click')
                onStop()
              })
            }
            {...touchPress}
            type="button"
          >
            <Square className={cn('fill-current', iconSize.sm)} />
          </Button>
        </Tip>
      ) : (
        <Tip
          delayDuration={PORTAL_TIP_DELAY}
          hoverable
          label={<TipKeybindLabel actionId="composer.voice" text={c.talkToHermes} />}
          placement="control"
        >
          <Button
            aria-label={c.talkToHermes}
            className={cn(PRIMARY_ICON_BTN, 'portal-composer-talk')}
            disabled={disabled}
            onClick={event =>
              primaryClick(event, () => {
                recordAction('composer.voice', 'click')
                onStartConversation()
              })
            }
            onFocus={prewarmVoice}
            onPointerEnter={prewarmVoice}
            {...touchPress}
            type="button"
          >
            <AudioLines className={iconSize.sm} />
          </Button>
        </Tip>
      )}
      {sendsIntoTurn && (
        <PortalSendMenu
          editorRef={editorRef}
          menu={menu}
          onQueue={queue}
          onSteer={steer}
          onStop={() => {
            recordAction('composer.cancel', 'menu')
            onStop()
          }}
        />
      )}
    </>
  )
}

interface SendButtonOptions {
  disabled: boolean
  hold: ReturnType<typeof useHoldPress>
  holdHint: string
  label: string
  onClick: (event: ReactMouseEvent<HTMLButtonElement>) => void
  /** Set while a turn runs: holding or right-clicking offers the other ways to send. */
  onOpenMenu?: () => void
  touchPress: Pick<ReturnType<typeof useTouchSendTap>, 'onPointerCancel' | 'onPointerDown' | 'onPointerUp'>
}

/** A render helper, not a component: its own type would remount the slot Send shares with Stop and Talk. */
function renderSendButton({ disabled, hold, holdHint, label, onClick, onOpenMenu, touchPress }: SendButtonOptions) {
  return (
    <Tip
      delayDuration={PORTAL_TIP_DELAY}
      hoverable
      label={
        <>
          <TipKeybindLabel actionId="composer.send" text={label} />
          {onOpenMenu && <span className="block opacity-55">{holdHint}</span>}
        </>
      }
      placement="control"
    >
      <Button
        aria-haspopup={onOpenMenu ? 'menu' : undefined}
        aria-label={label}
        className={cn(PRIMARY_ICON_BTN, 'portal-composer-send')}
        disabled={disabled}
        onClick={onClick}
        onContextMenu={event => {
          if (onOpenMenu) {
            event.preventDefault()
            // This press opened the menu, so letting go must not send.
            hold.claim()
            touchPress.onPointerCancel()
            onOpenMenu()
          }
        }}
        onMouseDown={keepEditorFocus}
        onPointerCancel={() => {
          hold.cancel()
          touchPress.onPointerCancel()
        }}
        // Only Send cancels its press default: it has the pointerup submit as a
        // fallback if the canceled press costs the click. Stop and Talk have no such
        // fallback, so their pointerdown must leave the click path untouched.
        onPointerDown={(event: ReactPointerEvent<HTMLButtonElement>) => {
          keepEditorFocus(event)
          touchPress.onPointerDown(event)
          hold.onPointerDown(event)
        }}
        onPointerLeave={hold.cancel}
        onPointerMove={hold.onPointerMove}
        onPointerUp={event => {
          hold.cancel()
          touchPress.onPointerUp(event)
        }}
        type="submit"
        // The app's own right-click menu stands aside, also while the composer floats.
        {...(onOpenMenu ? { [HERMES_CONTEXT_MENU_TRIGGER_ATTR]: '' } : {})}
      >
        <Codicon name="arrow-up" size="1rem" />
      </Button>
    </Tip>
  )
}
