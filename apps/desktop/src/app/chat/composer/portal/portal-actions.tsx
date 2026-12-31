import type { MouseEvent as ReactMouseEvent, PointerEvent as ReactPointerEvent } from 'react'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { Tip, TipKeybindLabel } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { hostHas } from '@/lib/host-capabilities'
import { AudioLines, iconSize, Layers3, Square } from '@/lib/icons'
import { cn } from '@/lib/utils'
import { recordAction } from '@/store/desktop-metrics'

import { GHOST_ICON_BTN, PRIMARY_ICON_BTN } from '../control-classes'
import { useVoiceLivePrewarm } from '../hooks/use-voice-live-prewarm'
import { sendButtonDisabled } from '../paused-reply'
import { useTouchSendTap } from '../touch-send-tap'
import { useTouchTapClick } from '../touch-text-entry'

import { PORTAL_TIP_DELAY } from './tip'

/** Browser-hosted Desktop keeps the editor focused through a press (an iOS tap would drop the
 *  on-screen keyboard); native keeps the press's blur, which closes an open completion list. */
function keepEditorFocus(event: { preventDefault: () => void }) {
  if (hostHas('keepFocusOnPress')) {
    event.preventDefault()
  }
}

interface PortalPrimaryActionsProps {
  busy: boolean
  canSteer: boolean
  canSubmit: boolean
  cardWaiting: boolean
  disabled: boolean
  hasComposerPayload: boolean
  onQueue: () => void
  onStartConversation: () => void
  onSteer?: () => void
  onStop: () => void
}

/**
 * The right edge: one 36px primary circle (brand-blue Send ↑ while there is a payload, the
 * high-contrast Talk / Stop circle otherwise), plus the two flat icon buttons a live turn earns —
 * Queue when there is text to park, Steer where the session supports it.
 */
export function PortalPrimaryActions({
  busy,
  canSteer,
  canSubmit,
  cardWaiting,
  disabled,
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
  // iPhone Safari drops the click of a first tap (#169453): a touch host clicks from touchend. Talk
  // and Stop share one slot, so one tracker: a tap that began on Send never lands on either.
  const primaryTap = useTouchTapClick()
  const queueTap = useTouchTapClick()
  const steerTap = useTouchTapClick()

  const touchSend = useTouchSendTap(() => recordAction('composer.send', 'click'))

  // The primary slot is one React element in every state: after a touch send
  // submits, React re-renders Stop (or Talk) into the same DOM button, and the
  // trailing click would act on it. Drop that click — it belongs to the send.
  const primaryClick = (event: ReactMouseEvent<HTMLButtonElement>, act: () => void) => {
    if (touchSend.swallowTrailingClick(event)) {
      return
    }

    act()
  }

  const touchPress = {
    onPointerCancel: touchSend.onPointerCancel,
    onPointerDown: touchSend.onPointerDown,
    onPointerUp: touchSend.onPointerUp
  }

  // Only Send cancels its press default: it has the pointerup submit as a
  // fallback if the canceled press costs the click. Stop and Talk act on the
  // click (their own tap's, on a touch host), so their pointerdown must leave
  // the click path untouched.
  const sendPress = {
    ...touchPress,
    onPointerDown: (event: ReactPointerEvent<HTMLButtonElement>) => {
      keepEditorFocus(event)
      touchSend.onPointerDown(event)
    }
  }

  return (
    <>
      {busy && canSteer && onSteer && (
        <Tip
          delayDuration={PORTAL_TIP_DELAY}
          hoverable
          label={<TipKeybindLabel actionId="composer.steer" text={c.steer} />}
          placement="control"
        >
          <Button
            {...steerTap}
            aria-label={c.steer}
            className={GHOST_ICON_BTN}
            disabled={disabled}
            onClick={onSteer}
            size="icon"
            type="button"
            variant="ghost"
          >
            <Codicon name="debug-step-over" size="0.875rem" />
          </Button>
        </Tip>
      )}
      {busy && hasComposerPayload && !cardWaiting && (
        <Tip
          delayDuration={PORTAL_TIP_DELAY}
          hoverable
          label={<TipKeybindLabel actionId="composer.queue" text={c.queueMessage} />}
          placement="control"
        >
          <Button
            {...queueTap}
            aria-label={c.queueMessage}
            className={cn(GHOST_ICON_BTN, 'portal-composer-queue')}
            disabled={disabled}
            onClick={onQueue}
            size="icon"
            type="button"
            variant="ghost"
          >
            <Layers3 className={iconSize.sm} />
          </Button>
        </Tip>
      )}
      {busy ? (
        <Tip delayDuration={PORTAL_TIP_DELAY} hoverable label={c.stop} placement="control">
          <Button
            {...primaryTap}
            aria-label={c.stop}
            className={cn(PRIMARY_ICON_BTN, 'portal-composer-stop')}
            disabled={disabled}
            onClick={event =>
              primaryClick(event, () => {
                recordAction('composer.cancel', 'click')
                onStop()
              })
            }
            onPointerCancel={touchPress.onPointerCancel}
            onPointerDown={touchPress.onPointerDown}
            onPointerUp={touchPress.onPointerUp}
            type="button"
          >
            <Square className={cn('fill-current', iconSize.sm)} />
          </Button>
        </Tip>
      ) : hasComposerPayload ? (
        <Tip
          delayDuration={PORTAL_TIP_DELAY}
          hoverable
          label={<TipKeybindLabel actionId="composer.send" text={c.send} />}
          placement="control"
        >
          <Button
            aria-label={c.send}
            className={cn(PRIMARY_ICON_BTN, 'portal-composer-send')}
            disabled={sendButtonDisabled(disabled, canSubmit)}
            onClick={event => primaryClick(event, () => recordAction('composer.send', 'click'))}
            onMouseDown={keepEditorFocus}
            onPointerCancel={sendPress.onPointerCancel}
            onPointerDown={sendPress.onPointerDown}
            onPointerUp={sendPress.onPointerUp}
            type="submit"
          >
            <Codicon name="arrow-up" size="1rem" />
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
            {...primaryTap}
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
            onPointerCancel={touchPress.onPointerCancel}
            onPointerDown={touchPress.onPointerDown}
            onPointerEnter={prewarmVoice}
            onPointerUp={touchPress.onPointerUp}
            type="button"
          >
            <AudioLines className={iconSize.sm} />
          </Button>
        </Tip>
      )}
    </>
  )
}
