import { useStore } from '@nanostores/react'
import { useMemo } from 'react'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { Tip, TipKeybindLabel } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { hostHas } from '@/lib/host-capabilities'
import { AudioLines, iconSize, Layers3, Square } from '@/lib/icons'
import { $touchPointer } from '@/lib/touch-interaction'
import { cn } from '@/lib/utils'
import { recordAction } from '@/store/desktop-metrics'

import { GHOST_ICON_BTN, PRIMARY_ICON_BTN } from '../control-classes'
import { useVoiceLivePrewarm } from '../hooks/use-voice-live-prewarm'
import { sendButtonDisabled } from '../paused-reply'
import { touchTapClickHandlers } from '../touch-text-entry'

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
  // iPhone Safari drops the click of a first tap on Talk (#169453): a touch host clicks from touchend.
  const touchPointer = useStore($touchPointer)
  const talkTap = useMemo(() => (touchPointer ? touchTapClickHandlers() : undefined), [touchPointer])

  return (
    <>
      {busy && canSteer && onSteer && (
        <Tip delayDuration={PORTAL_TIP_DELAY} hoverable label={c.steer} placement="control">
          <Button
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
            aria-label={c.stop}
            className={cn(PRIMARY_ICON_BTN, 'portal-composer-stop')}
            disabled={disabled}
            onClick={() => {
              recordAction('composer.cancel', 'click')
              onStop()
            }}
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
            onClick={() => recordAction('composer.send', 'click')}
            onMouseDown={keepEditorFocus}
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
            {...talkTap}
            aria-label={c.talkToHermes}
            className={cn(PRIMARY_ICON_BTN, 'portal-composer-talk')}
            disabled={disabled}
            onClick={() => {
              recordAction('composer.voice', 'click')
              onStartConversation()
            }}
            onFocus={prewarmVoice}
            onPointerEnter={prewarmVoice}
            type="button"
          >
            <AudioLines className={iconSize.sm} />
          </Button>
        </Tip>
      )}
    </>
  )
}
