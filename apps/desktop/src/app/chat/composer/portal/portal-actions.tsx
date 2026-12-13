import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { Tip, TipKeybindLabel } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { hostHas } from '@/lib/host-capabilities'
import { iconSize, Square } from '@/lib/icons'
import { cn } from '@/lib/utils'
import { recordAction } from '@/store/desktop-metrics'

import { PRIMARY_ICON_BTN } from '../control-classes'
import { sendButtonDisabled } from '../paused-reply'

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
 * The right edge: ONE primary circle, and it only ever speaks Send / Stop.
 *
 * - Content in the draft → Send (↑), clickable. Idle: submits. Mid-turn: parks the
 *   draft in this run's queue (the old separate Queue icon is gone — Send absorbed
 *   it). A waiting setup card takes typed text as its answer, so cardWaiting submits.
 * - Empty + running → Stop (the row's only click-to-cancel; Esc still halts too).
 * - Empty + idle → Send, greyed out. The old Talk circle is gone: voice lives in
 *   the expanded tools panel (portal-composer.tsx), never on the send button.
 *
 * canSteer / onSteer / onStartConversation stay in the props contract for callers;
 * the row simply no longer paints Steer or Talk.
 */
export function PortalPrimaryActions({
  busy,
  canSubmit,
  cardWaiting,
  disabled,
  hasComposerPayload,
  onQueue,
  onStop
}: PortalPrimaryActionsProps) {
  const { t } = useI18n()
  const c = t.composer

  // ── Content present → the send button, always clickable ──────────────────
  if (hasComposerPayload) {
    // A waiting setup card answers with the draft (submit); any other send during
    // a live turn queues it for this run.
    const queueInstead = busy && !cardWaiting

    return (
      <Tip
        delayDuration={PORTAL_TIP_DELAY}
        hoverable
        label={
          <TipKeybindLabel
            actionId={queueInstead ? 'composer.queue' : 'composer.send'}
            text={queueInstead ? c.queueMessage : c.send}
          />
        }
        placement="control"
      >
        <Button
          aria-label={queueInstead ? c.queueMessage : c.send}
          className={cn(PRIMARY_ICON_BTN, 'portal-composer-send')}
          disabled={queueInstead ? disabled : sendButtonDisabled(disabled, canSubmit)}
          onClick={() => {
            recordAction(queueInstead ? 'composer.queue' : 'composer.send', 'click')
            if (queueInstead) onQueue()
          }}
          onMouseDown={keepEditorFocus}
          type={queueInstead ? 'button' : 'submit'}
        >
          <Codicon name="arrow-up" size="1rem" />
        </Button>
      </Tip>
    )
  }

  // ── Empty + running → stop ────────────────────────────────────────────────
  if (busy) {
    return (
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
    )
  }

  // ── Empty + idle → send stays, greyed. No Talk circle. ────────────────────
  return (
    <Tip
      delayDuration={PORTAL_TIP_DELAY}
      hoverable
      label={<TipKeybindLabel actionId="composer.send" text={c.send} />}
      placement="control"
    >
      <Button
        aria-label={c.send}
        className={cn(PRIMARY_ICON_BTN, 'portal-composer-send')}
        disabled
        type="button"
      >
        <Codicon name="arrow-up" size="1rem" />
      </Button>
    </Tip>
  )
}
