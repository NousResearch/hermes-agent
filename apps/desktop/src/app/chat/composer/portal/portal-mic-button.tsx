import { Button } from '@/components/ui/button'
import { Tip, TipKeybindLabel } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { iconSize, Mic } from '@/lib/icons'
import { cn } from '@/lib/utils'
import { recordAction } from '@/store/desktop-metrics'

import { ACTIVE_ICON_BTN, GHOST_ICON_BTN } from '../control-classes'
import { useTouchTapClick } from '../touch-text-entry'
import type { VoiceStatus } from '../types'

import { PORTAL_TIP_DELAY } from './tip'

interface PortalMicButtonProps {
  disabled: boolean
  onDictate: () => void
  status: VoiceStatus
}

/** Dictation's on/off switch. In the composer `PortalDictationBar` takes its place while dictation is
 *  on. The split `▾` beside it carries the voice OPTIONS; this button is the switch. */
export function PortalMicButton({ disabled, onDictate, status }: PortalMicButtonProps) {
  const { t } = useI18n()
  const c = t.composer
  const tap = useTouchTapClick()
  const on = status === 'recording'
  // Off and finishing (the last words are landing in the draft): the switch reads off and waits.
  const settling = status === 'transcribing'
  const label = on ? c.turnOffDictation : c.dictate

  return (
    <Tip
      delayDuration={PORTAL_TIP_DELAY}
      hoverable
      label={<TipKeybindLabel actionId="composer.dictate" text={label} />}
      placement="control"
    >
      <Button
        {...tap}
        aria-label={label}
        aria-pressed={on}
        className={cn(GHOST_ICON_BTN, 'portal-composer-mic', on && ACTIVE_ICON_BTN)}
        data-dictation={on ? 'on' : 'off'}
        disabled={settling || (disabled && !on)}
        onClick={() => {
          recordAction('composer.dictate', 'click')
          onDictate()
        }}
        size="icon"
        type="button"
        variant="ghost"
      >
        <Mic className={iconSize.sm} />
      </Button>
    </Tip>
  )
}
