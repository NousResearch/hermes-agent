import type { ReadableAtom } from 'nanostores'

import { Button } from '@/components/ui/button'
import { Tip, TipKeybindLabel } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { iconSize, Mic } from '@/lib/icons'
import { cn } from '@/lib/utils'
import { recordAction } from '@/store/desktop-metrics'

import { ACTIVE_ICON_BTN, GHOST_ICON_BTN } from '../control-classes'
import { useTouchTapClick } from '../touch-text-entry'
import type { VoiceStatus } from '../types'

import { PortalMicWaveform } from './portal-mic-waveform'
import { PORTAL_TIP_DELAY } from './tip'

interface PortalMicButtonProps {
  disabled: boolean
  /** The dictation mic's loudness, drawn inside the button while dictation is on. */
  levelStore: ReadableAtom<number>
  onDictate: () => void
  status: VoiceStatus
}

/** Dictation's on/off switch. On: pressed, with the mic's waveform, and the words stream into the
 *  composer; off: the transcript stays in the draft. The split `▾` beside it carries the voice
 *  OPTIONS; this button is the switch. */
export function PortalMicButton({ disabled, levelStore, onDictate, status }: PortalMicButtonProps) {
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
        {on && <PortalMicWaveform levelStore={levelStore} muted={false} />}
      </Button>
    </Tip>
  )
}
