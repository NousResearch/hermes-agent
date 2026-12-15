import { useStore } from '@nanostores/react'
import { useState } from 'react'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import {
  DropdownMenu,
  DropdownMenuCheckboxItem,
  DropdownMenuContent,
  DropdownMenuItem,
  dropdownMenuRow,
  DropdownMenuSeparator,
  DropdownMenuTrigger
} from '@/components/ui/dropdown-menu'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { triggerHaptic } from '@/lib/haptics'
import { AudioLines, Ear, EarOff, iconSize, Loader2, Square, Users, Volume2, VolumeX } from '@/lib/icons'
import { cn } from '@/lib/utils'
import { $wakeWord, toggleWakeWord } from '@/store/wake-word'

import { ACTIVE_ICON_BTN, GHOST_ICON_BTN } from './control-classes'
import { MeetDialog } from './meet-dialog'
import type { ChatBarState, VoiceStatus } from './types'
import { VoiceEngineRows } from './voice-engine-rows'
import { useWakeNotice } from './wake-unheard'

export interface VoiceMenuProps {
  autoSpeak: boolean
  disabled: boolean
  state: ChatBarState
  voiceStatus: VoiceStatus
  onDictate: () => void
  onStartConversation: () => void
  onToggleAutoSpeak: () => void
}

/**
 * Every voice control behind one trigger: dictation, spoken replies, the
 * "hey hermes" wake word, and starting a full conversation.
 *
 * The bar carried four separate icon buttons — mic, speaker, ear, and the
 * voice-conversation primary — which is most of a Spotlight-width composer
 * spent on toggles that are set once and rarely touched. Collapsing them costs
 * one click on the rare change and gives the row back to the input.
 *
 * The trigger is not a static glyph: it REPORTS the loudest live voice state
 * (recording, transcribing, listening for the wake word, speaking replies), so
 * folding the controls away never hides the fact that something is listening.
 * A collapsed menu that looked idle while the mic was hot would be a worse
 * trade than the space it saves.
 */
function WakeWordMenuItem({
  disabled,
  loadingLabel,
  notice,
  pending,
  wakeLabel,
  wakeListening
}: {
  disabled: boolean
  loadingLabel: string
  notice: null | string
  pending: boolean
  wakeLabel: string
  wakeListening: boolean
}) {
  const detail = pending ? loadingLabel : notice
  const icon = pending ? (
    <Loader2 className={cn(iconSize.sm, 'animate-spin')} />
  ) : wakeListening ? (
    <Ear className={iconSize.sm} />
  ) : (
    <EarOff className={iconSize.sm} />
  )

  return (
    <DropdownMenuCheckboxItem
      checked={wakeListening}
      className={dropdownMenuRow}
      disabled={disabled || pending}
      onSelect={event => {
        event.preventDefault()
        triggerHaptic(wakeListening ? 'close' : 'open')
        void toggleWakeWord()
      }}
    >
      {icon}
      <span className="flex min-w-0 flex-col">
        <span>{wakeLabel}</span>
        {detail ? <span className="text-muted-foreground truncate text-xs">{detail}</span> : null}
      </span>
    </DropdownMenuCheckboxItem>
  )
}

export function VoiceMenu({
  autoSpeak,
  disabled,
  state,
  voiceStatus,
  onDictate,
  onStartConversation,
  onToggleAutoSpeak
}: VoiceMenuProps) {
  const { t } = useI18n()
  const c = t.composer
  const wake = useStore($wakeWord)
  const wakeNotice = useWakeNotice(wake.notice)
  const [meetOpen, setMeetOpen] = useState(false)

  const phrase = wake.phrase || 'hey hermes'
  const dictating = state.voice.active || voiceStatus !== 'idle'
  const wakeListening = wake.listening
  // Anything live keeps the trigger lit, so a folded menu can never look idle
  // while the mic is open.
  const active = dictating || wakeListening || autoSpeak

  const dictationLabel =
    voiceStatus === 'recording'
      ? c.stopDictation
      : voiceStatus === 'transcribing'
        ? c.transcribingDictation
        : c.voiceDictation

  const wakeLabel = wakeListening ? c.wakeWordListening(phrase) : c.wakeWordOff(phrase)
  const triggerLabel = dictating ? dictationLabel : wakeListening ? wakeLabel : c.voiceControls

  return (
    <>
      <DropdownMenu>
        <Tip label={wakeNotice && !dictating ? `${triggerLabel} — ${wakeNotice}` : triggerLabel} placement="control">
          <DropdownMenuTrigger asChild>
            <Button
              aria-label={triggerLabel}
              className={cn(GHOST_ICON_BTN, 'p-0', active && ACTIVE_ICON_BTN)}
              disabled={disabled}
              size="icon"
              type="button"
              variant="ghost"
            >
              {voiceStatus === 'recording' ? (
                <Square className={cn('fill-current', iconSize.xs)} />
              ) : voiceStatus === 'transcribing' ? (
                <Loader2 className={cn('animate-spin', iconSize.sm)} />
              ) : wakeListening ? (
                <Ear className={iconSize.sm} />
              ) : (
                <Codicon name="mic" size="0.875rem" />
              )}
            </Button>
          </DropdownMenuTrigger>
        </Tip>
        <DropdownMenuContent align="end" className="min-w-52">
          <DropdownMenuItem
            className={dropdownMenuRow}
            disabled={disabled}
            onSelect={() => {
              triggerHaptic('open')
              onStartConversation()
            }}
          >
            <AudioLines className={iconSize.sm} />
            {c.startVoice}
          </DropdownMenuItem>
          <DropdownMenuSeparator />
          <VoiceEngineRows disabled={disabled} />
          <DropdownMenuSeparator />
          {/* Checkbox items, because all three are toggles the user is reading
            the CURRENT state of — the reason they were pressed-state buttons
            before. A plain row would fold that state away with the menu. */}
          <DropdownMenuCheckboxItem
            checked={dictating}
            className={dropdownMenuRow}
            disabled={disabled || !state.voice.enabled || voiceStatus === 'transcribing'}
            onSelect={event => {
              // Keep the menu open: dictation is a mode you watch, and closing
              // on select hides the recording state the trigger just entered.
              event.preventDefault()
              triggerHaptic(dictating ? 'close' : 'open')
              onDictate()
            }}
          >
            {dictationLabel}
          </DropdownMenuCheckboxItem>
          <DropdownMenuCheckboxItem
            checked={autoSpeak}
            className={dropdownMenuRow}
            disabled={disabled}
            onSelect={event => {
              event.preventDefault()
              triggerHaptic(autoSpeak ? 'close' : 'open')
              onToggleAutoSpeak()
            }}
          >
            {autoSpeak ? <Volume2 className={iconSize.sm} /> : <VolumeX className={iconSize.sm} />}
            {autoSpeak ? c.stopSpeakingReplies : c.speakReplies}
          </DropdownMenuCheckboxItem>
          <WakeWordMenuItem
            disabled={disabled}
            loadingLabel={t.common.loading}
            notice={wakeNotice}
            pending={wake.pending}
            wakeLabel={wakeLabel}
            wakeListening={wakeListening}
          />
          <DropdownMenuSeparator />
          {/* Opens a setup dialog only: no mic, install or provider until the
            user answers, consents and presses start there. */}
          <DropdownMenuItem
            className={dropdownMenuRow}
            disabled={disabled}
            onSelect={() => {
              triggerHaptic('open')
              setMeetOpen(true)
            }}
          >
            <Users className={iconSize.sm} />
            {t.meet.menuItem}
          </DropdownMenuItem>
        </DropdownMenuContent>
      </DropdownMenu>
      <MeetDialog onOpenChange={setMeetOpen} open={meetOpen} />
    </>
  )
}
