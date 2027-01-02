import { useStore } from '@nanostores/react'
import { useCallback, useMemo } from 'react'

import { Codicon } from '@/components/ui/codicon'
import { FanMenu, type FanMenuItem } from '@/components/ui/fan-menu'
import { useI18n } from '@/i18n'
import { triggerHaptic } from '@/lib/haptics'
import { ChevronRight, Ear, EarOff, iconSize, Loader2, MessageSquareText, Square, Volume2, VolumeX } from '@/lib/icons'
import { cn } from '@/lib/utils'
import { $readAloudFinalOnly, setReadAloudFinalOnly } from '@/store/read-aloud-final-only'
import { $readAloudStopMode, setReadAloudStopMode } from '@/store/read-aloud-stop'
import { $wakeWord, toggleWakeWord } from '@/store/wake-word'

import { ACTIVE_ICON_BTN, GHOST_ICON_BTN } from './control-classes'
import type { ChatBarState, VoiceStatus } from './types'

export interface VoiceFanProps {
  autoSpeak: boolean
  disabled: boolean
  state: ChatBarState
  voiceStatus: VoiceStatus
  onDictate: () => void
  onToggleAutoSpeak: () => void
}

/**
 * The voice toggles behind one hub. The mic is the button in the row; hovering
 * it fans the others — spoken replies, what Stop silences while they are read, and the wake
 * word — out of it.
 * Starting a conversation stays on the primary button beside it.
 *
 * The hub is the mic and reports dictation only (recording, transcribing);
 * each disc carries its own on-state.
 *
 * Items are memoized on the handful of state bits they read, so the fan only
 * re-renders when a toggle actually flips — not on every composer keystroke.
 */
export function VoiceFan({ autoSpeak, disabled, state, voiceStatus, onDictate, onToggleAutoSpeak }: VoiceFanProps) {
  const { t } = useI18n()
  const c = t.composer
  const wake = useStore($wakeWord)
  const stopMode = useStore($readAloudStopMode)
  const finalOnly = useStore($readAloudFinalOnly)

  const phrase = wake.phrase || 'hey hermes'
  const dictating = state.voice.active || voiceStatus !== 'idle'
  const wakeListening = wake.listening
  const wakePending = wake.pending

  const dictationLabel =
    voiceStatus === 'recording'
      ? c.stopDictation
      : voiceStatus === 'transcribing'
        ? c.transcribingDictation
        : c.voiceDictation

  const hubLabel = dictating ? dictationLabel : c.voiceDictation

  const dictate = useCallback(() => {
    triggerHaptic(dictating ? 'close' : 'open')
    onDictate()
  }, [dictating, onDictate])

  // The hub is the mic and only dictation lights it. The wake word has its own
  // disc with its own on-state; mirroring it here read as dictation being on.
  const hub = useMemo(
    () => ({
      id: 'dictate',
      active: dictating,
      className: cn(GHOST_ICON_BTN, 'rounded-full p-0', dictating && ACTIVE_ICON_BTN),
      disabled: disabled || !state.voice.enabled || voiceStatus === 'transcribing',
      icon:
        voiceStatus === 'recording' ? (
          <Square className={cn('fill-current', iconSize.xs)} />
        ) : voiceStatus === 'transcribing' ? (
          <Loader2 className={cn('animate-spin', iconSize.sm)} />
        ) : (
          <Codicon name="mic" size="0.875rem" />
        ),
      label: hubLabel,
      onSelect: dictate
    }),
    [dictate, dictating, disabled, hubLabel, state.voice.enabled, voiceStatus]
  )

  const items = useMemo<FanMenuItem[]>(
    () => [
      {
        id: 'speak',
        active: autoSpeak,
        disabled,
        icon: autoSpeak ? <Volume2 className={iconSize.sm} /> : <VolumeX className={iconSize.sm} />,
        label: autoSpeak ? c.stopSpeakingReplies : c.speakReplies,
        onSelect: () => {
          triggerHaptic(autoSpeak ? 'close' : 'open')
          onToggleAutoSpeak()
        }
      },
      // What Stop silences while replies are read aloud: the current reply, or the whole turn.
      ...(autoSpeak
        ? [
            {
              id: 'stop-mode',
              active: false,
              disabled,
              icon:
                stopMode === 'current' ? (
                  <ChevronRight className={iconSize.sm} />
                ) : (
                  <Square className={iconSize.xs} />
                ),
              label: stopMode === 'current' ? c.readAloudStopCurrent : c.readAloudStopTurn,
              onSelect: () => {
                triggerHaptic('selection')
                setReadAloudStopMode(stopMode === 'current' ? 'turn' : 'current')
              }
            },
            // Read every message as it is written, or only the turn's final reply once it ends.
            {
              id: 'final-only',
              active: finalOnly,
              disabled,
              icon: <MessageSquareText className={iconSize.sm} />,
              label: finalOnly ? c.readAloudFinalOnly : c.readAloudEveryMessage,
              onSelect: () => {
                triggerHaptic('selection')
                setReadAloudFinalOnly(!finalOnly)
              }
            }
          ]
        : []),
      {
        id: 'wake',
        active: wakeListening,
        disabled: disabled || wakePending,
        icon: wakeListening ? <Ear className={iconSize.sm} /> : <EarOff className={iconSize.sm} />,
        label: c.wakeWord(phrase),
        onSelect: () => {
          triggerHaptic(wakeListening ? 'close' : 'open')
          void toggleWakeWord()
        }
      }
    ],
    [autoSpeak, c, disabled, finalOnly, onToggleAutoSpeak, phrase, stopMode, wakeListening, wakePending]
  )

  return <FanMenu direction="vertical" hub={hub} items={items} label={c.voiceControls} />
}
