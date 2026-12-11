import { useStore } from '@nanostores/react'

import {
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  dropdownMenuRow
} from '@/components/ui/dropdown-menu'
import { type Translations, useI18n } from '@/i18n'
import { triggerHaptic } from '@/lib/haptics'
import { isLiveEngineMode, LIVE_ENGINE_MODES, type LiveEngineMode, type VoiceChatMode } from '@/lib/voice-live'
import { notifyError } from '@/store/notifications'
import { requestRoute } from '@/store/recovery-requests'
import { $voiceLiveStatus, configuredVoiceChatMode, selectedVoiceChatMode, setVoiceChatMode } from '@/store/voice-live'

const VOICE_SETTINGS_ROUTE = '/settings?tab=config:voice&full=1'

type ComposerCopy = Translations['composer']

/** Each engine's menu row, short name and missing-key hint. */
const ENGINE_COPY: Record<LiveEngineMode, (c: ComposerCopy) => { label: string; needsKey: string; short: string }> = {
  'gemini-live': c => ({
    label: c.voiceEngineGeminiLive,
    needsKey: c.voiceEngineGeminiLiveNeedsKey,
    short: c.voiceEngineGeminiLiveShort
  }),
  'gpt-live': c => ({ label: c.voiceEngineLive, needsKey: c.voiceEngineLiveNeedsKey, short: c.voiceEngineLiveShort }),
  'grok-live': c => ({
    label: c.voiceEngineGrokLive,
    needsKey: c.voiceEngineGrokLiveNeedsKey,
    short: c.voiceEngineGrokLiveShort
  })
}

function engineShortName(c: ComposerCopy, mode: Exclude<VoiceChatMode, 'auto'>): string {
  return isLiveEngineMode(mode) ? ENGINE_COPY[mode](c).short : c.voiceEngineChainedShort
}

function isVoiceChatMode(value: string): value is VoiceChatMode {
  return value === 'auto' || value === 'chained' || isLiveEngineMode(value)
}

/**
 * Which engine the next voice conversation mounts: Auto (the first live
 * engine with a key, else chained), the chained speech-to-text → Hermes →
 * speech loop, or one live speech-to-speech engine delegating to Hermes.
 *
 * Radio rows, not a toggle: the user is choosing between named things and the
 * checked row tells them which one the next press starts; the Auto row names
 * the engine it resolves to. A live row without its key is disabled, with a
 * Settings row naming the missing keys. Rendered inside whichever menu the
 * layout has room for (the folded voice menu, or the chevron on the start
 * button), so the same rows appear in both. Hidden while the backend has not
 * answered, so we never offer a switch it would refuse.
 */
export function VoiceEngineRows({ disabled }: { disabled: boolean }) {
  const { t } = useI18n()
  const c = t.composer
  const status = useStore($voiceLiveStatus)

  if (status === null) {
    return null
  }

  const engines = LIVE_ENGINE_MODES.filter(mode => status.engines[mode])
  const missing = engines.filter(mode => !status.engines[mode]?.available).map(mode => ENGINE_COPY[mode](c).needsKey)
  // A backend from before the engine table knows only chained | gpt-live: no Auto row there.
  const autoKnown = status.selected === 'auto' || engines.length > 1

  return (
    <>
      <DropdownMenuLabel>{c.voiceEngine}</DropdownMenuLabel>
      <DropdownMenuRadioGroup
        onValueChange={value => {
          if (!isVoiceChatMode(value)) {
            return
          }

          triggerHaptic('open')
          setVoiceChatMode(value).catch(error => notifyError(error, c.voiceEngineChangeFailed))
        }}
        value={configuredVoiceChatMode(status)}
      >
        {autoKnown ? (
          <DropdownMenuRadioItem className={dropdownMenuRow} disabled={disabled} value="auto">
            {status.selected === 'auto'
              ? c.voiceEngineAutoPicked(engineShortName(c, selectedVoiceChatMode(status)))
              : c.voiceEngineAuto}
          </DropdownMenuRadioItem>
        ) : null}
        <DropdownMenuRadioItem className={dropdownMenuRow} disabled={disabled} value="chained">
          {c.voiceEngineChained}
        </DropdownMenuRadioItem>
        {engines.map(mode => (
          <DropdownMenuRadioItem
            className={dropdownMenuRow}
            disabled={disabled || !status.engines[mode]?.available}
            key={mode}
            value={mode}
          >
            {ENGINE_COPY[mode](c).label}
          </DropdownMenuRadioItem>
        ))}
      </DropdownMenuRadioGroup>
      {missing.length === 0 ? null : (
        <DropdownMenuItem
          className={dropdownMenuRow}
          onSelect={() => {
            triggerHaptic('open')
            requestRoute(VOICE_SETTINGS_ROUTE)
          }}
        >
          <span className="flex min-w-0 flex-col">
            <span>{t.settings.subpages.voiceConversation}</span>
            <span className="text-muted-foreground truncate text-xs">{missing.join(' · ')}</span>
          </span>
        </DropdownMenuItem>
      )}
    </>
  )
}

/** Short name of the engine the next press starts (Auto resolved), or null until the backend has answered. */
export function useVoiceEngineName(): null | string {
  const { t } = useI18n()
  const status = useStore($voiceLiveStatus)

  return status === null ? null : engineShortName(t.composer, selectedVoiceChatMode(status))
}
