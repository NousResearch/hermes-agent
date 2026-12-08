import { useStore } from '@nanostores/react'

import {
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  dropdownMenuRow
} from '@/components/ui/dropdown-menu'
import { useI18n } from '@/i18n'
import { triggerHaptic } from '@/lib/haptics'
import { notifyError } from '@/store/notifications'
import { requestRoute } from '@/store/recovery-requests'
import { $voiceLiveStatus, providerStatusFor, selectedVoiceChatMode, setVoiceChatMode } from '@/store/voice-live'

const VOICE_SETTINGS_ROUTE = '/settings?tab=config:voice&full=1'
/**
 * Which engine the next voice conversation mounts: the chained
 * speech-to-text → Hermes → speech loop, or GPT-Live delegating to Hermes.
 *
 * Radio rows, not a toggle: the user is choosing between two named things and
 * the checked row tells them which one the next press starts. Rendered inside
 * whichever menu the layout has room for (the folded voice menu, or the
 * right-click menu on the start button), so the same rows appear in both.
 * Hidden while the backend has not answered or predates the mode, so we never
 * offer a switch the gateway would refuse with 4002.
 */
export function VoiceEngineRows({ disabled }: { disabled: boolean }) {
  const { t } = useI18n()
  const c = t.composer
  const status = useStore($voiceLiveStatus)

  if (status === null) {
    return null
  }

  const gptLive = providerStatusFor(status, 'gpt-live')
  const gptLiveAvailable = gptLive?.available ?? status.available
  const geminiLive = providerStatusFor(status, 'gemini-live')
  const geminiLiveSupported = geminiLive !== null
  const geminiLiveAvailable = geminiLive?.available ?? false

  const missingHints: string[] = []
  if (!gptLiveAvailable) {
    missingHints.push(gptLive?.reason ?? c.voiceEngineLiveNeedsKey)
  }
  if (geminiLiveSupported && !geminiLiveAvailable) {
    missingHints.push(geminiLive?.reason ?? c.voiceEngineGeminiLiveNeedsKey)
  }

  return (
    <>
      <DropdownMenuLabel>{c.voiceEngine}</DropdownMenuLabel>
      <DropdownMenuRadioGroup
        onValueChange={value => {
          if (value !== 'chained' && value !== 'gpt-live' && value !== 'gemini-live') {
            return
          }

          triggerHaptic('open')
          setVoiceChatMode(value).catch(error => notifyError(error, c.voiceEngineChangeFailed))
        }}
        value={selectedVoiceChatMode(status)}
      >
        <DropdownMenuRadioItem className={dropdownMenuRow} disabled={disabled} value="chained">
          {c.voiceEngineChained}
        </DropdownMenuRadioItem>
        <DropdownMenuRadioItem className={dropdownMenuRow} disabled={disabled || !gptLiveAvailable} value="gpt-live">
          {c.voiceEngineLive}
        </DropdownMenuRadioItem>
        {geminiLiveSupported ? (
          <DropdownMenuRadioItem
            className={dropdownMenuRow}
            disabled={disabled || !geminiLiveAvailable}
            value="gemini-live"
          >
            {c.voiceEngineGeminiLive}
          </DropdownMenuRadioItem>
        ) : null}
      </DropdownMenuRadioGroup>
      {missingHints.length === 0 ? null : (
        <DropdownMenuItem
          className={dropdownMenuRow}
          onSelect={() => {
            triggerHaptic('open')
            requestRoute(VOICE_SETTINGS_ROUTE)
          }}
        >
          <span className="flex min-w-0 flex-col">
            <span>{t.settings.subpages.voiceConversation}</span>
            <span className="text-muted-foreground truncate text-xs">{missingHints.join(' · ')}</span>
          </span>
        </DropdownMenuItem>
      )}
    </>
  )
}

/** Short engine name for tooltips, or null until the backend has answered. */
export function useVoiceEngineName(): null | string {
  const { t } = useI18n()
  const status = useStore($voiceLiveStatus)

  if (status === null) {
    return null
  }

  const mode = selectedVoiceChatMode(status)

  if (mode === 'gemini-live') {
    return t.composer.voiceEngineGeminiLiveShort
  }

  if (mode === 'gpt-live') {
    return t.composer.voiceEngineLiveShort
  }

  return t.composer.voiceEngineChainedShort
}
