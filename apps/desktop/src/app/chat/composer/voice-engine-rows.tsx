import { engineKeySettings } from '@/app/settings/provider-settings-route'
import {
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  dropdownMenuRow
} from '@/components/ui/dropdown-menu'
import { useI18n } from '@/i18n'
import { triggerHaptic } from '@/lib/haptics'
import { isLiveEngineMode, LIVE_ENGINE_MODES, LIVE_ENGINE_SIGN_IN, type VoiceChatMode } from '@/lib/voice-live'
import { ENGINE_COPY, engineShortName } from '@/lib/voice-live-copy'
import { notifyError } from '@/store/notifications'
import { requestRoute } from '@/store/recovery-requests'
import {
  configuredVoiceChatMode,
  selectedVoiceChatMode,
  setVoiceChatMode,
  signInForLiveEngine
} from '@/store/voice-live'
import { voiceLiveOwnerKeysEditable } from '@/store/voice-live-owners'

import { useVoiceLiveOwner, useVoiceLiveStatus } from './hooks/use-voice-live-status'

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
 * row per engine opening its vendor key, and a sign-in row per engine a
 * subscription covers. Rendered inside whichever menu the
 * layout has room for (the folded voice menu, or the chevron on the start
 * button), so the same rows appear in both. Hidden while the backend has not
 * answered, so we never offer a switch it would refuse.
 */
export function VoiceEngineRows({ disabled }: { disabled: boolean }) {
  const { t } = useI18n()
  const c = t.composer
  // This composer's agent: a split's other chat must never receive the pick.
  const owner = useVoiceLiveOwner()
  const status = useVoiceLiveStatus()
  const keysEditable = voiceLiveOwnerKeysEditable(owner)

  if (status === null) {
    return null
  }

  const engines = LIVE_ENGINE_MODES.filter(mode => status.engines[mode])
  const missing = engines.filter(mode => !status.engines[mode]?.available)
  const signIns = missing.flatMap(mode => LIVE_ENGINE_SIGN_IN[mode] ?? [])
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
          setVoiceChatMode(value, owner).catch(error => notifyError(error, c.voiceEngineChangeFailed))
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
      {/* The Keys page edits the active route's agent: no shortcut for another agent's key. */}
      {(keysEditable ? missing : []).map(mode => (
        <DropdownMenuItem
          className={dropdownMenuRow}
          key={mode}
          onSelect={() => {
            triggerHaptic('open')
            requestRoute(engineKeySettings(mode, owner))
          }}
        >
          {ENGINE_COPY[mode](c).needsKey}
        </DropdownMenuItem>
      ))}
      {missing.length === 0 ? null : (
        <p className="text-muted-foreground max-w-72 px-2 pb-1.5 text-xs">{c.voiceEngineNotInNous}</p>
      )}
      {signIns.map(({ account, provider }) => (
        <DropdownMenuItem
          className={dropdownMenuRow}
          key={provider}
          onSelect={() => {
            triggerHaptic('open')
            signInForLiveEngine(provider, owner)
          }}
        >
          {c.voiceEngineSignIn(account)}
        </DropdownMenuItem>
      ))}
    </>
  )
}

/** Short name of the engine the next press starts (Auto resolved), or null until the backend has answered. */
export function useVoiceEngineName(): null | string {
  const { t } = useI18n()
  const status = useVoiceLiveStatus()

  return status === null ? null : engineShortName(t.composer, selectedVoiceChatMode(status))
}
