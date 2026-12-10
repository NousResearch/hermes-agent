import { useStore } from '@nanostores/react'

import type { OwnerScope } from '@/api/client'
import { apiKeysTarget, isMissingKeyReason, settingsOwnerFor, voiceSettingsTarget } from '@/app/settings/helpers'
import { useScopedVoiceLiveStatus } from '@/app/settings/use-scoped-voice-live-status'
import {
  DropdownMenuCheckboxItem,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  dropdownMenuRow
} from '@/components/ui/dropdown-menu'
import { type Translations, useI18n } from '@/i18n'
import { triggerHaptic } from '@/lib/haptics'
import { liveEngineStatus, type LiveVoiceEngine, type VoiceChatMode, type VoiceLiveStatus } from '@/lib/voice-live'
import { $activeConnectionId } from '@/store/connections'
import { $activeGatewayRoute } from '@/store/gateway'
import { notifyError } from '@/store/notifications'
import { requestRoute } from '@/store/recovery-requests'
import {
  $speakerBargeIn,
  $voiceLiveStatus,
  selectedVoiceChatMode,
  setVoiceChatMode,
  speakerBargeInAllowed
} from '@/store/voice-live'

import { useComposerScope } from './scope'

const GEMINI_KEY = 'GEMINI_LIVE_API_KEY'

interface EngineRow {
  label: string
  mode: VoiceChatMode
  /** Fallback line for the "open Voice settings" row when the backend gives no reason. */
  needsKey: string
  short: string
}

// Radio order. Chained is always offered; each live engine is offered only when
// the backend reports it (see `shownEngineRows`).
function engineRows(t: Translations): EngineRow[] {
  return [
    {
      label: t.composer.voiceEngineChained,
      mode: 'chained',
      needsKey: '',
      short: t.composer.voiceEngineChainedShort
    },
    {
      label: t.composer.voiceEngineLive,
      mode: 'gpt-live',
      needsKey: t.composer.voiceEngineLiveNeedsKey,
      short: t.composer.voiceEngineLiveShort
    },
    {
      label: t.voiceLive.engineGemini,
      mode: 'gemini-live',
      needsKey: t.voiceLive.engineGeminiNeedsKey,
      short: t.voiceLive.engineGeminiShort
    }
  ]
}

// GPT-Live stays listed even when the backend omits it, so the user sees why it
// cannot be picked; Gemini Live is hidden on a backend that predates it (an
// absent engine means "not offered", never "needs a key").
function isShown(status: VoiceLiveStatus, mode: VoiceChatMode): boolean {
  return mode !== 'gemini-live' || liveEngineStatus(status, 'gemini-live') !== null
}

interface LiveEngineRow extends EngineRow {
  mode: LiveVoiceEngine
}

const isLiveRow = (row: EngineRow): row is LiveEngineRow => row.mode !== 'chained'

function isEngineAvailable(status: VoiceLiveStatus, mode: VoiceChatMode): boolean {
  return mode === 'chained' || Boolean(liveEngineStatus(status, mode)?.available)
}

/**
 * The engine list of the composer's own session owner. A Bot tile pins its own (connection, profile)
 * and reads that backend's status; only the main composer, which has no pin, reads the shared status
 * of the active agent.
 */
function useOwnerVoiceStatus(): { owner: OwnerScope; status: null | VoiceLiveStatus } {
  const { connectionId, profile } = useComposerScope()
  const active = useStore($voiceLiveStatus)
  const activeConnectionId = useStore($activeConnectionId)
  const activeProfile = useStore($activeGatewayRoute)
  const pinned = Boolean(connectionId || profile)
  const scoped = useScopedVoiceLiveStatus({ connectionId, profile }, pinned)

  // The unpinned composer is the active agent's: name that owner so links and writes never fall back
  // to whichever agent happens to be active by the time they land.
  return pinned
    ? { owner: scoped.owner, status: scoped.status }
    : { owner: { connectionId: activeConnectionId, profile: activeProfile }, status: active }
}

// A missing Gemini key is fixed on the owner's keys page; every other reason is a Voice setting.
function settingsTargetFor(row: LiveEngineRow, status: VoiceLiveStatus, scope: OwnerScope): string {
  const owner = settingsOwnerFor(scope)
  const reason = liveEngineStatus(status, row.mode)?.reason

  return row.mode === 'gemini-live' && isMissingKeyReason(reason)
    ? apiKeysTarget(GEMINI_KEY, owner)
    : voiceSettingsTarget(owner)
}

/**
 * Which engine the next voice conversation mounts: the chained
 * speech-to-text → Hermes → speech loop, GPT-Live or Gemini Live, the last two
 * delegating to Hermes.
 *
 * Radio rows, not a toggle: the user is choosing between named things and
 * the checked row tells them which one the next press starts. Rendered inside
 * whichever menu the layout has room for (the folded voice menu, or the
 * right-click menu on the start button), so the same rows appear in both.
 * Hidden while the backend has not answered or predates the mode, so we never
 * offer a switch the gateway would refuse with 4002.
 */
export function VoiceEngineRows({ disabled }: { disabled: boolean }) {
  const { t } = useI18n()
  const c = t.composer
  const { owner, status } = useOwnerVoiceStatus()
  const bargeIn = useStore($speakerBargeIn)

  if (status === null) {
    return null
  }

  const rows = engineRows(t).filter(row => isShown(status, row.mode))
  const selected = selectedVoiceChatMode(status)
  const unavailable = rows.filter(isLiveRow).filter(row => !isEngineAvailable(status, row.mode))

  return (
    <>
      <DropdownMenuLabel>{c.voiceEngine}</DropdownMenuLabel>
      <DropdownMenuRadioGroup
        onValueChange={value => {
          const row = rows.find(candidate => candidate.mode === value)

          if (!row) {
            return
          }

          triggerHaptic('open')
          setVoiceChatMode(row.mode, owner).catch(error => notifyError(error, c.voiceEngineChangeFailed))
        }}
        value={selected}
      >
        {rows.map(row => (
          <DropdownMenuRadioItem
            className={dropdownMenuRow}
            disabled={disabled || !isEngineAvailable(status, row.mode)}
            key={row.mode}
            value={row.mode}
          >
            {row.label}
          </DropdownMenuRadioItem>
        ))}
      </DropdownMenuRadioGroup>
      {unavailable.map(row => (
        <DropdownMenuItem
          className={dropdownMenuRow}
          key={row.mode}
          onSelect={() => {
            triggerHaptic('open')
            requestRoute(settingsTargetFor(row, status, owner))
          }}
        >
          <span className="flex min-w-0 flex-col">
            <span>{t.settings.subpages.voiceConversation}</span>
            <span className="text-muted-foreground truncate text-xs">
              {liveEngineStatus(status, row.mode)?.reason ?? row.needsKey}
            </span>
          </span>
        </DropdownMenuItem>
      ))}
      {selected === 'gemini-live' ? (
        <DropdownMenuCheckboxItem
          checked={speakerBargeInAllowed(bargeIn)}
          className={dropdownMenuRow}
          onCheckedChange={allowed => {
            triggerHaptic('open')
            $speakerBargeIn.set(allowed)
          }}
          // Stay open: the user is tuning a setting, not dismissing the menu.
          onSelect={event => event.preventDefault()}
        >
          <span className="flex min-w-0 flex-col">
            <span>{t.voiceLive.speakerBargeIn}</span>
            <span className="text-muted-foreground text-xs">{t.voiceLive.speakerBargeInHint}</span>
          </span>
        </DropdownMenuCheckboxItem>
      ) : null}
    </>
  )
}

/** Short engine name for tooltips, or null until the backend has answered. */
export function useVoiceEngineName(): null | string {
  const { t } = useI18n()
  const { status } = useOwnerVoiceStatus()

  if (status === null) {
    return null
  }

  const selected = selectedVoiceChatMode(status)

  return engineRows(t).find(row => row.mode === selected)?.short ?? t.composer.voiceEngineChainedShort
}
