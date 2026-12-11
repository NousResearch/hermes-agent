import { useNavigate } from 'react-router'

import { Button } from '@/components/ui/button'
import type { ProfileScope } from '@/hermes'
import { useI18n } from '@/i18n'
import { cn } from '@/lib/utils'
import { liveEngineStatus } from '@/lib/voice-live'

import { apiKeysTarget, isMissingKeyReason, settingsOwnerFor } from './helpers'
import type { SettingsOwner } from './profile-scope'
import { useScopedVoiceLiveStatus } from './use-scoped-voice-live-status'

const NOTE_CLASS = 'text-[length:var(--conversation-caption-font-size)] text-(--ui-text-tertiary)'

interface VoiceLiveKeyStatusProps {
  /** The pinned agent page this editor belongs to; the Add key link keeps its agent and machine. */
  owner?: SettingsOwner
  /** The scope the editor reads and writes; the same one its mode picker was filtered by. */
  scope: ProfileScope | undefined
}

/** Whether Gemini Live can start for the agent being edited, and where to add its key when it cannot,
 *  so Gemini Live is usable without an OpenAI key. */
export function VoiceLiveKeyStatus({ owner, scope }: VoiceLiveKeyStatusProps) {
  const { t } = useI18n()
  const navigate = useNavigate()
  const { owner: effectiveOwner, status } = useScopedVoiceLiveStatus(scope)
  const copy = t.voiceLive

  if (!status) {
    return null
  }

  const engine = liveEngineStatus(status, 'gemini-live')

  if (!engine) {
    return <p className={cn('px-1', NOTE_CLASS)}>{copy.geminiEngineUnsupported}</p>
  }

  if (engine.available) {
    return <p className={cn('px-1', NOTE_CLASS)}>{copy.geminiKeyReady}</p>
  }

  if (!isMissingKeyReason(engine.reason)) {
    return <p className={cn('px-1', NOTE_CLASS)}>{engine.reason}</p>
  }

  return (
    <div className="flex flex-wrap items-center gap-2 px-1">
      <p className={NOTE_CLASS}>{copy.geminiKeyMissing}</p>
      <Button onClick={() => void navigate(apiKeysTarget('GEMINI_LIVE_API_KEY', owner ?? settingsOwnerFor(effectiveOwner)))} size="sm" variant="text">
        {copy.addGeminiKey}
      </Button>
    </div>
  )
}
