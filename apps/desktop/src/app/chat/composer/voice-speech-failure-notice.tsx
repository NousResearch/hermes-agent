import { useStore } from '@nanostores/react'
import { useNavigate } from 'react-router'

import { agentSettingsFullHref } from '@/app/agent-settings/settings-routes'
import { Button } from '@/components/ui/button'
import { useI18n } from '@/i18n'
import { cn } from '@/lib/utils'
import { $activeConnectionId } from '@/store/connections'
import { $activeGatewayProfile } from '@/store/profile'
import { $voiceSpeechFailure } from '@/store/voice-speech-failure'

/** Inline "can't speak replies" line for the voice pill/strip: a failed TTS rung
 *  keeps the reply as text, and this says why (a rejected key, no voice set up at
 *  all); the no-voice case carries its one-step fix, the agent's Voice settings. */
export function VoiceSpeechFailureNotice({ className }: { className?: string }) {
  const { t } = useI18n()
  const copy = t.notifications.voice
  const failure = useStore($voiceSpeechFailure)

  if (!failure) {
    return null
  }

  if (failure.reason === 'unavailable') {
    return <SpeechUnavailableNotice className={className} message={copy.speechUnavailable} />
  }

  const provider = failure.provider ?? copy.speechProviderUnknown
  const message = failure.reason === 'key' ? copy.speechKeyRejected(provider) : copy.speechFailed(provider)

  return (
    <span
      className={cn('min-w-0 truncate text-xs text-destructive', className)}
      data-slot="voice-speech-failure"
      role="alert"
      title={`${message}\n${failure.detail}`}
    >
      {message}
    </span>
  )
}

function SpeechUnavailableNotice({ className, message }: { className?: string; message: string }) {
  const { t } = useI18n()
  const connectionId = useStore($activeConnectionId)
  const profile = useStore($activeGatewayProfile)
  const navigate = useNavigate()

  const openVoiceSettings = () =>
    void navigate(agentSettingsFullHref({ connectionId, profile: (profile || 'default').trim() || 'default' }, 'voice'))

  return (
    <span className={cn('flex min-w-0 items-center gap-1', className)} data-slot="voice-speech-failure">
      <span className="min-w-0 truncate text-xs text-destructive" role="alert">
        {message}
      </span>
      <Button
        className="shrink-0"
        data-slot="voice-speech-failure-settings"
        onClick={openVoiceSettings}
        size="xs"
        type="button"
        variant="link"
      >
        {t.composer.voiceSettings}
      </Button>
    </span>
  )
}
