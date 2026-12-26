import { useStore } from '@nanostores/react'
import { useEffect, useState } from 'react'

import { getComputerUseStatus } from '@/api/toolsets'
import { resumeLiveCopilot, stopLiveCopilot } from '@/app/chat/composer/hooks/use-copilot-emergency-stop'
import { Button } from '@/components/ui/button'
import { ReactiveOrb } from '@/components/ui/reactive-orb'
import { Switch } from '@/components/ui/switch'
import { useI18n } from '@/i18n'
import {
  computerUseActingFromMessages,
  COPILOT_ORB_STATE_LABEL,
  deriveCopilotOrbState
} from '@/lib/copilot-orb-state'
import { requestVoiceConversationStart } from '@/store/composer'
import {
  $copilotVoice,
  $liveCopilotEnabled,
  $liveCopilotPaused,
  requestCopilotHalt,
  setLiveCopilotEnabled
} from '@/store/live-copilot'
import { $messages } from '@/store/session'
import { $toolProgress } from '@/store/tool-progress'
import { $voicePlayback } from '@/store/voice-playback'

export function useCopilotOrbState() {
  const enabled = useStore($liveCopilotEnabled)
  const paused = useStore($liveCopilotPaused)
  const voice = useStore($copilotVoice)
  const playback = useStore($voicePlayback)
  const messages = useStore($messages)
  const progress = useStore($toolProgress)
  const acting =
    computerUseActingFromMessages(messages) ||
    (Object.keys(progress).length > 0 && computerUseActingFromMessages(messages))

  return deriveCopilotOrbState({
    computerUseActing: acting,
    liveCopilotEnabled: enabled,
    paused,
    playbackSpeaking: playback.status === 'speaking',
    voiceActive: voice.active,
    voiceStatus: voice.status
  })
}

export function OverviewLiveCopilot() {
  const { t } = useI18n()
  const copy = t.composer
  const enabled = useStore($liveCopilotEnabled)
  const paused = useStore($liveCopilotPaused)
  const orbState = useCopilotOrbState()
  const [computerUseReady, setComputerUseReady] = useState<boolean | null>(null)

  useEffect(() => {
    let cancelled = false

    try {
      void getComputerUseStatus()
        .then(status => {
          if (!cancelled) {
            setComputerUseReady(status.ready === true)
          }
        })
        .catch(() => {
          if (!cancelled) {
            setComputerUseReady(null)
          }
        })
    } catch {
      setComputerUseReady(null)
    }

    return () => {
      cancelled = true
    }
  }, [])

  const toggle = (on: boolean) => {
    setLiveCopilotEnabled(on)

    if (on) {
      requestVoiceConversationStart()
    }
  }

  const showLiveChrome = enabled || orbState === 'acting' || paused

  return (
    <section className="portal-overview-section portal-overview-live-copilot" data-section="live-copilot">
      <div className="portal-overview-live-copilot-row">
        <div className="portal-overview-live-copilot-copy">
          <h3 className="portal-overview-section-label">{copy.liveCopilot}</h3>
          <p className="portal-overview-live-copilot-hint">
            {computerUseReady === false ? copy.liveCopilotComputerUseUnavailable : copy.liveCopilotHint}
          </p>
        </div>
        <Switch
          aria-label={copy.liveCopilot}
          checked={enabled}
          onCheckedChange={toggle}
          size="xs"
        />
      </div>

      {showLiveChrome && (
        <>
          <div className="portal-overview-live-copilot-orb">
            <ReactiveOrb size={72} state={orbState} />
          </div>
          <p aria-live="polite" className="portal-overview-live-copilot-pill" data-state={orbState}>
            {orbState === 'paused' ? copy.liveCopilotPaused : COPILOT_ORB_STATE_LABEL[orbState]}
          </p>
          {paused && (
            <div className="portal-overview-live-copilot-actions">
              <Button onClick={() => resumeLiveCopilot()} size="sm" type="button" variant="secondary">
                {copy.liveCopilotResume}
              </Button>
              <Button
                onClick={() => stopLiveCopilot(() => requestCopilotHalt())}
                size="sm"
                type="button"
                variant="outline"
              >
                {copy.liveCopilotStop}
              </Button>
            </div>
          )}
        </>
      )}
    </section>
  )
}
