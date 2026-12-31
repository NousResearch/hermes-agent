import { useStore } from '@nanostores/react'
import type { ReadableAtom } from 'nanostores'

import { AgentOrb } from '@/components/ui/agent-orb'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { agentTitle } from '@/lib/chat-agent-identity'
import { isBrowserHostedDesktop } from '@/lib/platform'
import { cn } from '@/lib/utils'
import { $botMeta } from '@/plugins/hermes-bots/data'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $fleetRoster } from '@/store/fleet-roster'
import { $activeProfile, $profiles, $profilesSource } from '@/store/profile'

import { GHOST_ICON_BTN } from '../control-classes'
import type { ConversationStatus } from '../hooks/voice-conversation-status'
import { useTouchTapClick } from '../touch-text-entry'
import { VoiceSpeechFailureNotice } from '../voice-speech-failure-notice'

import { PortalMicWaveform } from './portal-mic-waveform'
import { PORTAL_TIP_DELAY } from './tip'
import type { PortalConversation } from './types'

/** The name a chat's agent shows here, by the lookup the chat's header reads (`agentTitle`). Without a
 *  connection it is the agent of the machine this window lists. */
export function useAgentName(profile?: null | string, connectionId?: null | string): string {
  const profiles = useStore($profiles)
  const profilesConnectionId = useStore($profilesSource)
  const activeProfile = useStore($activeProfile)
  const meta = useStore($botMeta)
  const roster = useStore($fleetRoster)
  const registry = useStore($connectionsRegistry)

  return agentTitle({
    browserHost: isBrowserHostedDesktop() ? window.location.host : '',
    connectionId: (connectionId ?? '').trim() || null,
    meta,
    profile: (profile || activeProfile || 'default').trim() || 'default',
    profiles,
    profilesConnectionId,
    registry,
    roster
  })
}

/**
 * The rainbow level glow. It is a SIBLING of the card (`portal-composer-shell`), flush along the
 * card's bottom edge: the card keeps `overflow: hidden` for its 12px corners, and the glow still
 * blooms out of it. Only this leaf subscribes to the meter.
 */
export function PortalVoiceGlow({
  active,
  levelStore,
  muted,
  status
}: {
  active: boolean
  levelStore: ReadableAtom<number>
  muted: boolean
  status: ConversationStatus
}) {
  const level = useStore(levelStore)
  const speaking = status === 'speaking'
  const live = active && (speaking || !muted)
  // The meter follows the INPUT, so it rests at zero while Hermes speaks. Give the glow a gentle
  // floor then (the CSS pulse carries the motion) instead of pinning it at the minimum.
  const normalized = live ? Math.min(1, Math.max(speaking ? 0.3 : 0, level)) : 0

  return (
    <span
      aria-hidden="true"
      className="portal-voice-glow"
      data-slot="portal-voice-glow"
      data-speaking={speaking ? '' : undefined}
      style={{
        ['--voice-glow-blur' as string]: `${6 + normalized * 10}px`,
        ['--voice-glow-opacity' as string]: live ? 0.08 + normalized * 0.55 : 0,
        ['--voice-glow-scale' as string]: 0.25 + normalized * 0.9
      }}
    />
  )
}

type VoiceStripCopy = Pick<
  ReturnType<typeof useI18n>['t']['composer'],
  'hermesListening' | 'hermesTalking' | 'tapToHearReply' | 'thinking' | 'transcribing'
>

/** The spoken state after the mic: the reply plays, your words are transcribed, or the agent
 *  works on its answer (the same states the classic conversation pill names). */
const VOICE_STRIP_LABEL: Record<ConversationStatus, (agent: string, c: VoiceStripCopy) => string> = {
  blocked: (_agent, c) => c.tapToHearReply,
  idle: (agent, c) => c.hermesListening(agent),
  listening: (agent, c) => c.hermesListening(agent),
  speaking: (agent, c) => c.hermesTalking(agent),
  thinking: (_agent, c) => c.thinking,
  transcribing: (_agent, c) => c.transcribing
}

function voiceStripLabel(status: ConversationStatus, agent: string, c: VoiceStripCopy): string {
  return VOICE_STRIP_LABEL[status](agent, c)
}

interface PortalVoiceStripProps {
  connectionId?: null | string
  conversation: PortalConversation
  disabled: boolean
  profile?: null | string
}

/** Talk to Hermes while it runs: avatar, spoken state, the mic's waveform, Mute, End. */
export function PortalVoiceStrip({ connectionId, conversation, disabled, profile }: PortalVoiceStripProps) {
  const { t } = useI18n()
  const c = t.composer
  const agent = useAgentName(profile, connectionId)
  const muteTap = useTouchTapClick()
  const endTap = useTouchTapClick()
  const speaking = conversation.status === 'speaking'
  // Mute is only the microphone: while Hermes works or talks, that is still what the strip says.
  const waitsForVoice = conversation.status === 'idle' || conversation.status === 'listening'
  const label = conversation.muted && waitsForVoice ? c.micMuted : voiceStripLabel(conversation.status, agent, c)

  return (
    <div
      className="portal-composer-strip portal-voice-strip"
      data-muted={conversation.muted ? '' : undefined}
      data-slot="portal-voice-strip"
      data-speaking={speaking ? '' : undefined}
    >
      <span className="portal-voice-avatar">
        <AgentOrb connectionId={connectionId} profile={profile || undefined} size={32} />
      </span>
      <span className="portal-voice-status" data-slot="portal-voice-status">
        {label}
      </span>
      <VoiceSpeechFailureNotice />
      <PortalMicWaveform levelStore={conversation.micLevelStore} muted={conversation.muted} />
      <Tip
        delayDuration={PORTAL_TIP_DELAY}
        hoverable
        label={conversation.muted ? c.unmuteMic : c.muteMic}
        placement="control"
      >
        <Button
          {...muteTap}
          aria-label={conversation.muted ? c.unmuteMic : c.muteMic}
          aria-pressed={conversation.muted}
          className={cn(GHOST_ICON_BTN, conversation.muted && 'bg-muted text-muted-foreground')}
          disabled={disabled}
          onClick={conversation.onToggleMute}
          size="icon"
          type="button"
          variant="ghost"
        >
          <Codicon name={conversation.muted ? 'mic-off' : 'mic'} size="1rem" />
        </Button>
      </Tip>
      <Tip delayDuration={PORTAL_TIP_DELAY} hoverable label={c.endConversation} placement="control">
        <Button
          {...endTap}
          aria-label={c.endConversation}
          className="portal-voice-end"
          disabled={disabled}
          onClick={conversation.onEnd}
          type="button"
          variant="ghost"
        >
          <Codicon name="close" size="0.875rem" />
          <span>{c.endShort}</span>
        </Button>
      </Tip>
    </div>
  )
}
