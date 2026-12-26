import { useStore } from '@nanostores/react'
import type { ReadableAtom } from 'nanostores'

import { AgentOrb } from '@/components/ui/agent-orb'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { Tip } from '@/components/ui/tooltip'
import type { DesktopAgentRoster } from '@/global'
import { useI18n } from '@/i18n'
import { connectionMachineName } from '@/lib/machine-label'
import { isBrowserHostedDesktop } from '@/lib/platform'
import { cn } from '@/lib/utils'
import { $botMeta, type BotMetaSnapshot } from '@/plugins/hermes-bots/data'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $activeConnectionId } from '@/store/connections'
import { $fleetRoster } from '@/store/fleet-roster'
import { $activeProfile, $profiles, defaultAgentDisplayName, profileLabel } from '@/store/profile'
import type { ProfileInfo } from '@/types/hermes'

import { GHOST_ICON_BTN } from '../control-classes'
import type { ConversationStatus } from '../hooks/use-voice-conversation'
import { VoiceSpeechFailureNotice } from '../voice-speech-failure-notice'

import { PortalMicWaveform } from './portal-mic-waveform'
import { PORTAL_TIP_DELAY } from './tip'
import type { PortalConversation } from './types'

function metaTitle(metaByName: BotMetaSnapshot, keys: Array<null | string>): string {
  for (const metaKey of keys) {
    const title = metaKey ? (metaByName[metaKey]?.title ?? '').trim() : ''

    if (title) {
      return title
    }
  }

  return ''
}

/** Another machine's agent: only its own roster row (and local rename record) can name it. */
function remoteAgentName(
  owner: string,
  key: string,
  metaByName: BotMetaSnapshot,
  roster: DesktopAgentRoster | null,
  machineName?: null | string
): string {
  const remote = roster?.agents.find(agent => agent.connectionId === owner && agent.profile === key)
  const remoteTitle = (remote?.profileMetadata?.title ?? '').trim()
  const remoteDisplay = (remote?.profileMetadata?.display_name ?? '').trim()

  return (
    metaTitle(metaByName, [`${owner}::${key}`]) ||
    remoteTitle ||
    remoteDisplay ||
    defaultAgentDisplayName(key, machineName)
  )
}

/** This machine's agent: its scoped rename record, then profile `bot_title`, then display name. */
function localAgentName(
  key: string,
  owner: null | string,
  activeConnectionId: null | string,
  profiles: readonly ProfileInfo[],
  metaByName: BotMetaSnapshot,
  machineName?: null | string
): string {
  const local = profiles.find(candidate => candidate.name === key)
  const legacyKey = activeConnectionId ? null : 'local'
  const title = metaTitle(metaByName, [
    owner ? `${owner}::${key}` : '',
    activeConnectionId ? `${activeConnectionId}::${key}` : '',
    legacyKey && (!owner || owner === legacyKey) ? `${legacyKey}::${key}` : '',
    key
  ])

  return (
    title ||
    (local?.bot_title ?? '').trim() ||
    (local ? profileLabel(local, machineName) : defaultAgentDisplayName(key, machineName))
  )
}

/** The name a chat's agent shows: the scoped connection's own Bot Mode title,
 *  then the profile's `bot_title`, then its display name — the same precedence
 *  the Sessions sidebar reads. A remote connection has no local profile row, so
 *  it takes its title/display name from the fleet roster. */
export function useAgentName(profile?: null | string, connectionId?: null | string): string {
  const profiles = useStore($profiles)
  const activeProfile = useStore($activeProfile)
  const activeConnectionId = useStore($activeConnectionId)
  const metaByName = useStore($botMeta)
  const roster = useStore($fleetRoster)
  const registry = useStore($connectionsRegistry)
  const key = (profile || activeProfile || 'default').trim() || 'default'
  const owner = (connectionId ?? '').trim() || null
  const activeConnection = activeConnectionId ?? (owner === 'local' ? 'local' : null)
  const machineName = (candidate: null | string) =>
    connectionMachineName({
      browserHost: isBrowserHostedDesktop() ? window.location.host : '',
      connectionId: candidate,
      connections: registry?.connections,
      isActiveConnection: candidate === activeConnectionId,
      sources: roster?.sources
    })

  return owner && owner !== activeConnection
    ? remoteAgentName(owner, key, metaByName, roster, machineName(owner))
    : localAgentName(key, owner, activeConnectionId, profiles, metaByName, machineName(owner ?? activeConnectionId))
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
  const live = active && !muted
  const speaking = status === 'speaking'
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
  'hermesListening' | 'hermesTalking' | 'thinking' | 'transcribing'
>

/** The spoken state after the mic: the reply plays, your words are transcribed, or the agent
 *  works on its answer (the same states the classic conversation pill names). */
const VOICE_STRIP_LABEL: Record<ConversationStatus, (agent: string, c: VoiceStripCopy) => string> = {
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
  const speaking = conversation.status === 'speaking'
  const label = conversation.muted ? c.hermesMuted(agent) : voiceStripLabel(conversation.status, agent, c)

  return (
    <div
      className="portal-composer-strip portal-voice-strip"
      data-muted={conversation.muted ? '' : undefined}
      data-screen-sharing={conversation.screenShare?.active ? '' : undefined}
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
      {conversation.screenShare && !conversation.screenShare.active && (
        <Tip delayDuration={PORTAL_TIP_DELAY} hoverable label={c.screenShareHint} placement="control">
          <Button
            aria-label={c.shareScreenWithGemini}
            className="portal-screen-share-start"
            disabled={disabled || !conversation.screenShare.available}
            onClick={conversation.screenShare.onStart}
            size="sm"
            type="button"
            variant="ghost"
          >
            <Codicon name="device-desktop" size="0.875rem" />
            <span>{c.shareScreenWithGemini}</span>
          </Button>
        </Tip>
      )}
      <PortalMicWaveform levelStore={conversation.micLevelStore} muted={conversation.muted} />
      <Tip delayDuration={PORTAL_TIP_DELAY} hoverable label={conversation.muted ? c.unmuteMic : c.muteMic} placement="control">
        <Button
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
      {conversation.screenShare?.active && (
        <div className="portal-screen-share" data-slot="gemini-screen-share-status" role="status">
          <Codicon name="device-desktop" size="0.875rem" />
          <span className="portal-screen-share-status">{c.sharingScreenWithGemini}</span>
          <span className="portal-screen-share-disclosure">{c.geminiScreenDisclosure}</span>
          <Button
            aria-label={c.stopSharing}
            className="portal-screen-share-stop"
            onClick={conversation.screenShare.onStop}
            size="sm"
            type="button"
            variant="secondary"
          >
            <Codicon name="circle-slash" size="0.875rem" />
            <span>{c.stopSharing}</span>
          </Button>
        </div>
      )}
      <Tip delayDuration={PORTAL_TIP_DELAY} hoverable label={c.endConversation} placement="control">
        <Button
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
