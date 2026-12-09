import { useStore } from '@nanostores/react'
import type { ReadableAtom } from 'nanostores'

import { AgentOrb } from '@/components/ui/agent-orb'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { Tip } from '@/components/ui/tooltip'
import type { DesktopAgentRoster, DesktopConnectionsRegistry, DesktopRosterAgent } from '@/global'
import { useI18n } from '@/i18n'
import { cn } from '@/lib/utils'
import { $botMeta, type BotMetaSnapshot } from '@/plugins/hermes-bots/data'
import { $connectionsRegistry, hasRegistryTopology } from '@/store/connection-registry-state'
import { $fleetRoster } from '@/store/fleet-roster'
import {
  $activeProfile,
  $profiles,
  $profilesByConnection,
  defaultAgentDisplayName,
  foregroundProfileSource,
  isPromotedProfileList
} from '@/store/profile'
import { $connection } from '@/store/session'
import type { ProfileInfo } from '@/types/hermes'

import { GHOST_ICON_BTN } from '../control-classes'
import type { ConversationStatus } from '../hooks/use-voice-conversation'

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

/** A bare Bot Mode rename is attributable only on a proven sole-local installation. */
function legacyTitleOwner(
  source: null | string,
  registry: DesktopConnectionsRegistry | null,
  roster: DesktopAgentRoster | null,
  metaByName: BotMetaSnapshot
): null | string {
  const sole = registry?.connections.length === 1 ? registry.connections[0] : undefined
  if (sole?.kind === 'local') {
    return sole.id
  }
  const legacyLocal =
    !hasRegistryTopology() &&
    source === 'local' &&
    !roster?.sources.some(source => source.kind !== 'local') &&
    !roster?.agents.some(agent => agent.connectionKind !== 'local') &&
    !Object.keys(metaByName).some(metaKey => metaKey.includes('::') && !metaKey.startsWith('local::'))
  return legacyLocal ? 'local' : null
}

function resolveProfileTitle(
  key: string,
  ownProfile: ProfileInfo | undefined,
  metadata: DesktopRosterAgent['profileMetadata'],
  current: boolean
): string {
  const profileName = (ownProfile?.bot_title ?? '').trim() || (ownProfile?.display_name ?? '').trim()
  // The directory-scan fallback can omit display_name. A partial response may
  // supply a name, but it cannot clear one without both naming fields.
  const hasBothNamingFields = typeof ownProfile?.bot_title === 'string' && typeof ownProfile.display_name === 'string'
  if (current && (profileName || hasBothNamingFields)) {
    return profileName || defaultAgentDisplayName(key)
  }
  return (
    (metadata?.title ?? '').trim() ||
    (metadata?.display_name ?? '').trim() ||
    profileName ||
    defaultAgentDisplayName(key)
  )
}

/** Resolve scoped Bot Mode metadata, title and display name for the same owner
 * whether or not its gateway is in the foreground. */
export function useAgentName(profile?: null | string, connectionId?: null | string): string {
  const profiles = useStore($profiles)
  const profilesByConnection = useStore($profilesByConnection)
  const activeProfile = useStore($activeProfile)
  const connection = useStore($connection)
  const registry = useStore($connectionsRegistry)
  const metaByName = useStore($botMeta)
  const roster = useStore($fleetRoster)
  const key = (profile || activeProfile || 'default').trim() || 'default'
  const source = foregroundProfileSource(connection)
  const activeConnection = source?.includes(':') ? null : source
  const owner = (connectionId ?? '').trim() || activeConnection

  // The foreground source must prove the title was local even during reconnect.
  const allowLegacyTitle =
    owner !== null && source === owner && owner === legacyTitleOwner(source, registry, roster, metaByName)
  const rename = metaTitle(metaByName, [owner ? `${owner}::${key}` : null, allowLegacyTitle ? key : null])
  if (rename) {
    return rename
  }

  // The foreground list stays with its last connection across a reconnect.
  // Only the matching owner can use it; others need their own scoped cache.
  const foreground = !owner || owner === activeConnection
  const ownProfiles = foreground ? profiles : profilesByConnection.get(owner)
  const ownProfile = ownProfiles?.find(candidate => candidate.name === key)
  const metadata = owner
    ? roster?.agents.find(agent => agent.connectionId === owner && agent.profile === key)?.profileMetadata
    : undefined
  return resolveProfileTitle(key, ownProfile, metadata, foreground && !isPromotedProfileList(profiles))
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

interface PortalVoiceStripProps {
  connectionId?: null | string
  conversation: PortalConversation
  disabled: boolean
  profile?: null | string
}

/** Talk to Hermes while it runs: avatar, spoken state, Mute, End. */
export function PortalVoiceStrip({ connectionId, conversation, disabled, profile }: PortalVoiceStripProps) {
  const { t } = useI18n()
  const c = t.composer
  const agent = useAgentName(profile, connectionId)
  const speaking = conversation.status === 'speaking'
  const label = conversation.muted ? c.hermesMuted(agent) : speaking ? c.hermesTalking(agent) : c.hermesListening(agent)

  return (
    <div
      className="portal-composer-strip portal-voice-strip"
      data-muted={conversation.muted ? '' : undefined}
      data-slot="portal-voice-strip"
      data-speaking={speaking ? '' : undefined}
    >
      <span className="portal-voice-avatar">
        <AgentOrb profile={profile || undefined} size={32} />
      </span>
      <span className="portal-voice-status" data-slot="portal-voice-status">
        {label}
      </span>
      <Tip
        delayDuration={PORTAL_TIP_DELAY}
        hoverable
        label={conversation.muted ? c.unmuteMic : c.muteMic}
        placement="control"
      >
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
