import { useStore } from '@nanostores/react'
import type { ReadableAtom } from 'nanostores'

import { AgentOrb } from '@/components/ui/agent-orb'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { cn } from '@/lib/utils'
import { $activeProfile, $profiles, defaultAgentDisplayName, profileLabel } from '@/store/profile'

import { GHOST_ICON_BTN } from '../control-classes'
import type { ConversationStatus } from '../hooks/use-voice-conversation'

import { PORTAL_TIP_DELAY } from './tip'
import type { PortalConversation } from './types'

/** Agent display name: the profile's own label when it has one, else "Hermes". */
export function useAgentName(profile?: null | string): string {
  const profiles = useStore($profiles)
  const activeProfile = useStore($activeProfile)
  const key = (profile || activeProfile || 'default').trim() || 'default'
  const match = profiles.find(candidate => candidate.name === key)

  return match ? profileLabel(match) : defaultAgentDisplayName(key)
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
  conversation: PortalConversation
  disabled: boolean
  profile?: null | string
}

/** Talk to Hermes while it runs: avatar, spoken state, Mute, End. */
export function PortalVoiceStrip({ conversation, disabled, profile }: PortalVoiceStripProps) {
  const { t } = useI18n()
  const c = t.composer
  const agent = useAgentName(profile)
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
