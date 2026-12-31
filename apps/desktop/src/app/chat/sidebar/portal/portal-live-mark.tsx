import { useStore } from '@nanostores/react'
import { useMemo } from 'react'

import { sessionDotLabel } from '@/app/chat/session-status-dot'
import { tileOwnerRoute } from '@/app/chat/session-tile-owner'
import { AgentOrb } from '@/components/ui/agent-orb'
import { PortalStatusGlyph } from '@/components/ui/portal-status-glyph'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import {
  chatAgentCount,
  type ChatAgentIdentity,
  type ChatTabOwnerFallback,
  resolveChatTabAgent
} from '@/lib/chat-agent-identity'
import { useStoreSelector } from '@/lib/use-session-slice'
import { cn } from '@/lib/utils'
import { $activeConnectionId } from '@/store/connections'
import { $fleetRoster } from '@/store/fleet-roster'
import { $activeGatewayProfile, $newChatProfile, $newChatRoute, $profiles } from '@/store/profile'
import { $cronSessions, $messagingSessions, $sessions, knownSessionOwner } from '@/store/session'
import {
  $sessionDotStateById,
  type CollapsedLiveSummary,
  hasLiveTurn,
  type SessionDotState,
  summarizeLiveDotStates
} from '@/store/session-dot-state'
import { $sessionTiles, type SessionTile } from '@/store/session-states'
import type { SessionInfo } from '@/types/hermes'

const EMPTY_SUMMARY: CollapsedLiveSummary = {
  dominant: null,
  needsInput: 0,
  running: 0,
  working: 0
}

function encodeSummary(summary: CollapsedLiveSummary): string {
  return summary.dominant ? `${summary.dominant}|${summary.needsInput}|${summary.working}|${summary.running}` : ''
}

function decodeSummary(encoded: string): CollapsedLiveSummary {
  if (!encoded) {
    return EMPTY_SUMMARY
  }

  const [dominant, needsInput, working, running] = encoded.split('|')

  return {
    dominant: dominant as CollapsedLiveSummary['dominant'],
    needsInput: Number(needsInput),
    running: Number(running),
    working: Number(working)
  }
}

export function useCollapsedLiveSummary(
  open: boolean,
  sessions: readonly { id: string }[]
): { summary: CollapsedLiveSummary; workingAttr: 'true' | undefined } {
  const encoded = useStoreSelector($sessionDotStateById, states =>
    open ? '' : encodeSummary(summarizeLiveDotStates(sessions, states))
  )

  const summary = useMemo(() => decodeSummary(encoded), [encoded])

  return { summary, workingAttr: summary.dominant ? 'true' : undefined }
}


interface PortalRowMarkProps {
  state: SessionDotState
  slot: 'collapsed-live-status' | 'session-status'
  /** The settled dot's resolved color (override → project); the live states paint their own. */
  color?: null | string
  className?: string
}

/** The portal sidebar's leading mark for a resolved state. All glyphs are decorative
 *  (`aria-hidden="true"`); the semantic state lives in the row's accessible name. */
export function PortalRowMark({ state, slot, color, className }: PortalRowMarkProps) {
  const markClassName = cn('portal-row-mark', className)

  // A settled row draws no dot unless the user picked a session color; the empty mark keeps
  // the title inset (HADESK-443).
  if (state === 'idle') {
    return (
      <span aria-hidden="true" className={markClassName} data-slot={slot} data-state="idle">
        {color ? (
          <span>
            <span style={{ backgroundColor: color }} />
          </span>
        ) : null}
      </span>
    )
  }

  if (state === 'draft') {
    return (
      <span aria-hidden="true" className={markClassName} data-slot={slot} data-state="draft">
        <span>
          <span />
        </span>
      </span>
    )
  }

  return (
    <span aria-hidden="true" className={markClassName} data-slot={slot} data-state={state}>
      <PortalStatusGlyph state={state} />
    </span>
  )
}

function usePortalTabDotState(storedSessionId: null | string): SessionDotState {
  return useStoreSelector($sessionDotStateById, states =>
    storedSessionId ? (states[storedSessionId] ?? 'idle') : 'idle'
  )
}

function tabFallbackOwner(input: {
  activeConnectionId: null | string
  activeGatewayProfile: string
  allRows: readonly SessionInfo[]
  newChatProfile: null | string
  newChatRoute: ChatTabOwnerFallback | null
  sessionTiles: readonly SessionTile[]
  storedSessionId: null | string
}): ChatTabOwnerFallback | null {
  const {
    activeConnectionId,
    activeGatewayProfile,
    allRows,
    newChatProfile,
    newChatRoute,
    sessionTiles,
    storedSessionId
  } = input

  if (!storedSessionId) {
    if (newChatRoute) {
      return newChatRoute
    }

    const draftProfile = newChatProfile || activeGatewayProfile

    return draftProfile ? { connectionId: activeConnectionId, profile: draftProfile } : null
  }

  const route = tileOwnerRoute(sessionTiles, allRows, storedSessionId)

  if (route) {
    return route
  }

  const known = knownSessionOwner(allRows, storedSessionId)

  if (typeof known === 'string') {
    return { connectionId: activeConnectionId, profile: known }
  }

  if (known) {
    return known
  }

  const tile = sessionTiles.find(candidate => candidate.storedSessionId === storedSessionId)

  return tile?.ownerProfile ? { connectionId: activeConnectionId, profile: tile.ownerProfile } : null
}

function usePortalTabAgent(storedSessionId: null | string): ChatAgentIdentity | null {
  const profiles = useStore($profiles)
  const roster = useStore($fleetRoster)
  const activeConnectionId = useStore($activeConnectionId)
  const sessions = useStore($sessions)
  const cronSessions = useStore($cronSessions)
  const messagingSessions = useStore($messagingSessions)
  const sessionTiles = useStore($sessionTiles)
  const newChatRoute = useStore($newChatRoute)
  const newChatProfile = useStore($newChatProfile)
  const activeGatewayProfile = useStore($activeGatewayProfile)

  const multiAgent = chatAgentCount(profiles, roster) >= 2

  return useMemo(() => {
    if (!multiAgent) {
      return null
    }

    const allRows = [...sessions, ...cronSessions, ...messagingSessions]
    const fallbackOwner = tabFallbackOwner({
      activeConnectionId,
      activeGatewayProfile,
      allRows,
      newChatProfile,
      newChatRoute,
      sessionTiles,
      storedSessionId
    })

    return resolveChatTabAgent({
      activeConnectionId,
      fallbackOwner,
      profiles,
      roster,
      sessionId: storedSessionId,
      sessions: allRows
    })
  }, [
    activeConnectionId,
    activeGatewayProfile,
    cronSessions,
    messagingSessions,
    multiAgent,
    newChatProfile,
    newChatRoute,
    profiles,
    roster,
    sessionTiles,
    sessions,
    storedSessionId
  ])
}

/** A Portal chat tab's leading mark: the same glyph a sidebar row draws while
 *  the conversation is live — running (incl. stalled, background, delegated)
 *  or waiting on the user — or finished unread. In multi-agent setups, a
 *  compact owning-agent orb rides beside it (or alone when idle); single-agent
 *  idle and draft tabs render nothing so the strip stays quiet (Figma 00 ·
 *  Global). A canonical Bot Chat's face is its lead instead (`BotChatTabLead`). */
export function PortalChatTabMark({ storedSessionId }: { storedSessionId: null | string }) {
  const state = usePortalTabDotState(storedSessionId)
  const live = hasLiveTurn(state) || state === 'unread'
  const agent = usePortalTabAgent(storedSessionId)

  if (!live && !agent) {
    return null
  }

  if (live && !agent) {
    return <PortalRowMark slot="session-status" state={state} />
  }

  return (
    <>
      {live ? <PortalRowMark slot="session-status" state={state} /> : null}
      {agent ? (
        <Tip label={agent.title}>
          <span
            aria-hidden="true"
            className="portal-chat-tab-agent"
            data-agent-profile={agent.profile}
            data-slot="portal-chat-tab-agent"
          >
            <AgentOrb connectionId={agent.connectionId} profile={agent.profile} size={14} />
          </span>
        </Tip>
      ) : null}
    </>
  )
}

/** The spoken twin of `PortalChatTabMark`: what the tab draws as decorative
 *  glyphs, it announces via `aria-describedby` (the strip supplies the node and
 *  its id — see `PaneChrome.tabDescription`). Empty while the tab is quiet. */
export function PortalChatTabStatus({ storedSessionId }: { storedSessionId: null | string }) {
  const { t } = useI18n()
  const state = usePortalTabDotState(storedSessionId)
  const status = hasLiveTurn(state) || state === 'unread' ? sessionDotLabel(state, t.sidebar.row) : null
  const agent = usePortalTabAgent(storedSessionId)

  if (agent && status) {
    return `${agent.title} · ${status}`
  }

  return status ?? agent?.title ?? null
}
