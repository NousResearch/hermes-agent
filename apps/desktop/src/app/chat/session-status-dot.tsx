import { useStore } from '@nanostores/react'

import { type Translations, useI18n } from '@/i18n'
import { useStoreSelector, useStoresSelector } from '@/lib/use-session-slice'
import { cn } from '@/lib/utils'
import { $sessionOwnerHintsVersion } from '@/store/session'
import { $sessionColorById, sessionColorFor } from '@/store/session-color'
import { $ownedSessionStatus, $sessionDotStateById, hasLiveTurn, type SessionDotState } from '@/store/session-dot-state'
import { $botChatScopes, $sessionTiles, sessionTileOwnerRoute } from '@/store/session-states'
import { $botChatUnreadOwners, $unreadFinishedMarkers, botChatUnreadOwner, ownerUnreadId } from '@/store/session-unread'
import type { SessionInfo } from '@/types/hermes'

// A pure lookup table: each state maps to its className, aria-label, and title.
// No priority resolution here — $sessionDotStateById already picked one.
// Label/title resolve from sidebar.row translations, keyed by name.
type DotVariant = {
  ariaLabel?: (r: Translations['sidebar']['row']) => string
  className: string
  role?: 'status'
  title?: (r: Translations['sidebar']['row']) => string
}

// Shared base for every active dot; idle is smaller and uses its own class.
const DOT_BASE = 'size-1.5 rounded-full'

// Three colors and one fill/hollow axis, none of it moving. Motion on a 6px
// circle can only say "something is happening" — which the row's arc already
// says, better — while costing a repaint per frame on every row at once. What
// the dot is for is telling states APART, and that is a job for color and fill:
// filled means producing, hollow means open but quiet. The two states this
// replaces differed by 30% opacity and were, in practice, the same dot.
const DOT_VARIANTS: Record<SessionDotState, DotVariant> = {
  // Amber — a clarify/approval is blocking the turn. The one "act now" color,
  // and the only state the user is required to do something about.
  'needs-input': {
    ariaLabel: r => r.needsInput,
    className: `${DOT_BASE} bg-ds-warning`,
    role: 'status',
    title: r => r.waitingForAnswer
  },
  // Accent — the turn is running. The row's arc carries the motion.
  working: {
    ariaLabel: r => r.sessionRunning,
    className: `${DOT_BASE} bg-(--ui-accent)`,
    role: 'status'
  },
  // Hollow accent — still authoritatively running, but nothing has arrived for
  // the watchdog window. Same color as working because it IS working; hollow
  // because nothing is coming out of it right now.
  stalled: {
    ariaLabel: r => r.sessionRunning,
    className: `${DOT_BASE} border border-(--ui-accent)`,
    role: 'status',
    title: r => r.sessionRunning
  },
  // Brand-accent dashed ring — parent turn finished while background subagents keep running.
  delegating: {
    ariaLabel: r => r.backgroundRunning,
    className: `${DOT_BASE} border border-dashed border-(--ui-accent)`,
    role: 'status',
    title: r => r.backgroundRunning
  },
  // Hollow muted — a terminal(background=true) process outlived the turn. An
  // outline reads as "still open" without claiming the model is working; a
  // filled grey dot read as finished, the opposite of what this means.
  background: {
    ariaLabel: r => r.backgroundRunning,
    className: `${DOT_BASE} border border-(--ui-text-tertiary)`,
    role: 'status',
    title: r => r.backgroundRunning
  },
  // color is theme-derived (`--ui-success`, a success green rotated toward the
  // accent) so eight finished dots can't sit in the sidebar fighting a palette
  // they don't belong to. Under a green accent it stays emerald.
  unread: {
    ariaLabel: r => r.finishedUnread,
    className: `${DOT_BASE} bg-(--ui-success)`,
    role: 'status',
    title: r => r.finishedUnread
  },
  // Hollow grey, the faintest ink the app has — nothing has ever run here. It
  // shares the outline with `background` because both mean "open, not
  // producing", and sits a shade dimmer because a draft is the one state that
  // has yet to do anything at all.
  draft: {
    ariaLabel: r => r.draftSession,
    className: `${DOT_BASE} border border-(--ui-text-quaternary)`,
    title: r => r.draftSession
  },
  // Settled: the chat's color bar when it has one, else the faintest filled
  // grey. Every session shows SOME mark — a row with nothing in the lead slot
  // reads as broken next to its neighbours, so "no color" falls back to the
  // quietest ink rather than to an invisible dot.
  idle: {
    className: 'size-1 rounded-full bg-(--ui-text-quaternary)'
  }
}

/** The dot a state paints, for surfaces that describe a status rather than
 *  render a session — the sidebar's status filter, say. Idle carries no color
 *  of its own (it inherits the project's), so callers supply one. */
export const sessionDotClassName = (state: SessionDotState): string => DOT_VARIANTS[state].className

/** What a state's mark announces — for a surface that draws its own glyph (the portal
 *  sidebar's running spinner) but must say what every other status surface says. A portal
 *  row's running states say what its status label shows instead (`rowRunningStatusText`). */
export const sessionDotLabel = (state: SessionDotState, r: Translations['sidebar']['row']): string | undefined =>
  DOT_VARIANTS[state].ariaLabel?.(r)

export interface SessionStatusDotProps {
  /** The STORED session id — the key every live-state atom (working /
   *  attention / stalled / unread / background) is keyed by, on BOTH surfaces:
   *  the sidebar row's `session.id` and a pane tile's `storedSessionId` are the
   *  same stored id (`$workingSessionIds` et al. map `storedSessionId`).
   *
   *  Null on a new chat that has yet to reach the backend — no id to key by,
   *  and no turn behind it, which is the draft state by definition. */
  storedSessionId: null | string
  /** Logical FIFO owner, even on a legacy roster without a connection marker. */
  logicalSessionId?: string
  /** Turn status for a gateway outside the active socket's live feed, or
   *  idle when that owner could not identify the chat. Unread stays in core. */
  remoteStatus?: 'idle' | 'needs-input' | 'working'
  /** A turn the chat's gateway confirmed though no event of it reaches this window; what the live feed
   *  says of the chat comes first. */
  confirmedTurn?: 'needs-input' | 'working'
  /** The chat's machine was lost since the live feed last spoke of it: only a confirmed turn counts. */
  feedLost?: boolean
  /** Hidden chats have no session-list row to restore their durable unread marker. */
  ownerMarker?: { connectionId: string; profile: string; id: string }
  botChatTab?: boolean
  /** The session row for color resolution — recents OR the project tree. Both
   *  call sites already hold it; passing it lets the mark inherit the
   *  project color even for a session older than the paginated recents page
   *  (which has no `$sessionColorById` entry). */
  session?: null | SessionInfo
  /** TUI-style tree stem for a branched session (`└─ ` / `├─ `). */
  branchStem?: string
  /** Applied to the OUTER wrapper (stem + dot) — e.g. hover-fade on the
   *  reorder handle. */
  className?: string
}

/** The one state a chat's mark shows: its live state for the owner named, else its unread mark. */
export function useSessionDotState({
  storedSessionId,
  logicalSessionId,
  botChatTab,
  confirmedTurn,
  feedLost,
  ownerMarker: rosterMarker,
  remoteStatus
}: Pick<
  SessionStatusDotProps,
  'botChatTab' | 'confirmedTurn' | 'feedLost' | 'logicalSessionId' | 'ownerMarker' | 'remoteStatus' | 'storedSessionId'
>): SessionDotState {
  const ownerMarker = useStoresSelector(
    botChatTab ? [$sessionTiles, $botChatScopes, $sessionOwnerHintsVersion, $botChatUnreadOwners] : [],
    () => {
      if (!botChatTab || !storedSessionId) {
        return rosterMarker
      }

      const route = sessionTileOwnerRoute(storedSessionId) ?? $botChatScopes.get()[storedSessionId]?.ownerRoute

      return botChatUnreadOwner(storedSessionId, route)
    }
  )

  // Selector, not a plain useStore: the map is rebuilt whenever any session's
  // status changes, but a given dot only repaints when ITS OWN state flips.
  const dotState = useStoresSelector<SessionDotState>(
    ownerMarker && !remoteStatus ? [$sessionDotStateById, $ownedSessionStatus] : [$sessionDotStateById],
    () => {
      if (!storedSessionId) {
        return 'draft'
      }

      const states = $sessionDotStateById.get()
      const ownerId = logicalSessionId ?? ownerMarker?.id ?? storedSessionId

      // active_list keys a reset chat by the FIFO owner. Older gateways
      // can report its current segment instead. Scope both reads alike.
      const scoped = $ownedSessionStatus.get()
      const read = (id: string) => {
        const state = states[id] ?? 'idle'
        if (!ownerMarker || remoteStatus) {
          return state
        }
        const claim = scoped[ownerUnreadId(id, ownerMarker.profile, ownerMarker.connectionId)]
        if (!claim) {
          return scoped[id] === undefined ? state : 'idle'
        }
        if (scoped[id] === null) {
          return claim === 'working' && state === 'stalled' ? state : claim
        }

        return state
      }
      const owner = read(ownerId)

      return owner === 'idle' && ownerId !== storedSessionId ? read(storedSessionId) : owner
    }
  )

  const marker = ownerMarker && ownerUnreadId(ownerMarker.id, ownerMarker.profile, ownerMarker.connectionId)
  const marked = useStoreSelector($unreadFinishedMarkers, markers =>
    Boolean(marker && ownerMarker && markers[ownerMarker.profile]?.includes(marker))
  )
  const live = hasLiveTurn(dotState)
  const state = remoteStatus ?? (live && !feedLost ? dotState : (confirmedTurn ?? (live ? 'idle' : dotState)))

  return marked && (state === 'idle' || state === 'draft') ? 'unread' : state
}

/**
 * SESSION STATUS DOT — the ONE primitive the sidebar row, the pane tabs, and
 * the session switcher render, so a session's status can never disagree
 * between surfaces. It resolves everything itself from the stored session id:
 * the live state (via `$sessionDotStateById`, already reduced to one mutually
 * exclusive answer) and the color (override → project, via `sessionColorFor`).
 * The color is a bar, in every state; only a state draws a dot, in its own
 * semantic color, so the two are never mistaken for each other (#171058).
 */
export function SessionStatusDot({
  session,
  branchStem,
  className,
  ...chat
}: SessionStatusDotProps) {
  // Subscribe to the shared color map for reactivity; sessionColorFor falls
  // back to the resolver for a session outside the recents page.
  useStore($sessionColorById)
  const color = sessionColorFor(session) ?? null
  const state = useSessionDotState(chat)

  return (
    <SessionStatusDotView
      branchStem={branchStem}
      className={className}
      color={color}
      state={state}
    />
  )
}

export interface SessionStatusDotViewProps extends Pick<SessionStatusDotProps, 'branchStem' | 'className'> {
  state: SessionDotState
  /** The chat's resolved color (override → project), drawn as a bar beside the state's dot. */
  color?: null | string
}

/** The dot for a state the caller already resolved — what `SessionStatusDot` paints, for a
 *  surface that holds the state itself (a portal chat row, a folded header's loudest chat). */
export function SessionStatusDotView({ state: dotState, color, branchStem, className }: SessionStatusDotViewProps) {
  const { t } = useI18n()
  const r = t.sidebar.row
  const variant = DOT_VARIANTS[dotState]

  const dot =
    dotState === 'idle' ? (
      <span aria-hidden="true" className={variant.className} />
    ) : (
      <span
        aria-label={variant.ariaLabel?.(r)}
        className={variant.className}
        role={variant.role}
        title={variant.title?.(r)}
      />
    )

  return (
    <span className={cn('flex items-center gap-0.5', className)}>
      {branchStem ? (
        <span aria-hidden className="shrink-0 font-mono text-[0.625rem] leading-none text-(--ui-text-quaternary)">
          {branchStem}
        </span>
      ) : null}
      {color ? (
        // One width in every state, so a title never moves when the status changes.
        <span className="flex w-2.5 shrink-0 items-center gap-0.5" data-slot="session-color">
          <span aria-hidden="true" className="h-2.5 w-0.5 shrink-0 rounded-full" style={{ backgroundColor: color }} />
          {dotState === 'idle' ? null : dot}
        </span>
      ) : (
        dot
      )}
    </span>
  )
}
