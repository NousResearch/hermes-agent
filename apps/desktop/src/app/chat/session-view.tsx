import { atom, computed, type ReadableAtom } from 'nanostores'
import { createContext, type ReactNode, useContext, useMemo } from 'react'

import type { ClientSessionState } from '@/app/types'
import type { ChatMessage } from '@/lib/chat-messages'
import { $projectTree } from '@/store/project-tree'
import {
  $activeSessionId,
  $awaitingResponse,
  $busy,
  $currentCwd,
  $currentFastMode,
  $currentModel,
  $currentProvider,
  $currentReasoningEffort,
  $currentReasoningEffortWire,
  $currentServiceTier,
  $messages,
  $selectedStoredSessionId,
  $sessions,
  $turnStartedAt,
  $workspaceCwdOwner
} from '@/store/session'
import { $sessionStates, $sessionTiles, storedSessionCwd } from '@/store/session-states'

import { lastVisibleMessageIsUser } from './thread-loading'

/**
 * SESSION VIEW — the store surface a ChatView renders from. Every session,
 * including the one in the workspace pane, renders from ITS OWN slice of
 * `$sessionStates`. The workspace pane is just the first tab: a session
 * surface with no privileged state of its own.
 *
 * That symmetry is load-bearing. The pane used to render off the global
 * `$messages`/`$busy` atoms — a mirror of whichever session was active — so
 * with two turns in flight (⌘T tabs made that routine), navigating away from
 * a still-streaming session left it painting into the surface now showing a
 * different conversation. Reading the per-session slice makes that
 * structurally impossible rather than merely guarded.
 *
 * The global atoms stay the DRAFT surface: a new chat has no runtime id, and
 * therefore no slice, until its first turn creates one.
 *
 * Everything is atoms (not values) so subscription granularity survives:
 * ChatView subscribes only to the coarse edges; `$messages` stays boundary-
 * only exactly like the primary view's perf contract.
 */
export interface SessionView {
  kind: 'primary' | 'tile'
  $runtimeId: ReadableAtom<string | null>
  $storedId: ReadableAtom<string | null>
  /** The stored id of the chat whose messages this surface is painting, null while it has none yet.
   *  It trails `$storedId` across a switch: the selection moves first, the transcript after, and
   *  anything a message registers in that gap belongs to the chat that wrote it. */
  $transcriptStoredId: ReadableAtom<string | null>
  $messages: ReadableAtom<ChatMessage[]>
  $busy: ReadableAtom<boolean>
  $awaitingResponse: ReadableAtom<boolean>
  $messagesEmpty: ReadableAtom<boolean>
  $lastVisibleIsUser: ReadableAtom<boolean>
  /** Epoch ms this surface's current turn began, null when idle. Per-surface
   *  for the same reason $busy is: a tile's activity timer must count its own
   *  turn, not whichever session the global mirror last reflected. */
  $turnStartedAt: ReadableAtom<number | null>
  $cwd: ReadableAtom<string>
  $model: ReadableAtom<string>
  $provider: ReadableAtom<string>
  $fast: ReadableAtom<boolean>
  $serviceTier?: ReadableAtom<string>
  $reasoningEffort: ReadableAtom<string>
  /** The session's effort is not known yet (a resume in flight, or its agent
   *  still building), so an empty `$reasoningEffort` must not render as the
   *  profile default — that paints a level about to be replaced (#79807). */
  $reasoningEffortPending: ReadableAtom<boolean>
  /** Gateway-reported level the route sends for `$reasoningEffort` ('' = unknown). */
  $reasoningEffortWire: ReadableAtom<string>
}

/** The active session's own slice, or `undefined` while it's a draft. */
const $primaryState = computed([$activeSessionId, $sessionStates], (runtimeId, states) =>
  runtimeId ? states[runtimeId] : undefined
)

/**
 * Read one field from the active session's slice, falling back to the global
 * draft atom while no runtime exists yet. Once a session HAS a slice, that
 * slice is authoritative — a background session publishing its own state can
 * never reach this view.
 */
function primaryField<T>(select: (state: ClientSessionState) => T, $draft: ReadableAtom<T>): ReadableAtom<T> {
  const $field: ReadableAtom<T> = computed([$primaryState, $draft], (state, draft: T) =>
    state ? select(state) : draft
  )

  return $field
}

const $primaryMessages = primaryField<ChatMessage[]>(state => state.messages, $messages)

/**
 * Turn-busy for the workspace pane. A selected stored session that has no
 * slice yet (cold resume) must stay idle — the global `$busy` atom is a
 * leftover from whichever session last published, and inheriting it is how
 * focusing B while A runs marked B busy. The draft atom is only for a true
 * new chat (no stored id) so the first-send optimistic lock still paints.
 */
const $primaryBusy = computed([$primaryState, $busy, $selectedStoredSessionId], (state, draftBusy, selected) =>
  state ? state.busy : selected ? false : draftBusy
)

/** Whether a slice's effort is still unknown: marked pending by the resume and
 *  cleared by the first runtime report of `reasoning_effort` (even ''). */
export const reasoningEffortPending = (state: ClientSessionState): boolean =>
  Boolean(state.reasoningEffortPending) && !state.reasoningEffort

/**
 * Same reasoning as busy: a selected stored session with no slice yet is a
 * cold resume in flight, whose effort the backend has not reported. The
 * draft's '' there would render as the profile default. A true new chat (no
 * stored id) is the composer's own pick and is never pending.
 */
const $primaryReasoningEffortPending = computed([$primaryState, $selectedStoredSessionId], (state, selected) =>
  state ? reasoningEffortPending(state) : Boolean(selected)
)

export const PRIMARY_SESSION_VIEW: SessionView = {
  kind: 'primary',
  $awaitingResponse: primaryField<boolean>(state => state.awaitingResponse, $awaitingResponse),
  $busy: $primaryBusy,
  $cwd: primaryField<string>(state => state.cwd, $currentCwd),
  $fast: primaryField<boolean>(state => state.fast, $currentFastMode),
  $serviceTier: primaryField<string>(state => state.serviceTier, $currentServiceTier),
  $lastVisibleIsUser: computed($primaryMessages, lastVisibleMessageIsUser),
  $messages: $primaryMessages,
  $messagesEmpty: computed($primaryMessages, messages => messages.length === 0),
  $model: primaryField<string>(state => state.model, $currentModel),
  $provider: primaryField<string>(state => state.provider, $currentProvider),
  $reasoningEffort: primaryField<string>(state => state.reasoningEffort, $currentReasoningEffort),
  $reasoningEffortPending: $primaryReasoningEffortPending,
  $reasoningEffortWire: primaryField<string>(state => state.reasoningEffortWire ?? '', $currentReasoningEffortWire),
  $runtimeId: $activeSessionId,
  $storedId: $selectedStoredSessionId,
  $transcriptStoredId: computed($primaryState, state => state?.storedSessionId ?? null),
  $turnStartedAt: primaryField<number | null>(state => state.turnStartedAt, $turnStartedAt)
}

const SessionViewContext = createContext<SessionView>(PRIMARY_SESSION_VIEW)

export const SessionViewProvider = SessionViewContext.Provider

export const useSessionView = (): SessionView => useContext(SessionViewContext)

const NO_MESSAGES: ChatMessage[] = []

/** The runtime driving `storedSessionId`: its open tile's, else a slice bound to it, else the
 *  primary's when it is the selected chat; null while none has one. */
function storedSessionRuntimeId(
  storedSessionId: string,
  tiles: readonly { runtimeId?: null | string; storedSessionId: string }[],
  states: Record<string, ClientSessionState>,
  selected: null | string,
  active: null | string
): null | string {
  const tile = tiles.find(t => t.storedSessionId === storedSessionId)?.runtimeId

  if (tile) {
    return tile
  }

  const bound = Object.keys(states).find(id => states[id]?.storedSessionId === storedSessionId)

  return bound ?? (selected === storedSessionId ? active : null)
}

/** A view of one stored chat for surfaces rendered OUTSIDE its tile (a preview tab it owns, the
 *  Chat Items pane): its own runtime and workspace folder, never the primary chat's or the
 *  focused one's. Read-only consumers (links, files) are what mount under it. */
export function buildStoredSessionView(storedSessionId: string): SessionView {
  const $runtimeId = computed(
    [$sessionTiles, $sessionStates, $selectedStoredSessionId, $activeSessionId],
    (tiles, states, selected, active) => storedSessionRuntimeId(storedSessionId, tiles, states, selected, active)
  )

  const $state = computed([$runtimeId, $sessionStates], (runtimeId, states) =>
    runtimeId ? states[runtimeId] : undefined
  )

  const $messages = computed($state, state => state?.messages ?? NO_MESSAGES)

  return {
    kind: 'tile',
    $awaitingResponse: computed($state, state => Boolean(state?.awaitingResponse)),
    $busy: computed($state, state => Boolean(state?.busy)),
    // Live slice first; the primary's confirmed folder when this chat owns it; else its row's.
    $cwd: computed(
      [$state, $currentCwd, $workspaceCwdOwner, $sessions, $projectTree],
      (state, currentCwd, cwdOwner) =>
        storedSessionCwd(storedSessionId, state?.cwd || (cwdOwner === storedSessionId ? currentCwd : undefined))
    ),
    $fast: computed($state, state => Boolean(state?.fast)),
    $serviceTier: computed($state, state => state?.serviceTier ?? ''),
    $lastVisibleIsUser: computed($messages, lastVisibleMessageIsUser),
    $messages,
    $messagesEmpty: computed($messages, messages => messages.length === 0),
    $model: computed($state, state => state?.model ?? ''),
    $provider: computed($state, state => state?.provider ?? ''),
    $reasoningEffort: computed($state, state => state?.reasoningEffort ?? ''),
    $reasoningEffortPending: computed($state, state => (state ? reasoningEffortPending(state) : true)),
    $reasoningEffortWire: computed($state, state => state?.reasoningEffortWire ?? ''),
    $runtimeId,
    $storedId: atom(storedSessionId),
    $transcriptStoredId: atom(storedSessionId),
    $turnStartedAt: computed($state, state => state?.turnStartedAt ?? null)
  }
}

/** Renders `children` as `storedSessionId`'s surface; with no owner it keeps the inherited view. */
export function StoredSessionViewProvider({
  children,
  storedSessionId
}: {
  children: ReactNode
  storedSessionId?: null | string
}) {
  const view = useMemo(() => (storedSessionId ? buildStoredSessionView(storedSessionId) : null), [storedSessionId])

  return view ? <SessionViewProvider value={view}>{children}</SessionViewProvider> : <>{children}</>
}
