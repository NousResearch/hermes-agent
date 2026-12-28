import { computed, type ReadableAtom } from 'nanostores'
import { createContext, useContext } from 'react'

import type { ClientSessionState } from '@/app/types'
import type { ChatMessage } from '@/lib/chat-messages'
import { $projectTree } from '@/store/project-tree'
import {
  $activeSessionId,
  $awaitingResponse,
  $busy,
  $cronSessions,
  $currentCwd,
  $currentFastMode,
  $currentModel,
  $currentProvider,
  $currentReasoningEffort,
  $currentReasoningEffortWire,
  $currentServiceTier,
  $messages,
  $messagingSessions,
  $selectedStoredSessionId,
  $sessions,
  $turnStartedAt,
  $unlistedSessionOwnerRows
} from '@/store/session'
import { $sessionStates, storedSessionCwd } from '@/store/session-states'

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

/**
 * A chat's folder: its live state's, else its saved row's. A chat outside any project, a routine's
 * run or a messaging chat can be live without a folder while its row names one (#173776).
 * *$draft* is the folder of a surface that has no chat yet.
 */
export function chatCwd(
  $state: ReadableAtom<ClientSessionState | undefined>,
  $storedId: ReadableAtom<string | null>,
  $draft?: ReadableAtom<string>
): ReadableAtom<string> {
  return computed(
    // The row lists are what storedSessionCwd searches: named here so a row that lands later counts.
    [
      $state,
      $storedId,
      $draft ?? $storedId,
      $sessions,
      $cronSessions,
      $messagingSessions,
      $unlistedSessionOwnerRows,
      $projectTree
    ],
    (state, storedId, draft) => {
      if (!state && $draft) {
        return draft ?? ''
      }

      const id = state?.storedSessionId ?? storedId

      return id ? storedSessionCwd(id, state?.cwd) : (state?.cwd ?? '')
    }
  )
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
  $cwd: chatCwd($primaryState, $selectedStoredSessionId, $currentCwd),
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
