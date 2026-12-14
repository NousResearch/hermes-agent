import { useStore } from '@nanostores/react'
import { useCallback, useMemo } from 'react'

import { type ChatItems, useChatItems } from '@/app/chat/items/use-chat-items'
import { type ChatOwner, useChatOwner } from '@/app/chat/use-chat-owner'
import {
  OVERVIEW_STATUS_PRIORITY,
  type OverviewStatus,
  useDebouncedOverviewStatus
} from '@/app/redesign/overview-status'
import { type CompactConversationAction, useCompactConversation } from '@/app/shell/hooks/use-compact-conversation'
import { invalidateContextBreakdown, useContextBreakdown } from '@/app/shell/hooks/use-context-breakdown'
import type { ChatMessage } from '@/lib/chat-messages/types'
import {
  computeContextLedger,
  type ContextLedgerSummary,
  extractSessionMaterials,
  type SessionMaterialsSummary
} from '@/lib/session-materials'
import type { TodoItem } from '@/lib/todos'
import { useSessionSlice, useStoreSelector, useStoresSelector } from '@/lib/use-session-slice'
import { requestGatewayForActiveRoute } from '@/store/active-route-request'
import { $clarifyRequests } from '@/store/clarify'
import { $backgroundStatusBySession, type ComposerStatusItem } from '@/store/composer-status'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $fleetRoster } from '@/store/fleet-roster'
import { $activeGatewayProfile } from '@/store/profile'
import { $approvalRequests, $secretRequests, $sudoRequests } from '@/store/prompts'
import {
  $busy,
  $connection,
  $currentBranch,
  $currentCwd,
  $currentFastMode,
  $currentModel,
  $currentProvider,
  $currentReasoningEffort,
  $currentUsage,
  $gatewayState,
  $messages,
  $selectedStoredSessionId,
  $sessionOwnerHintsVersion,
  $sessions,
  $yoloActive
} from '@/store/session'
import { $delegatingSessionIds, $sessionDotStateById } from '@/store/session-dot-state'
import { $focusedStoredSessionId } from '@/store/session-focus'
import {
  $focusedRuntimeId,
  $focusedWorkspaceCwd,
  $sessionStates,
  $sessionTiles,
  isSessionRemote,
  requestForOwnedSession
} from '@/store/session-states'
import { $sessionSubagentSummaryById, type SubagentPopoverTask } from '@/store/session-subagent-summary'
import { $subagentsBySession } from '@/store/subagents'
import { $retainedTodosBySession, $todosBySession } from '@/store/todos'
import { $toolProgress } from '@/store/tool-progress'
import type { ContextBreakdown, UsageStats } from '@/types/hermes'

type SessionState = ReturnType<typeof $sessionStates.get>[string]

export interface NeedsItem {
  key: string
  label: string
}

export interface SessionEnvironment {
  branch: string
  cwd: string
  effort: string
  fast: boolean
  model: string
  provider: string
  remote: boolean
  yolo: boolean
}

/** A live subagent row: the reconciled roster task plus the event feed's current tool, when known. */
export type SessionStatusSubagent = SubagentPopoverTask & { currentTool?: string }

export interface SessionStatusData {
  activeWork: {
    background: ComposerStatusItem[]
    needs: NeedsItem[]
    subagents: SessionStatusSubagent[]
    todos: TodoItem[]
  }
  breakdown: ContextBreakdown | null
  busy: boolean
  compact: CompactConversationAction
  env: SessionEnvironment
  focusedId: null | string
  items: ChatItems
  ledger: ContextLedgerSummary
  loading: boolean
  materials: SessionMaterialsSummary
  owner: ChatOwner
  refreshBreakdown: () => void
  runtimeId: null | string
  status: OverviewStatus
  usage: UsageStats | null
}

const NO_MESSAGES: ChatMessage[] = []
const NO_TODOS: TodoItem[] = []
const NO_SUBAGENTS: SessionStatusSubagent[] = []

// Statuses a transcript can be in; kept so the priority list is referenced in one place.
void OVERVIEW_STATUS_PRIORITY

function useNeeds(runtimeId: null | string, focusedId: null | string): NeedsItem[] {
  const approvals = useStore($approvalRequests)
  const clarify = useStore($clarifyRequests)
  const sudo = useStore($sudoRequests)
  const secret = useStore($secretRequests)

  return useMemo(() => {
    const keys = [...new Set([runtimeId, focusedId, ''].filter((key): key is string => key !== null))]
    const items: NeedsItem[] = []
    const seen = new Set<string>()

    const add = (key: string, label: string) => {
      if (!seen.has(key)) {
        seen.add(key)
        items.push({ key, label })
      }
    }

    for (const key of keys) {
      const approval = approvals[key]

      if (approval) {
        const target = approval.target as { host?: unknown; path?: unknown } | undefined

        const label =
          (typeof target?.path === 'string' && target.path) ||
          (typeof target?.host === 'string' && target.host) ||
          approval.description?.trim() ||
          approval.command?.trim() ||
          approval.risk?.trim() ||
          'Approval needed'

        add(`approval:${approval.requestId ?? key}`, label)
      }

      const question = clarify[key]

      if (question) {
        add(`clarify:${question.requestId}`, question.questions[0]?.question || 'A question needs your answer')
      }

      const password = sudo[key]

      if (password) {
        add(
          `sudo:${password.requestId}`,
          password.description?.trim() || password.command?.trim() || 'Administrator password'
        )
      }

      const credential = secret[key]

      if (credential) {
        add(`secret:${credential.requestId}`, credential.prompt?.trim() || credential.envVar)
      }
    }

    return items
  }, [approvals, clarify, focusedId, runtimeId, secret, sudo])
}

function resolveState(states: Record<string, SessionState>, runtimeId: null | string, focusedId: null | string) {
  if (runtimeId && states[runtimeId]) {
    return states[runtimeId]
  }

  return focusedId ? Object.values(states).find(candidate => candidate.storedSessionId === focusedId) : undefined
}

function useLiveStatus(owner: ChatOwner, runtimeId: null | string, focusedId: null | string, needsInput: boolean) {
  const gatewayOpen = useStoreSelector($gatewayState, state => state === 'open')

  const reachable = useStoreSelector($fleetRoster, roster => {
    const target = owner.connectionId ?? roster?.primaryConnectionId
    const source = target ? roster?.sources.find(candidate => candidate.connectionId === target) : undefined

    return source ? source.reachable : true
  })

  // Three primitive selectors: an object-literal selector is a fresh snapshot every read, which
  // useSyncExternalStore treats as a perpetual change (infinite render).
  const stateNeedsInput = useStoreSelector($sessionStates, states =>
    Boolean(resolveState(states, runtimeId, focusedId)?.needsInput)
  )

  const stateBusy = useStoreSelector($sessionStates, states => {
    const found = resolveState(states, runtimeId, focusedId)

    return Boolean(found && (found.busy || found.awaitingResponse || found.turnLive) && !found.needsInput)
  })

  const stateSawPayload = useStoreSelector($sessionStates, states =>
    Boolean(resolveState(states, runtimeId, focusedId)?.sawAssistantPayload)
  )

  const dot = useStoreSelector(
    $sessionDotStateById,
    dots => (focusedId && dots[focusedId]) || (runtimeId && dots[runtimeId]) || undefined
  )

  const hasTool = useStoreSelector($toolProgress, progress =>
    Boolean(runtimeId && Object.keys(progress).some(key => key.startsWith(`${runtimeId}\u0000`)))
  )

  const background = useStoreSelector(
    $delegatingSessionIds,
    ids => dot === 'background' || dot === 'delegating' || [focusedId, runtimeId].some(id => !!id && ids.includes(id))
  )

  const stalled = dot === 'stalled'
  const needs = needsInput || dot === 'needs-input' || stateNeedsInput
  const acting = stateBusy && (stateSawPayload || hasTool)
  const idle = !needs && !stalled && !background
  const working = idle && (acting || (dot === 'working' && !stateBusy))
  const thinking = idle && !working && (stateBusy || dot === 'working')

  return useDebouncedOverviewStatus({
    background,
    needsInput: needs,
    reachable: gatewayOpen && reachable,
    stalled,
    thinking,
    working
  })
}

function buildSecondaryEnv(
  state: ReturnType<typeof resolveState>,
  focusedCwd: null | string,
  rowModel: null | string | undefined,
  remote: boolean
): SessionEnvironment {
  return {
    branch: state?.branch ?? '',
    cwd: state?.cwd || focusedCwd || '',
    effort: state?.reasoningEffort ?? '',
    fast: Boolean(state?.fast),
    model: state?.model || rowModel || '',
    provider: state?.provider ?? '',
    remote,
    yolo: Boolean(state?.yolo)
  }
}

function mergeReconciledSubagents(
  tasks: readonly SessionStatusSubagent[] | undefined,
  rawSubagents: readonly { currentTool?: string; id: string }[]
): SessionStatusSubagent[] {
  if (!tasks?.length) {
    return NO_SUBAGENTS
  }

  const tools = new Map(rawSubagents.map(item => [item.id, item.currentTool]))

  return tasks.map(task => {
    const currentTool = tools.get(task.id)

    return currentTool && (task.status === 'running' || task.status === 'queued')
      ? { ...task, currentTool }
      : { ...task }
  })
}

/** Everything the status & materials pane shows, for the focused chat only. */
export function useSessionStatusData(): SessionStatusData {
  const focusedId = useStore($focusedStoredSessionId)
  const runtimeId = useStore($focusedRuntimeId)
  const ambientProfile = useStore($activeGatewayProfile)
  const owner = useChatOwner(focusedId)
  const profile = owner.profile ?? ambientProfile
  const selectedStoredId = useStore($selectedStoredSessionId)
  const state = useStoreSelector($sessionStates, states => resolveState(states, runtimeId, focusedId))
  const primaryMessages = useStore($messages)
  const primaryBusy = useStore($busy)
  const primaryUsage = useStore($currentUsage)
  const primaryModel = useStore($currentModel)
  const primaryProvider = useStore($currentProvider)
  const primaryEffort = useStore($currentReasoningEffort)
  const primaryFast = useStore($currentFastMode)
  const primaryYolo = useStore($yoloActive)
  const primaryBranch = useStore($currentBranch)
  const primaryCwd = useStore($currentCwd)
  const focusedCwd = useStore($focusedWorkspaceCwd)

  // The chat on the primary surface (a fresh draft included) reads the primary stores even while
  // cold. A secondary tile reads only its own slice, bound or not — never the primary's.
  const primary = !focusedId || focusedId === selectedStoredId

  const remote = useStoresSelector(
    [$connection, $connectionsRegistry, $sessionTiles, $sessions, $sessionStates, $sessionOwnerHintsVersion],
    () => isSessionRemote(focusedId)
  )

  const busy = primary ? primaryBusy : Boolean(state?.busy)
  const usage: UsageStats | null = primary ? primaryUsage : (state?.usage ?? null)
  const messages = primary ? primaryMessages : (state?.messages ?? NO_MESSAGES)

  const env: SessionEnvironment = primary
    ? {
        branch: primaryBranch ?? '',
        cwd: primaryCwd ?? '',
        effort: primaryEffort ?? '',
        fast: primaryFast,
        model: primaryModel ?? '',
        provider: primaryProvider ?? '',
        remote,
        yolo: primaryYolo
      }
    : buildSecondaryEnv(state, focusedCwd, owner.row?.model, remote)

  const needs = useNeeds(runtimeId, focusedId)
  const status = useLiveStatus(owner, runtimeId, focusedId, needs.length > 0)

  const requestGateway = useCallback(
    <T = unknown>(method: string, params?: Record<string, unknown>, timeoutMs?: number): Promise<T> =>
      requestForOwnedSession<T>(
        runtimeId,
        <R>(m: string, p?: Record<string, unknown>, t?: number) =>
          requestGatewayForActiveRoute<R>(profile || 'default', m, p, t),
        method,
        params,
        timeoutMs
      ),
    [profile, runtimeId]
  )

  const { breakdown, loading } = useContextBreakdown({
    busy,
    compressions: usage?.compressions,
    enabled: runtimeId !== null,
    requestGateway,
    sessionId: runtimeId
  })

  const compact = useCompactConversation({ busy, sessionId: runtimeId })
  const ledger = useMemo(() => computeContextLedger(breakdown, usage), [breakdown, usage])

  const refreshBreakdown = useCallback(() => {
    if (runtimeId) {
      invalidateContextBreakdown(runtimeId)
    }
  }, [runtimeId])

  const liveTodos = useSessionSlice($todosBySession, runtimeId)
  const retainedTodos = useSessionSlice($retainedTodosBySession, runtimeId)
  const rawSubagents = useSessionSlice($subagentsBySession, runtimeId)

  // The reconciled summary is the truth: it lets a newer backend roster override stale cached
  // rows and carries roster-only live children the event feed never saw.
  const reconciled = useStoreSelector(
    $sessionSubagentSummaryById,
    summaries => (focusedId ? summaries[focusedId] : undefined) ?? (runtimeId ? summaries[runtimeId] : undefined)
  )

  const subagents = useMemo<SessionStatusSubagent[]>(
    () => mergeReconciledSubagents(reconciled?.tasks, rawSubagents),
    [rawSubagents, reconciled]
  )
  const backgroundAll = useSessionSlice($backgroundStatusBySession, runtimeId)

  const background = useMemo(
    () => backgroundAll.filter(item => item.type === 'background' && item.state === 'running'),
    [backgroundAll]
  )

  const items = useChatItems(focusedId, owner)
  const materials = useMemo(() => extractSessionMaterials(messages), [messages])

  return {
    activeWork: {
      background,
      needs,
      subagents,
      todos: liveTodos.length ? liveTodos : retainedTodos.length ? retainedTodos : NO_TODOS
    },
    breakdown,
    busy,
    compact,
    env,
    focusedId,
    items,
    ledger,
    loading,
    materials,
    owner,
    refreshBreakdown,
    runtimeId,
    status,
    usage
  }
}
