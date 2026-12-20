import { gaugeTitle, type ModelOptionsResult } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { useMemo, useSyncExternalStore } from 'react'
import { useNavigate } from 'react-router'

import { $apiRequestScope } from '@/api/client'
import { tileOwnerRoute } from '@/app/chat/session-tile-owner'
import { ConnectionSwitcher } from '@/app/chat/sidebar/connection-switcher'
import { ProfileSwitcher } from '@/app/chat/sidebar/profile-dropdown-switcher'
import type { CommandCenterSection } from '@/app/command-center'
import { toggleTerminalPane } from '@/app/right-sidebar/terminal/reveal-focus'
import { useApprovalModeStatusbarItem } from '@/app/shell/approval-mode-menu'
import { useFocusedApprovalOwner } from '@/app/shell/approval-owner'
import { ContextMeterDetail, ContextUsagePanel } from '@/app/shell/context-usage-panel'
import { GatewayMenuPanel } from '@/app/shell/gateway-menu-panel'
import { useCompactConversation } from '@/app/shell/hooks/use-compact-conversation'
import { useContextBreakdown } from '@/app/shell/hooks/use-context-breakdown'
import { rowOnOtherGateway, useFocusedSessionRow } from '@/app/shell/hooks/use-focused-session-row'
import { useOpenRouterCreditsStatusbarItem } from '@/app/shell/openrouter-credits-statusbar'
import { usePromptCacheStatusbarItem } from '@/app/shell/prompt-cache-statusbar'
import { useSystemResourcesStatusbarItem } from '@/app/shell/system-resources-statusbar'
import { useWorkspaceStatusbarItem } from '@/app/shell/workspace-statusbar-item'
import { $paneVisible } from '@/components/pane-shell/tree/store'
import { Badge } from '@/components/ui/badge'
import { Codicon } from '@/components/ui/codicon'
import { GlyphSpinner } from '@/components/ui/glyph-spinner'
import type { DesktopUpdateStatus } from '@/global'
import { type Translations, useI18n } from '@/i18n'
import { shouldOfferLocalReveal } from '@/lib/desktop-fs'
import { statusBarGatewayHealth } from '@/lib/gateway-health-pill'
import {
  Activity,
  AlertCircle,
  Clock,
  Command,
  Globe,
  Hash,
  Layers3,
  Loader2,
  Terminal,
  Zap
} from '@/lib/icons'
import { modelOptionsQueryKey } from '@/lib/model-options'
import { planGaugeFromPlanUsage } from '@/lib/plan-gauge'
import { queryClient } from '@/lib/query-client'
import { type RuntimeReadinessResult } from '@/lib/runtime-readiness'
import { resolveSessionTimerSince } from '@/lib/session-timer-since'
import { cacheHitLabel, contextBarLabel, LiveDuration, tokensPerSecondLabel, usageContextLabel } from '@/lib/statusbar'
import { rollbackSentence } from '@/lib/update-copy'
import { formatPercentUsed, formatResetsIn } from '@/lib/usage-percent'
import { useStoreSelector, useStoresSelector } from '@/lib/use-session-slice'
import { cn } from '@/lib/utils'
import { resolveVersionStatus } from '@/lib/version-status'
import { $backendTransitions, backendTransitionLabel, transitionProfileKey } from '@/store/backend-transition'
import { $backendUpdateWait } from '@/store/backend-update-wait'
import { $cloudOwnsUpdates } from '@/store/cloud-updates'
import { $freeTierSignInOpen, $freeTierStatus, FREE_TIER_MODEL } from '@/store/free-tier'
import { openFreeTierSignIn } from '@/store/free-tier-sign-in'
import { $gateway } from '@/store/gateway'
import { $primaryGatewayGeneration, $primaryGatewayRoute } from '@/store/gateway-primary-route'
import { $gatewaySwitching } from '@/store/gateway-switch'
import { $activeGatewayProfile } from '@/store/profile'
import { $profileRailVisible } from '@/store/profile-rail-prefs'
import {
  $activeSessionId,
  $busy,
  $connection,
  $cronSessions,
  $currentCwd,
  $currentUsage,
  $messagingSessions,
  $selectedStoredSessionId,
  $sessions,
  $sessionStartedAt,
  $tileSessionFocusStartedAt,
  $turnStartedAt,
  idsShareLineage
} from '@/store/session'
import { $focusedStoredSessionId } from '@/store/session-focus'
import type { SessionOwnerScope } from '@/store/session-request-router'
import { $runtimeSessionOwnersVersion } from '@/store/session-runtime-owners'
import {
  $focusedRuntimeId,
  $focusedSessionState,
  $sessionTiles,
  isSessionRemote,
  knownOwnerForSession
} from '@/store/session-states'
import { sameSessionOwner } from '@/store/session-tile-identity'
import { SESSION_WORKTREE_OWNER_STORES } from '@/store/session-worktrees'
import { usePortalShell } from '@/store/shell-variant'
import { $statusbarHiddenIds } from '@/store/statusbar-prefs'
import { $subagentsBySession, activeSubagentCount, failedSubagentCount } from '@/store/subagents'
import { $gatewayRestarting } from '@/store/system-actions'
import {
  $backendUpdateApply,
  $backendUpdateStatus,
  $backendUpdateStatusScope,
  $desktopVersion,
  $desktopVersionScope,
  $updateApply,
  $updateStatus,
  backendStatusScopeKey,
  openUpdateOverlayFor,
  versionScopeKey
} from '@/store/updates'
import type { FreeTierStatus, StatusResponse, UsageStats } from '@/types/hermes'

import { CRON_ROUTE, SETTINGS_ROUTE, WEBHOOKS_ROUTE } from '../../routes'
import { STATUSBAR_WAITING, type StatusbarItem } from '../statusbar-controls'

const EMPTY_USAGE: UsageStats = { calls: 0, input: 0, output: 0, total: 0 }

const CREDITS_OWNER_STORES = [...SESSION_WORKTREE_OWNER_STORES, $gatewaySwitching] as const

/** Account readings are valid only while the focused runtime and current route agree;
 * generations also fence reconnects that reuse ids. */
function creditsOwnerKey(sessionId: null | string, focusedOwner: SessionOwnerScope): string {
  if (!sessionId || !focusedOwner || $gatewaySwitching.get()) {
    return ''
  }

  const owner = knownOwnerForSession(sessionId)
  if (!owner || !sameSessionOwner(focusedOwner, owner)) {
    return ''
  }

  const generation = $primaryGatewayGeneration.get()
  const ownerGeneration = $runtimeSessionOwnersVersion.get()
  if (typeof focusedOwner === 'string') {
    const primary = $primaryGatewayRoute.get()

    return primary.mode
      ? JSON.stringify([focusedOwner, primary.connectionId, primary.mode, generation, ownerGeneration])
      : ''
  }

  return focusedOwner.connectionId?.trim() && focusedOwner.profile?.trim()
    ? JSON.stringify([
        focusedOwner.connectionId,
        focusedOwner.profile,
        focusedOwner.targetProfile ?? '',
        focusedOwner.mode ?? '',
        generation,
        ownerGeneration
      ])
    : ''
}

// Re-renders the bar when a cached query changes. The gauge reader below is
// cache-only: it never starts a fetch.
const subscribeQueryCache = (onStoreChange: () => void) => queryClient.getQueryCache().subscribe(onStoreChange)

interface StatusbarItemsOptions {
  agentsOpen: boolean
  changeSessionCwd: (cwd: string, sessionId?: string) => Promise<void>
  chatOpen: boolean
  commandCenterOpen: boolean
  extraLeftItems: readonly StatusbarItem[]
  extraRightItems: readonly StatusbarItem[]
  gatewayState: string
  inferenceStatus: RuntimeReadinessResult | null
  openAgents: () => void
  openCommandCenterSection: (section: CommandCenterSection) => void
  freshDraftReady: boolean
  requestGateway: <T = unknown>(method: string, params?: Record<string, unknown>) => Promise<T>
  statusSnapshot: StatusResponse | null
  toggleCommandCenter: () => void
}

/** The statusbar row for one update target: the client, or the connected backend. */
function versionItem(
  target: 'backend' | 'client',
  status: ReturnType<typeof resolveVersionStatus>,
  applying: boolean,
  toggleLabel: string,
  hidden = false
): StatusbarItem {
  return {
    className: status.hasUpdate ? 'text-primary hover:text-primary' : undefined,
    hidden: status.unknown || hidden,
    icon: applying ? <Loader2 className="size-3 animate-spin" /> : <Hash className="size-3" />,
    id: `version-${target}`,
    label: status.label,
    // Update state is not a preference: hiding it is how a user misses that
    // they are behind. Listed in the menu, but locked on.
    lockedVisible: true,
    onSelect: () => openUpdateOverlayFor(target),
    title: status.tooltip,
    toggleLabel,
    variant: 'action'
  }
}

/** First non-sentinel version string across fallback sources (`status`, update check, `/api/health`). */
function firstKnownVersion(...candidates: readonly (null | string | undefined)[]): string | undefined {
  return candidates.find((value): value is string => Boolean(value && value !== 'unknown'))
}

interface BackendVersionItemInput {
  applyApplying: boolean
  applyMessage: string
  applyStage: string
  cloudOwnsBackend: boolean
  connectionMode: string | undefined
  copy: Translations['shell']['statusbar']
  desktopBackendVersion: string | undefined
  rollbackBody: (version: string) => string
  status: DesktopUpdateStatus | null
  statusVersion: string | undefined
  waitCopy: Translations['updates']['wait']
  waitingCount: number
  waitingForIdle: boolean
}

/** Build the remote-mode backend version/update/waiting statusbar item. */
function buildBackendVersionItem({
  applyApplying,
  applyMessage,
  applyStage,
  cloudOwnsBackend,
  connectionMode,
  copy,
  desktopBackendVersion,
  rollbackBody,
  status,
  statusVersion,
  waitCopy,
  waitingCount,
  waitingForIdle
}: BackendVersionItemInput): StatusbarItem | null {
  // Hermes Cloud updates its agents itself: no backend pill, as outside remote mode.
  if (connectionMode !== 'remote' || cloudOwnsBackend) {
    return null
  }

  const restarting = applyStage === 'restart'
  const applying = applyApplying || restarting
  const waitingHint = waitingForIdle ? waitCopy.pillHint(waitingCount) : undefined
  const waitingTooltip = waitingForIdle ? waitCopy.pillTooltip(Math.max(1, waitingCount)) : undefined

  const resolved = resolveVersionStatus({
    applying,
    applyMessage,
    behind: status?.behind ?? 0,
    copy,
    remote: true,
    restarting,
    rollback: rollbackSentence(status, rollbackBody),
    target: 'backend',
    updateAvailable: status?.updateAvailable,
    version: firstKnownVersion(statusVersion, status?.currentVersion, desktopBackendVersion),
    waitingHint,
    waitingTooltip
  })

  return versionItem('backend', resolved, applying, copy.toggleBackendVersion)
}

/** The free model a trial runs on, named on the Sign in chip; null for a guest without the trial. */
function freeTierTrialModel(status: FreeTierStatus | null): string | null {
  return status?.available ? status.model || FREE_TIER_MODEL : null
}

/** Items the redesign retires: Cron (its Routines live on the rail, its dot is the alert) and the
 *  Command Center (its panels moved into Settings ▸ Usage and Settings ▸ System). */
const RETIRED_IN_REDESIGN = new Set(['cron', 'command-center'])

function withoutRetiredItems(items: readonly StatusbarItem[], redesign: boolean): readonly StatusbarItem[] {
  return redesign ? items.filter(item => !RETIRED_IN_REDESIGN.has(item.id)) : items
}

// health: allow CC FUNC_LINES -- usage-window plans: one status-bar gauge item, hidden for every other account; this hook was over both targets on main
export function useStatusbarItems({
  agentsOpen,
  changeSessionCwd,
  chatOpen,
  commandCenterOpen,
  extraLeftItems,
  extraRightItems,
  gatewayState,
  inferenceStatus,
  openAgents,
  openCommandCenterSection,
  requestGateway,
  statusSnapshot,
  toggleCommandCenter
}: StatusbarItemsOptions) {
  const { t } = useI18n()
  const copy = t.shell.statusbar
  const freeTierCopy = t.freeTier
  const primaryActiveSessionId = useStore($activeSessionId)
  const activeGatewayProfile = useStore($activeGatewayProfile)
  // What the button paints and flips is whether the terminal is ON SCREEN —
  // the takeover store alone stays true behind a stacked sibling tab or a
  // minimized zone, which lit the button for a pane the user couldn't see.
  const terminalShowing = useStore($paneVisible('terminal'))
  const sessionsShowing = useStore($paneVisible('sessions'))
  const profileRailVisible = useStore($profileRailVisible)
  const simplifiedAgents = usePortalShell()
  const botsShowing = useStore($paneVisible('hermes-bots:pane'))
  const primaryBusy = useStore($busy)
  // Draft / primary composer atom — used only while the focused surface is the
  // primary (or a draft with no runtime slice yet). A focused TILE keeps its
  // own cwd in `$sessionStates` and must not paint the primary's workspace.
  const primaryCwd = useStore($currentCwd)
  const primaryUsage = useStore($currentUsage)
  const gatewayRestarting = useStore($gatewayRestarting)
  // The active profile's sandbox starting / restarting / stopping on purpose.
  const backendTransition = useStore($backendTransitions)[transitionProfileKey(activeGatewayProfile)] ?? null
  const transitionLabel = backendTransition ? backendTransitionLabel(backendTransition, t.sandbox) : null
  const gatewayBusy = gatewayRestarting || Boolean(transitionLabel)
  const gatewayBusyLabel = transitionLabel ?? copy.gatewayRestarting
  const primarySessionStartedAt = useStore($sessionStartedAt)
  const tileSessionFocusStartedAt = useStore($tileSessionFocusStartedAt)
  const primaryTurnStartedAt = useStore($turnStartedAt)

  // The indicator must speak the same scope as the Spawn-tree panel it opens:
  // running/queued from every session (never background system actions), plus
  // terminal rows only for the session the user is in — the scope
  // `subagentsForPanel` derives, so the count and the tree can never disagree
  // and finished history from inactive sessions stops accumulating (#75505).
  // Only two COUNTS are read, so select scalars — a whole-map `useStore` re-ran
  // this hook (rebuilding all ~9 statusbar items) on every subagent progress
  // tick in ANY session, including background ones.
  const subagentsRunning = useStoreSelector($subagentsBySession, bySession =>
    Object.values(bySession).reduce((sum, items) => sum + activeSubagentCount(items), 0)
  )

  // Terminal rows only from the session the user is in — the panel drops other
  // sessions' finished history (#75505), so the count the indicator shows must
  // not resurrect it. Live running/queued rows stay cross-session above.
  const subagentsFailed = useStoreSelector($subagentsBySession, bySession =>
    Object.entries(bySession)
      .filter(([sid]) => sid === primaryActiveSessionId)
      .reduce((sum, [, items]) => sum + failedSubagentCount(items), 0)
  )

  // Backend truth for the free-tier chip. Refreshed on the ambient status
  // cadence (use-status-snapshot), never polled from here.
  const freeTier = useStore($freeTierStatus)
  // The chip is the standing invitation to sign in. It rests while a guided
  // setup is running, so the chat the user is in has no second call to action,
  // and comes back when the setup ends.
  const freeTierSignInOpen = useStore($freeTierSignInOpen)
  const trialModel = freeTierTrialModel(freeTier)
  const apiRequestScope = useStore($apiRequestScope)
  const updateStatus = useStore($updateStatus)
  const updateApply = useStore($updateApply)
  const backendUpdateStatus = useStore($backendUpdateStatus)
  const backendUpdateStatusScope = useStore($backendUpdateStatusScope)
  const backendUpdateApply = useStore($backendUpdateApply)
  const backendUpdateWait = useStore($backendUpdateWait)
  const desktopVersion = useStore($desktopVersion)
  const desktopVersionScope = useStore($desktopVersionScope)
  const connection = useStore($connection)
  const cloudOwnsUpdates = useStore($cloudOwnsUpdates)

  // The FOCUSED session (interacted tile, else the primary — the same
  // derivation the titlebar title follows): every session-scoped readout
  // below (workspace cwd, context count, timers, busy pulse) tracks it, so
  // clicking into a tile makes the statusbar describe THAT session.
  const focusedStoredSessionId = useStore($focusedStoredSessionId)
  const focusedRuntimeId = useStore($focusedRuntimeId)
  // Whether the FOCUSED session's workspace lives on another machine: a
  // Connections-tagged tile on a remote gateway inside a local-primary window
  // (and vice versa) is decided by the tile's owner route, falling back to the
  // ambient connection only when no owner is known (#115167).
  const focusedWorkspaceRemote = useStoreSelector($sessionTiles, () => isSessionRemote(focusedStoredSessionId))
  // `$focusedSessionState` is a projection of `$sessionStates`, which is
  // republished on EVERY message delta — tens of times a second during a turn.
  // Only the fields read here are selected, so an unchanged readout bails out
  // instead of rebuilding all ~9 statusbar items per token.
  const focusedBusy = useStoreSelector($focusedSessionState, state => Boolean(state?.busy))

  const focusedRuntimeStartedAt = useStoreSelector($focusedSessionState, state => state?.runtimeStartedAt ?? null)

  const focusedTurnStartedAt = useStoreSelector($focusedSessionState, state => state?.turnStartedAt ?? null)
  // `usage` is an object, so it can't be compared as a scalar. It IS however
  // replaced wholesale rather than mutated, and only changes when the backend
  // reports new usage — far rarer than a delta — so its reference is a valid
  // bail-out key on its own.
  const focusedUsage = useStoreSelector($focusedSessionState, state => state?.usage ?? null)
  const focusedProvider = useStoreSelector($focusedSessionState, state => state?.provider?.trim() ?? '')
  const focusedAuthoritativeProvider = useStoreSelector(
    $focusedSessionState,
    state => state?.authoritativeProvider?.trim() ?? ''
  )
  const focusedModelRevision = useStoreSelector($focusedSessionState, state => state?.modelRevision)
  const focusedOwner = useStoreSelector($focusedSessionState, state => state?.owner)
  const focusedRouteProfile =
    typeof focusedOwner === 'string' ? focusedOwner : (focusedOwner?.targetProfile || focusedOwner?.profile || '')
  const focusedStateCwd = useStoreSelector($focusedSessionState, state => state?.cwd?.trim() || '')

  // Selection can lead the runtime handoff. Neither the workspace nor the
  // context meter should describe the previous chat during that gap.
  const focusedStateStoredId = useStoreSelector($focusedSessionState, state => state?.storedSessionId?.trim() || null)

  const selectedStoredSessionId = useStore($selectedStoredSessionId)
  const primaryFocused = !focusedStoredSessionId || focusedStoredSessionId === selectedStoredSessionId

  const activeSessionId = primaryFocused ? primaryActiveSessionId : (focusedRuntimeId ?? null)
  const busy = primaryFocused ? primaryBusy : focusedBusy
  const focusedOwnerKey = useStoresSelector(CREDITS_OWNER_STORES, () => creditsOwnerKey(activeSessionId, focusedOwner))

  // EMPTY_USAGE (module constant) keeps the fallback referentially stable —
  // a fresh `{...}` each render would bust the usage-label memos below.
  const currentUsage = primaryFocused ? primaryUsage : (focusedUsage ?? EMPTY_USAGE)

  const turnStartedAt = primaryFocused ? primaryTurnStartedAt : focusedTurnStartedAt

  // A tile's stored row: cold/fallback start and cwd, and which backend it runs on.
  const { focusedRowConnectionId, focusedRowCwd, focusedRowStartedAt } = useFocusedSessionRow(focusedStoredSessionId)

  const offerLocalReveal = shouldOfferLocalReveal(focusedRowConnectionId, connection?.mode === 'remote')
  const focusedOnOtherGateway = rowOnOtherGateway(focusedRowConnectionId, connection?.connectionId)

  // Live runtime cwd is authoritative once it belongs to the focused chat
  // (agent can relocate mid-turn). Until then — cold tabs, mid-switch lag —
  // the stored session row is the selection's project. Primary drafts fall
  // through to `$currentCwd`. A focused TILE must never inherit the primary's
  // workspace — an empty tile cwd stays empty rather than lying about another
  // project's path.
  //
  // Lineage match is a pure derivation of ($sessions + the two ids). Select it
  // so a session-list write only re-renders when the answer actually flips —
  // not on every title/archive refresh of an unrelated row.
  const runtimeBelongsToFocus = useStoreSelector(
    $sessions,
    sessions =>
      !focusedStoredSessionId ||
      !focusedStateStoredId ||
      idsShareLineage(focusedStoredSessionId, focusedStateStoredId, sessions)
  )

  const currentCwd = (
    (runtimeBelongsToFocus ? focusedStateCwd : '') ||
    focusedRowCwd ||
    (primaryFocused ? primaryCwd : '') ||
    ''
  ).trim()

  const workspaceItem = useWorkspaceStatusbarItem({
    busy,
    changeSessionCwd,
    currentCwd,
    focusedOnOtherGateway,
    focusedRuntimeId,
    focusedWorkspaceRemote,
    offerLocalReveal,
    primaryFocused
  })

  const sessionStartedAt = resolveSessionTimerSince({
    focusedStoredSessionId,
    primaryFocused,
    primarySessionStartedAt,
    tileFocus: tileSessionFocusStartedAt,
    fallbackRuntimeStartedAt: focusedRuntimeStartedAt
  })

  // The backend only knows a session's MEASURED occupancy once a turn has run
  // in this process, so a resumed conversation reports none and the gauge had
  // nothing to paint — turning it on looked like it did nothing until you sent
  // a message. Estimate from the live prompt + transcript instead, on the same
  // read-only RPC the popover uses, so the readout is right the moment it's on
  // screen. Gated on the gauge being shown — the bar itself is unmounted while
  // toggled off, so this covers the rest.
  const contextItemHidden = useStore($statusbarHiddenIds).includes('context-usage')
  const contextSessionId = runtimeBelongsToFocus ? activeSessionId : null

  const { breakdown: contextBreakdown, loading: contextBreakdownLoading } = useContextBreakdown({
    busy,
    compressions: currentUsage.compressions,
    enabled: !contextItemHidden,
    requestGateway,
    sessionId: contextSessionId
  })

  const compactConversation = useCompactConversation({ busy, sessionId: contextSessionId })

  // Stored totals merge into `$currentUsage` and can leave another chat's
  // context fields behind. Only the focused runtime can bridge a pending
  // breakdown or a live turn. An agentless breakdown still sizes the prompt,
  // but its zeroed window must not displace a real reading.
  const gaugeUsage = useMemo<UsageStats>(() => {
    const live = (contextSessionId && focusedUsage) || EMPTY_USAGE

    if (!contextBreakdown || (!contextBreakdown.context_max && live.context_used)) {
      return live
    }

    const estimateOnly = !contextBreakdown.context_max && !contextBreakdown.context_used

    return {
      ...EMPTY_USAGE,
      ...contextBreakdown,
      compressions: currentUsage.compressions,
      context_estimated: estimateOnly || contextBreakdown.context_estimated,
      context_used: estimateOnly ? contextBreakdown.estimated_total : contextBreakdown.context_used
    }
  }, [contextBreakdown, contextSessionId, currentUsage.compressions, focusedUsage])

  const contextUsage = useMemo(() => usageContextLabel(gaugeUsage), [gaugeUsage])
  const contextBar = useMemo(() => contextBarLabel(gaugeUsage), [gaugeUsage])
  // Both ride the same usage payload the context meter does (session.usage
  // ticks mid-turn, message.complete after) — no extra RPC, no polling.
  const cacheHit = cacheHitLabel(currentUsage)
  // A resumed/idle chat has no reply headers in this gateway process yet, so
  // its usage payload carries no plan gauge until the first turn. The composer
  // already cached this session's model catalog — with the account's window
  // gauges on a Nous usage-window plan — so read that cache (never fetch) and
  // fall back to it; the right-click menu's Plan usage row follows the same
  // gauge, so it does not silently disappear while the chat sits idle.
  // Read the exact entry the focused chat's composer fills: a tile's catalog lives under its own
  // owner route (profile + connection), the primary's under the window's connection. Never
  // substitute a different owner's bare catalog while the focused route is loading.
  const focusedCatalogKey = useStoresSelector(
    [$sessionTiles, $sessions, $cronSessions, $messagingSessions, $connection],
    () => {
      const route =
        !primaryFocused && focusedStoredSessionId
          ? tileOwnerRoute(
              $sessionTiles.get(),
              [...$sessions.get(), ...$cronSessions.get(), ...$messagingSessions.get()],
              focusedStoredSessionId
            )
          : undefined

      const profile = route ? route.targetProfile || route.profile || activeGatewayProfile : activeGatewayProfile
      const owner = route ? route.connectionId : $connection.get()?.connectionId

      return JSON.stringify(modelOptionsQueryKey(profile, activeSessionId, owner))
    }
  )
  const cachedModelOptions = useSyncExternalStore(
    subscribeQueryCache,
    () =>
      focusedStoredSessionId && !activeSessionId
        ? undefined
        : queryClient.getQueryData<ModelOptionsResult>(JSON.parse(focusedCatalogKey) as unknown[])
  )
  const accountPlanGauge = useMemo(
    () => planGaugeFromPlanUsage(cachedModelOptions?.providers.find(provider => provider.slug === 'nous')?.plan_usage),
    [cachedModelOptions]
  )
  const planGauge = currentUsage.plan_gauge ?? accountPlanGauge
  const planUsed = planGauge ? Math.min(1, Math.max(0, planGauge.used_bp / 10_000)) : 0
  const tokensPerSecond = tokensPerSecondLabel(currentUsage)

  // The active socket is part of the route: `default` on Box and `default` on
  // This device share a name, so the profile alone would not re-read the mode.
  const activeSocket = useStore($gateway)

  const approvalModeItem = useApprovalModeStatusbarItem(useFocusedApprovalOwner(), gatewayState, activeSocket)

  const systemResourcesItem = useSystemResourcesStatusbarItem()
  const promptCacheItem = usePromptCacheStatusbarItem(currentUsage.cache_warm_until)
  const openRouterCreditsItem = useOpenRouterCreditsStatusbarItem({
    enabled: chatOpen && gatewayState === 'open' && focusedProvider === 'openrouter',
    ownerKey: focusedOwnerKey,
    requestGateway,
    routeAuthorized: focusedAuthoritativeProvider === 'openrouter',
    routeProfile: focusedRouteProfile,
    routeRevision: focusedModelRevision,
    sessionId: activeSessionId,
    turnActive: busy
  })

  const gatewayMenuContent = useMemo(
    () => (close: () => void) => (
      <GatewayMenuPanel
        gatewayState={gatewayState}
        inferenceStatus={inferenceStatus}
        onClose={close}
        onOpenSystem={() => openCommandCenterSection('system')}
        statusSnapshot={statusSnapshot}
      />
    ),
    [gatewayState, inferenceStatus, openCommandCenterSection, statusSnapshot]
  )

  const gatewayOpen = gatewayState === 'open'
  const gatewayConnecting = gatewayState === 'connecting'

  const gatewayHealth = statusBarGatewayHealth({
    connectionState: gatewayState,
    copy: {
      backend: copy.backend,
      checking: copy.gatewayChecking,
      connecting: copy.gatewayConnecting,
      messagingDegraded: copy.messagingDegraded,
      messagingStopped: copy.messagingStopped,
      needsSetup: copy.gatewayNeedsSetup,
      offline: copy.gatewayOffline,
      ready: copy.gatewayReady,
      restarting: copy.gatewayRestarting,
      unavailable: copy.gatewayUnavailable
    },
    inferenceStatus,
    messagingRunning: statusSnapshot?.gateway_running,
    messagingState: statusSnapshot?.gateway_state,
    platforms: statusSnapshot?.gateway_platforms,
    restarting: gatewayRestarting,
    transition: transitionLabel
  })

  const inferenceReady = gatewayOpen && inferenceStatus?.ready === true && !gatewayHealth.degraded
  const gatewayDegraded = gatewayOpen || gatewayConnecting || gatewayHealth.degraded

  const gatewayClassName = inferenceReady
    ? undefined
    : gatewayDegraded
      ? 'text-ds-warning hover:text-ds-warning'
      : 'text-destructive hover:text-destructive'

  const rollbackBody = t.settings.about.channel.rollbackBody

  const clientVersionItem = useMemo<StatusbarItem>(() => {
    const applying = updateApply.applying || updateApply.stage === 'restart'

    const status = resolveVersionStatus({
      applying,
      applyMessage: updateApply.message,
      behind: updateStatus?.behind ?? 0,
      branch: updateStatus?.branch,
      channel: updateStatus?.channel === 'stable' ? 'stable' : 'main',
      copy,
      latestTag: updateStatus?.latestTag,
      remote: connection?.mode === 'remote',
      restarting: updateApply.stage === 'restart',
      rollback: rollbackSentence(updateStatus, rollbackBody),
      sha: updateStatus?.currentSha?.slice(0, 7) ?? null,
      target: 'client',
      updateAvailable: updateStatus?.updateAvailable,
      version: desktopVersion?.appVersion
    })

    // A Webapp served by Hermes Cloud: Cloud updates it, so there is no version/update pill to open.
    return versionItem('client', status, applying, copy.toggleVersion, cloudOwnsUpdates.client)
  }, [
    cloudOwnsUpdates.client,
    desktopVersion?.appVersion,
    connection?.mode,
    copy,
    updateApply.applying,
    updateApply.message,
    updateApply.stage,
    updateStatus,
    rollbackBody
  ])

  const backendVersionItem = useMemo<StatusbarItem | null>(
    () =>
      buildBackendVersionItem({
        applyApplying: backendUpdateApply.applying,
        applyMessage: backendUpdateApply.message,
        applyStage: backendUpdateApply.stage,
        cloudOwnsBackend: cloudOwnsUpdates.backend,
        connectionMode: connection?.mode,
        copy,
        desktopBackendVersion:
          desktopVersionScope === versionScopeKey(connection, apiRequestScope)
            ? desktopVersion?.backendVersion
            : undefined,
        rollbackBody,
        status:
          backendUpdateStatusScope === backendStatusScopeKey(connection, apiRequestScope) ? backendUpdateStatus : null,
        statusVersion: statusSnapshot?.version,
        waitCopy: t.updates.wait,
        waitingCount: backendUpdateWait.activeWork.length,
        waitingForIdle: backendUpdateWait.waitingForIdle
      }),
    [
      apiRequestScope,
      cloudOwnsUpdates.backend,
      connection,
      desktopVersion?.backendVersion,
      desktopVersionScope,
      statusSnapshot?.version,
      backendUpdateStatus,
      backendUpdateStatusScope,
      rollbackBody,
      backendUpdateApply.applying,
      backendUpdateApply.message,
      backendUpdateApply.stage,
      backendUpdateWait.activeWork.length,
      backendUpdateWait.waitingForIdle,
      copy,
      t.updates.wait
    ]
  )

  const showLegacySelectors = sessionsShowing && !simplifiedAgents

  const coreLeftStatusbarItems = useMemo<readonly StatusbarItem[]>(
    () => [
      {
        className: `w-7 justify-center px-0${commandCenterOpen ? ' bg-accent/55 text-foreground' : ''}`,
        icon: <Command className="size-3.5" />,
        id: 'command-center',
        // The system icon: the way into every other surface, including the
        // settings that would bring a hidden item back. Never hideable.
        lockedVisible: true,
        onSelect: toggleCommandCenter,
        title: commandCenterOpen ? copy.closeCommandCenter : copy.openCommandCenter,
        toggleLabel: copy.toggleCommandCenter,
        variant: 'action'
      },
      {
        hidden: !showLegacySelectors,
        id: 'gateway-switcher',
        lockedVisible: true,
        render: () => <StatusbarGatewaySwitcher />
      },
      {
        // The rail's stand-in: the profile picker moves down here while the
        // colored strip is hidden, so switching profiles always has a door.
        hidden: !showLegacySelectors || profileRailVisible,
        id: 'profile-switcher',
        lockedVisible: true,
        render: () => <ProfileSwitcher compact />
      },
      {
        className: gatewayBusy ? undefined : gatewayClassName,
        detail: gatewayHealth.detail,
        hidden: botsShowing,
        icon: gatewayBusy ? (
          <GlyphSpinner ariaLabel={gatewayBusyLabel} className="size-3" />
        ) : inferenceReady ? (
          <Activity className="size-3" />
        ) : (
          <AlertCircle className="size-3" />
        ),
        id: 'gateway-health',
        label: gatewayHealth.label,
        menuClassName: 'w-72',
        menuContent: gatewayMenuContent,
        // Tip only when there's a real status reason — not a restatement of the label.
        title: gatewayHealth.title || inferenceStatus?.reason || undefined,
        toggleLabel: copy.backend,
        variant: 'menu'
      },
      {
        // The model id is the quiet part; the sign-in is the action, so it is
        // solid and set off by a gap instead of touching the label.
        detail: (
          <span className="inline-flex items-center gap-2">
            {trialModel && <span className="font-mono text-[0.625rem] text-muted-foreground/70">{trialModel}</span>}
            {/* The class merger drops Badge's own leading-none behind the size's
                font-size class, so the badge grows to the inherited 1.5 leading and
                overhangs an 11px label. Restating it here keeps it 11.6px tall. */}
            <Badge className="leading-none" size="xs" variant="solid">
              {freeTierCopy.signIn}
            </Badge>
          </span>
        ),
        // Shown while a guest identity exists (the trial, or apps without it): the
        // identity carrying the connectors, and the persistent way in to the sign-in.
        hidden: !freeTierSignInOpen,
        icon: <Codicon name="account" size="0.75rem" />,
        id: 'free-tier',
        label: freeTierCopy.providerName,
        onSelect: () => openFreeTierSignIn(),
        title: trialModel ? freeTierCopy.statusLabel(trialModel) : freeTierCopy.providerName,
        toggleLabel: copy.toggleFreeTier,
        variant: 'action'
      },
      workspaceItem,
      {
        className: cn(
          agentsOpen && 'bg-accent/55 text-foreground',
          subagentsFailed > 0 && 'text-destructive hover:text-destructive'
        ),
        detail:
          subagentsRunning > 0
            ? copy.subagents(subagentsRunning)
            : subagentsFailed > 0
              ? copy.failed(subagentsFailed)
              : undefined,
        icon:
          subagentsFailed > 0 ? (
            <AlertCircle className="size-3" />
          ) : subagentsRunning > 0 ? (
            <Loader2 className="size-3 animate-spin" />
          ) : (
            <Codicon name="hubot" size="0.75rem" />
          ),
        id: 'agents',
        label: copy.agents,
        onSelect: openAgents,
        title: agentsOpen ? copy.closeAgents : copy.openAgents,
        toggleLabel: copy.agents,
        variant: 'action'
      },
      {
        icon: <Clock className="size-3" />,
        id: 'cron',
        label: copy.cron,
        to: CRON_ROUTE,
        toggleLabel: copy.cron,
        variant: 'action'
      },
      {
        icon: <Globe className="size-3" />,
        id: 'webhooks',
        label: copy.webhooks,
        to: WEBHOOKS_ROUTE,
        toggleLabel: copy.webhooks,
        variant: 'action'
      }
    ],
    [
      agentsOpen,
      botsShowing,
      commandCenterOpen,
      copy,
      trialModel,
      freeTierSignInOpen,
      freeTierCopy,
      gatewayMenuContent,
      gatewayClassName,
      gatewayHealth,
      gatewayBusy,
      gatewayBusyLabel,
      inferenceReady,
      inferenceStatus?.reason,
      openAgents,
      profileRailVisible,
      showLegacySelectors,
      subagentsFailed,
      subagentsRunning,
      toggleCommandCenter,
      workspaceItem
    ]
  )

  const coreRightStatusbarItems = useMemo<readonly StatusbarItem[]>(
    () => [
      {
        detail: <LiveDuration since={turnStartedAt} />,
        hidden: !busy || !turnStartedAt,
        icon: <Loader2 className="size-3 animate-spin" />,
        id: 'running-timer',
        label: copy.turnRunning,
        toggleLabel: copy.toggleRunningTimer,
        variant: 'text'
      },
      {
        detail: contextBar ? (
          <ContextMeterDetail bar={contextBar} compressions={currentUsage.compressions} />
        ) : undefined,
        // Never self-hide: the user opted this item in (it's hidden-by-
        // default), so an empty label must render as a waiting placeholder,
        // not a vanished item — an enabled-but-invisible toggle reads as
        // "another item took its spot".
        id: 'context-usage',
        label: contextUsage || STATUSBAR_WAITING,
        menuAlign: 'end',
        menuClassName: 'w-auto border-(--ui-stroke-secondary) p-0',
        menuContent: (
          <ContextUsagePanel
            breakdown={contextBreakdown}
            compact={compactConversation}
            loading={contextBreakdownLoading}
            routeCatalog={cachedModelOptions}
            usage={gaugeUsage}
          />
        ),
        toggleLabel: copy.toggleContextUsage,
        variant: 'menu'
      },
      {
        icon: <Layers3 className="size-3" />,
        id: 'cache-hit-rate',
        // Same never-self-hide rule as the context meter: opted in means a
        // placeholder until the first cached turn reports, not a vanished item.
        label: cacheHit || STATUSBAR_WAITING,
        title: copy.cacheHitRateTitle,
        toggleLabel: copy.toggleCacheHitRate,
        variant: 'text'
      },
      promptCacheItem,
      {
        icon: <Zap className="size-3" />,
        id: 'tokens-per-second',
        label: tokensPerSecond || STATUSBAR_WAITING,
        title: copy.tokensPerSecondTitle,
        toggleLabel: copy.toggleTokensPerSecond,
        variant: 'text'
      },
      {
        detail: <LiveDuration since={sessionStartedAt} />,
        hidden: !sessionStartedAt,
        id: 'session-timer',
        label: copy.focusedSince,
        title: copy.focusedSinceTitle,
        toggleLabel: copy.toggleSessionTimer,
        variant: 'text'
      },
      {
        // Window plans only: today's allowance (else the one that binds) at a glance; opens Billing.
        className:
          planUsed >= 0.8
            ? 'text-ds-danger'
            : planUsed >= 0.5
              ? 'text-ds-warning'
              : undefined,
        hidden: !planGauge,
        icon: <Activity className="size-3" />,
        id: 'plan-usage',
        label: planGauge
          ? `${gaugeTitle({ label: planGauge.id, title: planGauge.label }, { day: t.modelPicker.today, month: t.modelPicker.month, top_tier: t.modelPicker.topTier, week: t.modelPicker.week })} ${formatPercentUsed(planUsed)}`
          : undefined,
        title: planGauge
          ? copy.planUsageTitle(formatPercentUsed(planUsed), formatResetsIn(planGauge.resets_at_ms) ?? '')
          : undefined,
        to: `${SETTINGS_ROUTE}?tab=billing`,
        // Listed in the bar's show/hide menu only for window plans; everyone else never sees the entry.
        toggleLabel: planGauge ? copy.togglePlanUsage : undefined,
        variant: 'action'
      },
      openRouterCreditsItem,
      systemResourcesItem,
      {
        ...approvalModeItem,
        hidden: gatewayState !== 'open',
        toggleLabel: copy.toggleApprovalMode
      },
      {
        actionId: 'view.showTerminal',
        className: `w-7 justify-center px-0${terminalShowing ? ' bg-accent/55 text-foreground' : ''}`,
        hidden: !chatOpen,
        icon: <Terminal className="size-3.5" />,
        id: 'terminal',
        onSelect: () => toggleTerminalPane(),
        title: terminalShowing ? copy.hideTerminal : copy.showTerminal,
        toggleLabel: copy.toggleTerminal,
        variant: 'action'
      },
      clientVersionItem,
      ...(backendVersionItem ? [backendVersionItem] : [])
    ],
    [
      approvalModeItem,
      backendVersionItem,
      busy,
      cacheHit,
      cachedModelOptions,
      chatOpen,
      clientVersionItem,
      compactConversation,
      contextBar,
      contextBreakdown,
      contextBreakdownLoading,
      contextUsage,
      copy,
      currentUsage.compressions,
      gaugeUsage,
      sessionStartedAt,
      gatewayState,
      openRouterCreditsItem,
      planGauge,
      planUsed,
      promptCacheItem,
      systemResourcesItem,
      t.modelPicker,
      terminalShowing,
      tokensPerSecond,
      turnStartedAt
    ]
  )

  const leftStatusbarItems = useMemo(
    () => [...withoutRetiredItems(coreLeftStatusbarItems, simplifiedAgents), ...extraLeftItems],
    [coreLeftStatusbarItems, extraLeftItems, simplifiedAgents]
  )

  const statusbarItems = useMemo(
    () => [...extraRightItems, ...coreRightStatusbarItems],
    [coreRightStatusbarItems, extraRightItems]
  )

  return { leftStatusbarItems, statusbarItems }
}

function StatusbarGatewaySwitcher() {
  const navigate = useNavigate()

  return <ConnectionSwitcher compact onConnect={() => navigate(`${SETTINGS_ROUTE}?tab=connections`)} />
}
