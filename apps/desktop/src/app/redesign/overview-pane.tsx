import './overview-pane.css'

import { useStore } from '@nanostores/react'
import { useMemo, useState } from 'react'
import { useNavigate } from 'react-router'

import { useChatItemsCopy } from '@/app/chat/items/chat-items-copy'
import { openItemPreview } from '@/app/chat/items/open-item-preview'
import { useChatItems } from '@/app/chat/items/use-chat-items'
import { OverviewAgentScreen } from '@/app/chat/sidebar/portal/portal-agent-screen'
import { useSimplifiedAgents } from '@/app/chat/sidebar/use-simplified-agents'
import { useChatOwner } from '@/app/chat/use-chat-owner'
import { mutateAndRefreshCronJobs, refreshCronJobs } from '@/app/cron/cron-actions'
import { ShowItemInFolder } from '@/app/library/show-item-in-folder'
import { CRON_ROUTE } from '@/app/routes'
import { routinePaused, routineSpent, routineStatus, routineTitle } from '@/app/routines/routine-model'
import { StatusChip, useAgentLabel } from '@/app/routines/routine-parts'
import { normalizeRoutineConnectionId } from '@/app/routines/routine-source'
import { useAgentRoutinesState } from '@/app/routines/routines-by-agent'
import { openRoutineSheet, refOf, selectRoutine } from '@/app/routines/routines-store'
import { useRoutinesLoadRetry } from '@/app/routines/use-routines-load-retry'
import { usePaneVisible } from '@/components/pane-shell/pane-visibility'
import { AgentOrb } from '@/components/ui/agent-orb'
import { PixelIcon } from '@/components/ui/pixel-icon'
import { Switch } from '@/components/ui/switch'
import { Tip } from '@/components/ui/tooltip'
import { ContribRender } from '@/contrib/react/boundary'
import type { DesktopAgentRoster } from '@/global'
import { type CronJob, pauseCronJob, resumeCronJob, type SessionInfo } from '@/hermes'
import { useI18n } from '@/i18n'
import { openExternalLink } from '@/lib/external-link'
import { Plus } from '@/lib/icons'
import type { PixelIconName } from '@/lib/pixel-icon-registry'
import { useStoreSelector, useStoresSelector } from '@/lib/use-session-slice'
import { artifactPreviewTarget, type ArtifactRecord } from '@/store/artifacts'
import { $clarifyRequests } from '@/store/clarify'
import { $cloudDialFailures } from '@/store/cloud-dial-failure'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $connectionSockets } from '@/store/connection-sockets'
import { $activeConnectionId } from '@/store/connections'
import { getCronJobsSnapshotScope } from '@/store/cron'
import { $fleetRoster } from '@/store/fleet-roster'
import { activeGatewayConnectionId } from '@/store/gateway'
import { $showsAdvancedChrome } from '@/store/interface-mode'
import { machineReachable, machineRowFactsNow } from '@/store/machine-status'
import { notifyError } from '@/store/notifications'
import { $activeOverviewContribution } from '@/store/overview-contributions'
import { machineOrderKey } from '@/store/portal-agent-order'
import { openPreview } from '@/store/preview'
import {
  $activeGatewayProfile,
  $sessionListProfileScope,
  defaultAgentDisplayName,
  sidebarProfileForScope
} from '@/store/profile'
import { $approvalRequests, $secretRequests, $sudoRequests } from '@/store/prompts'
import { $activeSessionId, $gatewayState } from '@/store/session'
import { $delegatingSessionIds, $sessionDotStateById } from '@/store/session-dot-state'
import { $focusedStoredSessionId } from '@/store/session-focus'
import { $sessionStates } from '@/store/session-states'
import { $toolProgress } from '@/store/tool-progress'

import { OVERVIEW_STATUS_LABELS, useDebouncedOverviewStatus } from './overview-status'

export const OVERVIEW_PANE_ID = 'portal-overview'

const ARTIFACT_ICONS: Record<ArtifactRecord['kind'], PixelIconName> = {
  code: 'code',
  html: 'app-windows',
  svg: 'image'
}

const REVIEW_TARGETS = [
  '[data-approval-stack]',
  '[data-slot="tool-approval-stack"]',
  '[data-slot="clarify-card"]',
  '[data-slot="sudo-card"]',
  '[data-slot="secret-card"]'
] as const

interface NeedsItem {
  key: string
  label: string
}

/** The review card that belongs to the active chat, when the chat has one. */
const approvalLabel = (request: { command?: string; description?: string; risk?: string; target?: unknown }): string => {
  const target = request.target

  if (target && typeof target === 'object') {
    if ('path' in target && typeof target.path === 'string') {
      return target.path
    }

    if ('host' in target && typeof target.host === 'string') {
      return target.host
    }
  }

  return request.description?.trim() || request.command?.trim() || request.risk?.trim() || 'Approval needed'
}

function useNeedsItems(runtimeId: null | string, focusedId: null | string): NeedsItem[] {
  const approvals = useStore($approvalRequests)
  const clarify = useStore($clarifyRequests)
  const sudo = useStore($sudoRequests)
  const secret = useStore($secretRequests)

  return useMemo(() => {
    const keys = [...new Set([runtimeId, focusedId, ''].filter((key): key is string => key !== null))]
    const items: NeedsItem[] = []
    const seen = new Set<string>()

    const add = (key: string, label: string) => {
      if (seen.has(key)) {
        return
      }

      seen.add(key)
      items.push({ key, label })
    }

    for (const key of keys) {
      const approval = approvals[key]

      if (approval) {
        add(`approval:${approval.requestId ?? key}`, approvalLabel(approval))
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

function reachesAgent(roster: DesktopAgentRoster | null, connectionId: null | string | undefined): boolean {
  const target = connectionId ?? roster?.primaryConnectionId
  // The window's own machine reads its live gateway, not a pooled side socket to it (named profiles).
  const own = target && machineOrderKey(target) === machineOrderKey($activeConnectionId.get() ?? roster?.primaryConnectionId)

  return target ? machineReachable(target, roster, machineRowFactsNow(target), own ? $gatewayState.get() : undefined) : true
}

function resolveSessionState(
  states: Record<
    string,
    {
      awaitingResponse?: boolean
      busy?: boolean
      needsInput?: boolean
      sawAssistantPayload?: boolean
      storedSessionId?: null | string
      turnLive?: boolean
    }
  >,
  runtimeId: null | string,
  focusedId: null | string
) {
  if (runtimeId && states[runtimeId]) {
    return states[runtimeId]
  }

  return focusedId ? Object.values(states).find(candidate => candidate.storedSessionId === focusedId) : undefined
}

function hasBackgroundWork(dot: string | undefined, delegating: readonly string[], ids: Array<null | string>) {
  return dot === 'background' || dot === 'delegating' || ids.some(id => id !== null && delegating.includes(id))
}

function useAgentStatus(
  connectionId: null | string | undefined,
  runtimeId: null | string,
  focusedId: null | string,
  needsInput: boolean
) {
  const gatewayOpen = useStoreSelector($gatewayState, state => state === 'open')
  const reachable = useStoresSelector(
    [$fleetRoster, $connectionSockets, $connectionsRegistry, $cloudDialFailures, $activeConnectionId, $gatewayState],
    () => reachesAgent($fleetRoster.get(), connectionId)
  )
  const stateNeedsInput = useStoreSelector($sessionStates, states => Boolean(resolveSessionState(states, runtimeId, focusedId)?.needsInput))

  const stateBusy = useStoreSelector($sessionStates, states => {
    const state = resolveSessionState(states, runtimeId, focusedId)

    return Boolean(state && (state.busy || state.awaitingResponse || state.turnLive) && !state.needsInput)
  })

  const stateSawPayload = useStoreSelector($sessionStates, states =>
    Boolean(resolveSessionState(states, runtimeId, focusedId)?.sawAssistantPayload)
  )

  const dot = useStoreSelector(
    $sessionDotStateById,
    dots => (focusedId && dots[focusedId]) || (runtimeId && dots[runtimeId]) || undefined
  )

  const toolOwner = runtimeId ?? focusedId

  const hasTool = useStoreSelector($toolProgress, progress =>
    Boolean(toolOwner && Object.keys(progress).some(key => key.startsWith(`${toolOwner}\u0000`)))
  )

  const background = useStoreSelector($delegatingSessionIds, delegating =>
    hasBackgroundWork(dot, delegating, [focusedId, runtimeId])
  )

  const stalled = dot === 'stalled'
  const needs = needsInput || dot === 'needs-input' || stateNeedsInput
  const acting = stateBusy && (stateSawPayload || hasTool)
  const idleLane = !needs && !stalled && !background
  const working = idleLane && (acting || (dot === 'working' && !stateBusy))
  const thinking = idleLane && !working && (stateBusy || dot === 'working')

  return useDebouncedOverviewStatus({
    background,
    needsInput: needs,
    reachable: gatewayOpen && reachable,
    stalled,
    thinking,
    working
  })
}

function focusReviewTarget() {
  const target = REVIEW_TARGETS.map(selector => document.querySelector<HTMLElement>(selector)).find(Boolean)

  if (!target) {
    return
  }

  target.scrollIntoView?.({ block: 'nearest' })

  const focusable =
    target.matches('a, button, input, select, textarea, [tabindex]')
      ? target
      : target.querySelector<HTMLElement>('a, button, input, select, textarea, [tabindex]:not([tabindex="-1"])')

  focusable?.focus()
}

function useRoutineToggle(connectionId: null | string | undefined, profile: null | string | undefined) {
  const { t } = useI18n()
  const [pending, setPending] = useState<ReadonlySet<string>>(() => new Set())

  const mark = (key: string, on: boolean) =>
    setPending(current => {
      if (current.has(key) === on) {
        return current
      }

      const next = new Set(current)

      if (on) {
        next.add(key)
      } else {
        next.delete(key)
      }

      return next
    })

  const toggle = async (job: CronJob) => {
    const targetProfile = job.profile ?? profile ?? 'default'
    const key = `${targetProfile}\u0000${job.id}`
    const paused = routinePaused(job)
    const scope = { connectionId: connectionId ?? null, profile: targetProfile }
    // Re-read the same list the pane was built from, not just this agent's slice, or a toggle
    // would drop every other agent's routines from the shared snapshot.
    const listProfile = getCronJobsSnapshotScope().split('\u0000')[1] || 'all'

    mark(key, true)

    try {
      await mutateAndRefreshCronJobs(listProfile, () =>
        paused ? resumeCronJob(job.id, scope) : pauseCronJob(job.id, scope)
      )
    } catch (error) {
      notifyError(error, t.cron.failedUpdate)
    } finally {
      mark(key, false)
    }
  }

  return { pending, toggle }
}

/** The side panel's Overview pane (Figma M0/M1/M5/M6 & 3175:11109): the current chat's agent or
 *  group chat, anything that needs the user, its routines/members, purpose, and the files it made. */
export function OverviewPane() {
  if (!usePaneVisible()) {
    return null
  }

  return <OverviewPaneHost />
}

function OverviewPaneHost() {
  const activeContribution = useStore($activeOverviewContribution)

  if (activeContribution) {
    return <ContribRender render={activeContribution.render} />
  }

  return <OverviewPaneContent />
}

const NO_SESSIONS: SessionInfo[] = []

/** The name and orb the sidebar row shows for this chat's agent (Bot Mode title, display name, the
 *  machine its artwork is stored under), never a hard-coded default. A draft with no pinned machine
 *  belongs to the one in front, as the conversation header reads it. The profile list describes the
 *  machine in front only: another machine's agent reads neutrally until its own roster arrives,
 *  never as a same-named local profile. */
function useOverviewAgent(connectionId: string | undefined, sessionId: null | string, profile: null | string) {
  const agentLabel = useAgentLabel()
  const { agents, owner } = useSimplifiedAgents(NO_SESSIONS)
  const name = profile || 'default'
  const machine = machineOrderKey(connectionId ?? (sessionId ? undefined : owner))
  const agent = agents.find(item => item.profile === name && machineOrderKey(item.connectionId) === machine)
  const inFront = !connectionId || machine === machineOrderKey(owner)
  const fallback = inFront ? agentLabel(name) : defaultAgentDisplayName(name)

  return { name: agent?.label ?? fallback, orbConnectionId: agent?.connectionId ?? connectionId }
}

function preserveRoutineSwitchFocus(toggle: HTMLButtonElement | null) {
  if (!toggle) {
    return
  }

  return () => {
    const doc = toggle.ownerDocument
    if (doc.activeElement !== toggle) {
      return
    }

    const details = toggle.parentElement?.querySelector<HTMLButtonElement>('.portal-overview-row-main')
    // Wait for the commit so unmounting an entire row never steals focus.
    queueMicrotask(() => {
      if (!toggle.isConnected && details?.isConnected && doc.activeElement === doc.body) {
        details.focus({ preventScroll: true })
      }
    })
  }
}

interface OverviewRoutinesSectionProps {
  authFailed: boolean
  canCreate: boolean
  connectionId: null | string
  failed: boolean
  onCreate: () => void
  onOpen: (job: CronJob) => void
  onOpenPage: () => void
  onToggle: (job: CronJob) => void
  pending: ReadonlySet<string>
  profile: null | string
  routines: readonly CronJob[]
}

function OverviewRoutinesSection({
  authFailed,
  canCreate,
  connectionId,
  failed,
  onCreate,
  onOpen,
  onOpenPage,
  onToggle,
  pending,
  profile,
  routines
}: OverviewRoutinesSectionProps) {
  const { t } = useI18n()
  const ownerKey = `${normalizeRoutineConnectionId(connectionId) ?? ''}\u0000${profile ?? ''}`

  const { retry, retrying: retryingHere } = useRoutinesLoadRetry(ownerKey, async () => {
    const { refreshError, stale } = await refreshCronJobs(sidebarProfileForScope($sessionListProfileScope.get()))

    if (!stale && refreshError) {
      throw refreshError
    }
  })

  const showFailure = failed || (retryingHere !== null && routines.length === 0)
  const showAuthFailure = failed ? authFailed : retryingHere === 'auth'

  return (
    <section className="portal-overview-section" data-section="routines">
      <h3 className="portal-overview-section-label portal-overview-routines-label">
        <button className="portal-overview-heading-link" onClick={onOpenPage} type="button">
          Routines
          <span aria-hidden className="portal-overview-chevron">
            ›
          </span>
        </button>
        {canCreate && !showFailure && (
          <Tip label={t.cron.newCron}>
            <button aria-label={t.cron.newCron} className="portal-overview-add" onClick={onCreate} type="button">
              <Plus aria-hidden />
            </button>
          </Tip>
        )}
      </h3>
      <div className="portal-overview-card">
        {showFailure ? (
          <div className="portal-overview-routines-empty" role="alert">
            <p className="portal-overview-empty">{showAuthFailure ? t.boot.failure.remoteTitle : t.cron.failedLoad}</p>
            <button
              className="portal-overview-new-routine"
              disabled={retryingHere !== null}
              onClick={() => void retry(authFailed)}
              type="button"
            >
              {showAuthFailure ? t.prompts.reconnect : t.common.retry}
            </button>
          </div>
        ) : routines.length === 0 ? (
          canCreate ? (
            <div className="portal-overview-routines-empty">
              <p className="portal-overview-empty">{t.cron.emptyTitleNew}</p>
              <button className="portal-overview-new-routine" onClick={onCreate} type="button">
                <Plus aria-hidden />
                {t.cron.newCron}
              </button>
            </div>
          ) : (
            <p className="portal-overview-empty">{t.cron.emptyTitleNew}</p>
          )
        ) : (
          routines.map(job => {
            const paused = routinePaused(job)
            const key = `${job.profile ?? profile ?? 'default'}\u0000${job.id}`

            return (
              <div className="portal-overview-row" key={key}>
                <PixelIcon className="portal-overview-row-icon" name="clock" />
                <button className="portal-overview-row-main" onClick={() => onOpen(job)} type="button">
                  {routineTitle(job)}
                </button>
                {routineSpent(job) ? (
                  <StatusChip status={routineStatus(job, false)} />
                ) : (
                  <Switch
                    aria-label={`${paused ? 'Enable' : 'Disable'} ${routineTitle(job)}`}
                    checked={!paused}
                    className="portal-overview-switch"
                    disabled={pending.has(key)}
                    onCheckedChange={() => void onToggle(job)}
                    ref={preserveRoutineSwitchFocus}
                    size="xs"
                  />
                )}
              </div>
            )
          })
        )}
      </div>
    </section>
  )
}

function OverviewPaneContent() {
  const advancedChrome = useStore($showsAdvancedChrome)
  const copy = useChatItemsCopy()
  const navigate = useNavigate()
  const focusedId = useStore($focusedStoredSessionId)
  const runtimeId = useStore($activeSessionId)
  const ambientProfile = useStore($activeGatewayProfile)
  const owner = useChatOwner(focusedId)
  const { authFailed: routinesAuthFailed, failed: routinesFailed, jobs: routines } = useAgentRoutinesState(owner)
  const items = useChatItems(focusedId, owner)
  const needs = useNeedsItems(runtimeId, focusedId)
  const status = useAgentStatus(owner.connectionId, runtimeId, focusedId, needs.length > 0)
  const { pending, toggle } = useRoutineToggle(owner.connectionId, owner.profile)
  const profile = owner.profile ?? ambientProfile
  const { name, orbConnectionId } = useOverviewAgent(owner.connectionId, focusedId, profile)
  const [itemFilter, setItemFilter] = useState<'all' | 'artifacts' | 'files' | 'links'>('all')

  const openRoutine = (job: (typeof routines)[number]) => {
    selectRoutine(refOf({ ...job, profile: job.profile ?? profile ?? 'default' }))
    navigate(CRON_ROUTE)
  }

  /** The Routines page creates on this window's machine. A bot whose owner is another machine
   *  therefore offers no New routine here: its sheet would write to the wrong backend. */
  const canCreateRoutine = normalizeRoutineConnectionId(owner.connectionId) === activeGatewayConnectionId()

  /** New routine starts the Routines page's own create sheet for this chat's agent, then lands on
   *  Routines: the sheet is the one place a routine is made, exactly as an agent's page opens it. */
  const createRoutine = () => {
    openRoutineSheet({ mode: 'create', profile: profile ?? null })
    void navigate(CRON_ROUTE)
  }

  const itemRows = [
    ...items.artifacts.map(artifact => ({
      icon: ARTIFACT_ICONS[artifact.kind],
      key: `artifact:${artifact.id}`,
      kind: 'artifacts' as const,
      meta: `${artifact.kind} · v${artifact.versions.length}`,
      onOpen: () => openPreview(artifactPreviewTarget(artifact)),
      reveal: null,
      title: artifact.title
    })),
    ...items.files.map(item => ({
      icon: (item.kind === 'image' ? 'image' : 'file') as PixelIconName,
      key: `item:${item.id}`,
      kind: 'files' as const,
      meta: itemType(item),
      onOpen: () => void openItemPreview(item),
      reveal: <ShowItemInFolder chat={items.chat} item={item} />,
      title: item.label
    })),
    ...items.links.map(item => ({
      icon: 'globe' as PixelIconName,
      key: `item:${item.id}`,
      kind: 'links' as const,
      meta: itemType(item),
      onOpen: () => openExternalLink(item.href),
      reveal: null,
      title: item.label
    }))
  ]

  const itemKinds = [
    items.artifacts.length > 0 && { count: items.artifacts.length, id: 'artifacts' as const, label: copy.tabs.artifacts },
    items.files.length > 0 && { count: items.files.length, id: 'files' as const, label: copy.tabs.files },
    items.links.length > 0 && { count: items.links.length, id: 'links' as const, label: copy.tabs.web }
  ].filter((entry): entry is { count: number; id: 'artifacts' | 'files' | 'links'; label: string } => Boolean(entry))

  const activeFilter = itemFilter !== 'all' && itemKinds.some(kind => kind.id === itemFilter) ? itemFilter : 'all'
  const visibleItems = activeFilter === 'all' ? itemRows : itemRows.filter(row => row.kind === activeFilter)

  return (
    <section
      aria-label="Overview"
      className="portal-overview"
      // Simple mode draws no zone header above the overview-only side panel, so the pane gets a
      // thin drag band at its top edge; Advanced already has the strip's drag band above it.
      data-top-drag={advancedChrome ? undefined : ''}
    >
      <div className="portal-overview-inner">
        <header className="portal-overview-agent" data-section="agent">
          <span className="portal-overview-orb">
            <AgentOrb
              className="portal-overview-orb-tile"
              connectionId={orbConnectionId}
              profile={profile}
              size={88}
            />
          </span>
          <h2 className="portal-overview-name">{name}</h2>
          <p aria-live="polite" className="portal-overview-status">
            <span aria-hidden className="portal-overview-status-dot" data-status={status} />
            <span className="portal-overview-status-word" data-status={status}>
              {OVERVIEW_STATUS_LABELS[status]}
            </span>
          </p>
        </header>

        {needs.length > 0 && (
          <section className="portal-overview-section" data-section="needs">
            <h3 className="portal-overview-section-label">Needs you</h3>
            <div className="portal-overview-needs">
              {needs.map(item => (
                <div className="portal-overview-need" key={item.key}>
                  <PixelIcon className="portal-overview-need-icon" name="warning-diamond" />
                  <span className="portal-overview-need-label">{item.label}</span>
                  <button className="portal-overview-review" onClick={focusReviewTarget} type="button">
                    Review
                  </button>
                </div>
              ))}
            </div>
          </section>
        )}

        <OverviewAgentScreen connectionId={owner.connectionId ?? null} profile={profile || 'default'} />

        <OverviewRoutinesSection
          authFailed={routinesAuthFailed}
          canCreate={canCreateRoutine}
          connectionId={owner.connectionId ?? null}
          failed={routinesFailed}
          onCreate={createRoutine}
          onOpen={openRoutine}
          onOpenPage={() => navigate(CRON_ROUTE)}
          onToggle={toggle}
          pending={pending}
          profile={profile}
          routines={routines}
        />

        <section className="portal-overview-section" data-section="items">
          <h3 className="portal-overview-section-label">
            <span className="portal-overview-section-title">{copy.pane}</span>
            {itemRows.length > 0 && <span className="portal-overview-count">{itemRows.length}</span>}
          </h3>
          {itemKinds.length > 1 && (
            <div aria-label={copy.tabsLabel} className="portal-overview-item-filters" role="group">
              <button
                aria-pressed={activeFilter === 'all'}
                className="portal-overview-filter-chip"
                onClick={() => setItemFilter('all')}
                type="button"
              >
                {copy.tabs.all}
              </button>
              {itemKinds.map(kind => (
                <button
                  aria-pressed={activeFilter === kind.id}
                  className="portal-overview-filter-chip"
                  key={kind.id}
                  onClick={() => setItemFilter(kind.id)}
                  type="button"
                >
                  {kind.label} <span>{kind.count}</span>
                </button>
              ))}
            </div>
          )}
          <div className="portal-overview-card">
            {visibleItems.length === 0 ? (
              <p className="portal-overview-empty">Files from this chat show up here</p>
            ) : (
              visibleItems.map(row => (
                <div className="flex items-center" key={row.key}>
                  <button className="portal-overview-row min-w-0 flex-1" onClick={row.onOpen} type="button">
                    <PixelIcon className="portal-overview-row-icon" name={row.icon} />
                    <span className="portal-overview-row-title">{row.title}</span>
                    <span className="portal-overview-row-meta">{row.meta}</span>
                  </button>
                  {row.reveal}
                </div>
              ))
            )}
          </div>
        </section>
      </div>
    </section>
  )
}

/** The row's short kind tag: the file extension where it has one, else its kind. */
function itemType(item: { kind: string; value: string }): string {
  if (item.kind === 'link') {
    return 'LINK'
  }

  const path = item.value.split(/[?#]/)[0] ?? ''
  const extension = /\.([a-z0-9]{1,5})$/i.exec(path)?.[1]

  return (extension ?? item.kind).toUpperCase()
}
