import './messaging.css'

import { useStore } from '@nanostores/react'
import type * as React from 'react'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { useSearchParams } from 'react-router'

import { PageLoader } from '@/components/page-loader'
import { StatusDot, type StatusTone } from '@/components/status-dot'
import { Alert, AlertDescription } from '@/components/ui/alert'
import { Button } from '@/components/ui/button'
import { ConfirmDialog } from '@/components/ui/confirm-dialog'
import { Dialog, DialogContent, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { DisclosureCaret } from '@/components/ui/disclosure-caret'
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger } from '@/components/ui/dropdown-menu'
import { ErrorBanner } from '@/components/ui/error-state'
import { Input } from '@/components/ui/input'
import { SearchField } from '@/components/ui/search-field'
import { Skeleton } from '@/components/ui/skeleton'
import { Switch } from '@/components/ui/switch'
import { ResponsiveTabs } from '@/components/ui/tab-dropdown'
import { Tip } from '@/components/ui/tooltip'
import type { ProfileScope } from '@/hermes'
import {
  approvePairing,
  getMessagingPlatforms,
  getPairing,
  type MessagingCatalogPlatform,
  type MessagingEnvVarInfo,
  type MessagingPlatformInfo,
  type MessagingPlatformUpdate,
  type MessagingPlatformUpdateResponse,
  type PairingUser,
  preflightTeamsConfig,
  revokePairing,
  type TeamsChecklistItem,
  type TeamsPreflightChecklist,
  type TelegramOnboardingApplyResponse,
  updateMessagingPlatform
} from '@/hermes'
import { type Translations, useI18n } from '@/i18n'
import { openExternalLink } from '@/lib/external-link'
import { AlertTriangle, ExternalLink, RefreshCw, Save, Trash2 } from '@/lib/icons'
import { platformStatusTone } from '@/lib/platform-status'
import { normalize } from '@/lib/text'
import { cn } from '@/lib/utils'
import { $activeConnectionId } from '@/store/connections'
import { $changeEventsAvailable, $pairingChangeTick, $platformsChangeTick } from '@/store/live-sync'
import { notify, notifyError } from '@/store/notifications'
import { $settingsRequestProfile } from '@/store/settings-scope'
import { usePortalShell } from '@/store/shell-variant'
import { $gatewayRestarting, runGatewayRestart, watchGatewayRestartOutcome } from '@/store/system-actions'

import { useRefreshHotkey } from '../hooks/use-refresh-hotkey'
import { useRouteEnumParam } from '../hooks/use-route-enum-param'
import { DetailColumn, ListColumn, MasterDetail } from '../master-detail'
import { usePageFrameCopy } from '../overlays/page-frame-copy'
import { PageSearchShell, PageStickyControls } from '../page-search-shell'
import { CREDENTIAL_CONTROL_CLASS } from '../settings/credential-key-ui'
import { credentialPreview } from '../settings/helpers'
import { ListRow } from '../settings/primitives'
import { SettingsProfileScope, useSettingsOwner } from '../settings/profile-scope'
import { SettingsAddRow, SettingsCard, SettingsGroup } from '../settings/settings-card'
import { useSettingsPagesCopy } from '../settings/settings-pages-copy'
import type { SetStatusbarItemGroup } from '../shell/statusbar-controls'

import { AllowlistField } from './allowlist-field'
import {
  type CatalogInstallHandlers,
  CatalogPlatformDetail,
  CatalogPlatformList,
  catalogRowId,
  catalogRowsWithKept,
  visibleCatalogRows
} from './catalog-platforms'
import { appliedLive, needsCredentials, optimisticToggleState, restartPendingAfter, restartReason } from './live-apply'
import { PlatformAvatar } from './platform-icon'
import { RelayLinkSetup } from './relay-link'
import { TelegramQrSetup } from './telegram-qr-setup'

interface MessagingViewProps extends React.ComponentProps<'section'> {
  /** Mounted inside Capabilities' Messaging tab: suppress the duplicate page header. */
  embedded?: boolean
  setStatusbarItemGroup?: SetStatusbarItemGroup
}

type EditMap = Record<string, Record<string, string>>

const PILL_TONE: Record<StatusTone, string> = {
  good: 'bg-primary/10 text-primary',
  muted: 'bg-muted text-muted-foreground',
  warn: 'bg-amber-500/10 text-amber-600 dark:text-amber-300',
  bad: 'bg-destructive/10 text-destructive'
}

const stateLabel = (state: null | string | undefined, m: Translations['messaging']) =>
  state ? m.states[state] || state.replace(/_/g, ' ') : m.unknown

// Filter order: what needs you first, then what's fine, then what's off.
const STATUS_FILTER_ORDER: StatusTone[] = ['bad', 'warn', 'good', 'muted']

function platformMatches(platform: MessagingPlatformInfo, tone: 'all' | StatusTone, query: string): boolean {
  const q = normalize(query)

  return (
    (tone === 'all' || platformStatusTone(platform) === tone) &&
    (!q ||
      [platform.id, platform.name, platform.description, platform.state]
        .filter(Boolean)
        .some(value => String(value).toLowerCase().includes(q)))
  )
}

const trimEdits = (edits: Record<string, string>): Record<string, string> =>
  Object.fromEntries(
    Object.entries(edits)
      .map(([k, v]) => [k, v.trim()])
      .filter(([, v]) => v)
  )

/** A saved allowlist emptied in its editor is a clear: trimEdits alone reads "" as untouched. */
function platformChanges(platform: MessagingPlatformInfo, draft: Record<string, string>): MessagingPlatformUpdate {
  const env = trimEdits(draft)

  const clearEnv = platform.env_vars
    .filter(field => field.is_list && field.is_set && draft[field.key]?.trim() === '')
    .map(field => field.key)

  return clearEnv.length ? { env, clear_env: clearEnv } : { env }
}

const hasChanges = (update: MessagingPlatformUpdate) =>
  Object.keys(update.env || {}).length + (update.clear_env?.length ?? 0) > 0

/** Stable row identity: a user id is only unique within its platform. */
const pairingKey = (user: PairingUser) => `${user.platform}:${user.user_id}`

const pairingLabel = (user: PairingUser) => user.user_name || user.user_id

/** Group pairing rows by platform id so a detail pane can slice its own. */
function byPlatform(rows: PairingUser[]): Record<string, PairingUser[]> {
  const grouped: Record<string, PairingUser[]> = {}

  for (const row of rows) {
    ;(grouped[row.platform] ||= []).push(row)
  }

  return grouped
}

const FIELD_COPY: Record<string, { advanced?: boolean }> = {
  TELEGRAM_PROXY: { advanced: true },
  DISCORD_REPLY_TO_MODE: { advanced: true },
  DISCORD_ALLOW_ALL_USERS: { advanced: true },
  DISCORD_HOME_CHANNEL: { advanced: true },
  DISCORD_HOME_CHANNEL_NAME: { advanced: true },
  BLUEBUBBLES_ALLOW_ALL_USERS: { advanced: true },
  MATTERMOST_ALLOW_ALL_USERS: { advanced: true },
  MATTERMOST_HOME_CHANNEL: { advanced: true },
  QQ_ALLOW_ALL_USERS: { advanced: true },
  QQBOT_HOME_CHANNEL: { advanced: true },
  QQBOT_HOME_CHANNEL_NAME: { advanced: true },
  WHATSAPP_ENABLED: { advanced: true },
  WHATSAPP_MODE: { advanced: true }
}

function fieldCopy(field: MessagingEnvVarInfo, m: Translations['messaging']) {
  const copy = FIELD_COPY[field.key] || {}
  const localized = m.fieldCopy[field.key] || {}

  return {
    label: localized.label || field.prompt || field.key,
    help: localized.help || field.description,
    placeholder: localized.placeholder || field.prompt,
    advanced: Boolean(copy.advanced || field.advanced)
  }
}

function RestartNotice({ restarting, onRestart }: { restarting: boolean; onRestart: () => void }) {
  const { t } = useI18n()
  const m = t.messaging

  return (
    <Alert variant="warning">
      <AlertTriangle />
      <AlertDescription className="flex flex-wrap items-center justify-between gap-2">
        <span>{m.restartNeeded}</span>
        <Button disabled={restarting} onClick={onRestart} size="sm" variant="secondary">
          <RefreshCw className={restarting ? 'animate-spin' : undefined} />
          {restarting ? m.restarting : m.restartNow}
        </Button>
      </AlertDescription>
    </Alert>
  )
}

interface AgentMessagingProps extends React.ComponentProps<'section'> {
  /** Null while the first read is in flight. */
  platforms: MessagingPlatformInfo[] | null
  pendingByPlatform: Record<string, PairingUser[]>
  selected: MessagingPlatformInfo | null
  onSelectPlatform: (id: string) => void
  restartNotice: React.ReactNode
  platformContent: React.ReactNode
  platformActions: React.ReactNode
  revokeDialog: React.ReactNode
}

/** Agent › Settings › Messaging (Figma 895:17703): the channels this agent is set up on as one list
 *  card ending in "+ Add channel", which offers the rest; each row opens the platform's full editor. */
function AgentMessaging({
  platforms,
  pendingByPlatform,
  selected,
  onSelectPlatform,
  restartNotice,
  platformContent,
  platformActions,
  revokeDialog,
  ...props
}: AgentMessagingProps) {
  const { t } = useI18n()
  const m = t.messaging
  const pages = useSettingsPagesCopy()
  const [routeSearch] = useSearchParams()
  const [dialogOpen, setDialogOpen] = useState(routeSearch.has('platform'))
  const channels = platforms?.filter(platform => platform.configured) ?? []
  const available = platforms?.filter(platform => !platform.configured) ?? []

  const edit = (id: string) => {
    onSelectPlatform(id)
    setDialogOpen(true)
  }

  return (
    <section {...props} className={cn(props.className, 'agent-messaging')}>
      {!platforms ? (
        <PageLoader label={m.loading} />
      ) : (
        <>
          {!dialogOpen && restartNotice}
          <SettingsGroup description={pages.messaging.channelsDesc} title={pages.messaging.channels}>
            <SettingsCard>
              {channels.map(platform => (
                <AgentChannelRow
                  key={platform.id}
                  onEdit={() => edit(platform.id)}
                  pending={pendingByPlatform[platform.id]?.length ?? 0}
                  platform={platform}
                />
              ))}
              {available.length > 0 && (
                <DropdownMenu>
                  <DropdownMenuTrigger asChild>
                    <SettingsAddRow>{pages.messaging.addChannel}</SettingsAddRow>
                  </DropdownMenuTrigger>
                  <DropdownMenuContent align="start" className="max-h-80 overflow-y-auto">
                    {available.map(platform => (
                      <DropdownMenuItem key={platform.id} onSelect={() => edit(platform.id)}>
                        <PlatformAvatar platformId={platform.id} platformName={platform.name} />
                        {platform.name}
                      </DropdownMenuItem>
                    ))}
                  </DropdownMenuContent>
                </DropdownMenu>
              )}
            </SettingsCard>
          </SettingsGroup>
        </>
      )}
      <Dialog onOpenChange={setDialogOpen} open={dialogOpen && Boolean(selected)}>
        <DialogContent className="max-w-2xl">
          <DialogHeader className="sr-only">
            <DialogTitle>{selected?.name}</DialogTitle>
          </DialogHeader>
          <div className="grid gap-6">{platformContent}</div>
          {platformActions}
        </DialogContent>
      </Dialog>
      {revokeDialog}
    </section>
  )
}

const CHANNEL_STATUS_CLASS: Record<StatusTone, string> = {
  good: 'text-(--ui-green)',
  warn: 'text-(--ui-yellow)',
  bad: 'text-destructive',
  muted: 'text-(--ui-text-tertiary)'
}

interface AgentChannelRowProps {
  platform: MessagingPlatformInfo
  pending: number
  onEdit: () => void
}

/** Name, home channel (or pending pairing requests), status, and Manage — Reconnect when it failed. */
function AgentChannelRow({ platform, pending, onEdit }: AgentChannelRowProps) {
  const { t } = useI18n()
  const m = t.messaging
  const pages = useSettingsPagesCopy()
  const tone = platformStatusTone(platform)
  const detail = pending > 0 ? m.pendingRequests(pending) : platform.home_channel?.name

  return (
    <div className="agent-messaging-row">
      <PlatformAvatar platformId={platform.id} platformName={platform.name} />
      <div className="min-w-0 flex-1">
        <p className="agent-messaging-name">{platform.name}</p>
        {detail && <p className={cn('agent-messaging-detail', pending > 0 && 'text-(--ui-yellow)')}>{detail}</p>}
      </div>
      <span className={cn('agent-messaging-status', CHANNEL_STATUS_CLASS[tone])}>
        <StatusDot className={tone === 'good' ? 'bg-(--ui-green)' : undefined} tone={tone} />
        {stateLabel(platform.state, m)}
      </span>
      <Button
        aria-label={`${tone === 'bad' ? pages.messaging.reconnect : pages.messaging.manage}: ${platform.name}`}
        onClick={onEdit}
        size="sm"
        variant={tone === 'bad' ? 'default' : 'outline'}
      >
        {tone === 'bad' ? pages.messaging.reconnect : pages.messaging.manage}
      </Button>
    </div>
  )
}

export function MessagingView({ embedded = false, setStatusbarItemGroup: _setStatusbarItemGroup, ...props }: MessagingViewProps) {
  const { t } = useI18n()
  const frame = usePageFrameCopy()
  const m = t.messaging
  // Shared settings "Applies to" scope, request-shaped (undefined → follow
  // the active profile; the API helpers treat null as "target primary").
  const requestedProfile = useStore($settingsRequestProfile)
  const pinnedOwner = useSettingsOwner()
  const portal = usePortalShell()
  const agentLayout = portal && Boolean(pinnedOwner) && !embedded
  const scopeProfile = pinnedOwner ?? requestedProfile
  // An agent page restarts (and watches) its pinned machine + profile owner; classic keeps the active one.
  const restartScope = pinnedOwner
  const [platforms, setPlatforms] = useState<MessagingPlatformInfo[] | null>(null)
  // Catalog platforms this profile has not installed: picking one installs it, then its card takes over.
  const [available, setAvailable] = useState<MessagingCatalogPlatform[]>([])
  // A catalog row stays listed only while this page's install of it runs: the plugin lands on disk (and the
  // platforms.changed refresh drops the row) before the install call returns with the card to open. A row
  // installed elsewhere (background default install, another terminal) leaves with the refreshed list.
  const [keptCatalog, setKeptCatalog] = useState<MessagingCatalogPlatform | null>(null)
  // A saved credential/toggle only takes effect on the next gateway start, so a
  // vanishing toast is not enough: the page keeps a banner up until a restart
  // actually happens (dashboard parity). Cleared on a completed restart.
  const [restartNeeded, setRestartNeeded] = useState(false)
  // Platforms whose last save the running gateway could not apply (see restartPendingAfter).
  const [restartPlatforms, setRestartPlatforms] = useState<ReadonlySet<string>>(() => new Set())
  const gatewayRestarting = useStore($gatewayRestarting)

  const [pairing, setPairing] = useState<{ approved: PairingUser[]; pending: PairingUser[] }>({
    approved: [],
    pending: []
  })

  const [approving, setApproving] = useState<null | string>(null)
  const [pendingRevoke, setPendingRevoke] = useState<null | PairingUser>(null)
  const [edits, setEdits] = useState<EditMap>({})
  const [query, setQuery] = useState('')
  const [statusFilter, setStatusFilter] = useState<'all' | StatusTone>('all')
  const [refreshing, setRefreshing] = useState(false)
  const [saving, setSaving] = useState<string | null>(null)

  const platformIds = useMemo(() => {
    const catalogIds = catalogRowsWithKept(available, keptCatalog).map(catalogRowId)

    return [...(platforms?.map(p => p.id) ?? []), ...new Set(catalogIds)]
  }, [available, keptCatalog, platforms])

  const [selectedId, setSelectedId] = useRouteEnumParam('platform', platformIds, platformIds[0] ?? '')

  const restartGatewayNow = useCallback(async () => {
    // runGatewayRestart never rejects: it toasts the failure and settles the
    // statusbar indicator; the banner stays if the restart did not complete.
    const ok = await runGatewayRestart(restartScope)

    if (ok) {
      setRestartNeeded(false)
      setRestartPlatforms(new Set())
      window.setTimeout(() => void refreshPlatformsRef.current(true), 4000)
    }
  }, [restartScope])

  // The running gateway applied the save itself (any profile): no restart banner; re-read status once
  // the adapter had a moment to connect. Only a gateway that could not (or an older one) needs a restart.
  const settleAfterUpdate = useCallback((platformId: string, result: MessagingPlatformUpdateResponse) => {
    setRestartPlatforms(pending => restartPendingAfter(pending, platformId, result))

    if (appliedLive(result)) {
      window.setTimeout(() => void refreshPlatformsRef.current(true), 4000)
    }
  }, [])

  // The scope each in-flight fetch was issued for. A→B: A's request can resolve
  // AFTER the switch and repaint A's platforms/env snapshot (its redacted
  // Telegram token included) under B until B's own response lands (#96542).
  // A response whose scope is no longer the rendered one is dropped.
  const scopeRef = useRef(scopeProfile)

  scopeRef.current = scopeProfile

  const refreshPlatforms = useCallback(
    async (silent = false) => {
      if (!silent) {
        setRefreshing(true)
      }

      try {
        const result = await getMessagingPlatforms(scopeProfile)

        if (scopeRef.current === scopeProfile) {
          setPlatforms(result.platforms)
          setAvailable(result.available ?? [])
        }
      } catch (err) {
        if (!silent) {
          notifyError(err, m.loadFailed)
        }
      } finally {
        if (!silent) {
          setRefreshing(false)
        }
      }
    },
    [m, scopeProfile]
  )

  // Latest-callback ref: the deferred post-restart refresh must not capture a
  // stale scope closure from before a profile switch.
  const refreshPlatformsRef = useRef(refreshPlatforms)

  refreshPlatformsRef.current = refreshPlatforms

  // Pairing has its own signal. platforms.changed tracks connect/disconnect
  // health via gateway_state.json, which a new pairing request never moves —
  // riding it would leave a pending row invisible until something unrelated
  // reconnected. Failures stay silent: an older backend without the endpoint
  // should show no rows, not an error banner over a working page.
  const refreshPairing = useCallback(async () => {
    try {
      const result = await getPairing(scopeProfile)

      if (scopeRef.current === scopeProfile) {
        setPairing({ approved: result.approved ?? [], pending: result.pending ?? [] })
      }
    } catch {
      // Leave the last known rows in place rather than blanking them.
    }
  }, [scopeProfile])

  const refreshAll = useCallback(
    async (silent = false) => {
      await Promise.all([refreshPlatforms(silent), refreshPairing()])
    },
    [refreshPairing, refreshPlatforms]
  )

  useRefreshHotkey(() => void refreshAll())

  useEffect(() => {
    void refreshAll()
  }, [refreshAll])

  // Scope switch: the mounted list still shows the PREVIOUS profile's
  // platforms/pairing while the new fetch is in flight — blank it so stale
  // rows can't be toggled against the wrong backend. This must run during
  // render, not in an effect: passive effects fire after paint, and that
  // first painted frame would show the previous profile's credential
  // placeholders (e.g. a redacted Telegram token) under the new profile's
  // scope for the ~1s until the fetch lands (#96542). Setting state during
  // render makes React throw the stale frame away before it reaches the
  // screen.
  const [prevScope, setPrevScope] = useState(scopeProfile)

  if (prevScope !== scopeProfile) {
    setPrevScope(scopeProfile)
    setPlatforms(null)
    setAvailable([])
    setKeptCatalog(null)
    setPairing({ approved: [], pending: [] })
    setEdits({})
  }

  const changeEventsAvailable = useStore($changeEventsAvailable)
  const platformsChangeTick = useStore($platformsChangeTick)
  const pairingChangeTick = useStore($pairingChangeTick)

  // A new pending request (or a grant from another surface) moves the pairing
  // store on disk; the change watcher turns that into pairing.changed.
  useEffect(() => {
    if (!changeEventsAvailable || pairingChangeTick === 0 || document.hidden) {
      return
    }

    void refreshPairing()
  }, [changeEventsAvailable, pairingChangeTick, refreshPairing])

  // Connection status updates without a manual "check" click. platforms.changed
  // (the gateway persisting connect/disconnect/health to gateway_state.json)
  // drives the refresh on event-capable backends — no timer; older backends
  // keep the legacy visible-tab poll.
  useEffect(() => {
    if (!changeEventsAvailable || platformsChangeTick === 0 || document.hidden) {
      return
    }

    void refreshPlatforms(true)
  }, [changeEventsAvailable, platformsChangeTick, refreshPlatforms])

  useEffect(() => {
    if (changeEventsAvailable) {
      return
    }

    let cancelled = false

    function tick() {
      if (cancelled || document.hidden) {
        return
      }

      void refreshAll(true)
    }

    const id = window.setInterval(tick, 6000)

    return () => {
      cancelled = true
      window.clearInterval(id)
    }
  }, [changeEventsAvailable, refreshAll])

  const selectedCatalog = useMemo(
    () =>
      catalogRowsWithKept(available, keptCatalog).find(row => catalogRowId(row) === selectedId) ?? null,
    [available, keptCatalog, selectedId]
  )

  const selected = useMemo(() => {
    if (!platforms || selectedCatalog) {
      return null
    }

    return platforms.find(platform => platform.id === selectedId) || platforms[0] || null
  }, [platforms, selectedCatalog, selectedId])

  const pendingByPlatform = useMemo(() => byPlatform(pairing.pending), [pairing.pending])
  const approvedByPlatform = useMemo(() => byPlatform(pairing.approved), [pairing.approved])

  // Only tones some platform is actually in get a tab; a filter whose last
  // platform changed state falls back to All instead of an empty list.
  const presentTones = useMemo(
    () => STATUS_FILTER_ORDER.filter(tone => platforms?.some(platform => platformStatusTone(platform) === tone)),
    [platforms]
  )

  const activeStatusFilter = statusFilter !== 'all' && presentTones.includes(statusFilter) ? statusFilter : 'all'

  const visiblePlatforms = useMemo(
    () => platforms?.filter(platform => platformMatches(platform, activeStatusFilter, query)) ?? [],
    [activeStatusFilter, platforms, query]
  )

  const visibleAvailable = useMemo(
    () => visibleCatalogRows(available, query, activeStatusFilter),
    [activeStatusFilter, available, query]
  )

  // An install from this page: re-read the list (the plugin's card replaces its catalog row) and open
  // the card it registered, whose credential form is what the user picked the row for. Only while the
  // page still shows that row under the same profile: a newer pick, a profile switch or leaving
  // Messaging wins over an install that finishes late. One owner object per mount, updated in place, so
  // the unmount below marks the very object a late completion reads.
  const ownerRef = useRef({ mounted: true, profile: scopeProfile, selectedId })
  ownerRef.current.profile = scopeProfile
  ownerRef.current.selectedId = selectedId
  useEffect(() => {
    const owner = ownerRef.current
    owner.mounted = true

    return () => {
      owner.mounted = false
    }
  }, [])

  const catalogInstall: CatalogInstallHandlers = {
    onInstallStart: row => setKeptCatalog(row),
    onInstallEnd: row => setKeptCatalog(kept => (kept?.name === row.name ? null : kept)),
    onInstalled: async (row, platformIdsAdded, profile) => {
      const samePage = () => ownerRef.current.mounted && ownerRef.current.profile === profile

      if (!samePage()) {
        return
      }

      await refreshPlatforms(true)

      if (platformIdsAdded[0] && samePage() && ownerRef.current.selectedId === catalogRowId(row)) {
        setSelectedId(platformIdsAdded[0])
      }
    }
  }

  // Picking a filter moves the detail pane into it. Only on that click: a
  // platform that leaves the filter because you just enabled it stays open.
  function handleStatusFilter(next: 'all' | StatusTone) {
    setStatusFilter(next)

    if (selected && !platformMatches(selected, next, query)) {
      const first = platforms?.find(platform => platformMatches(platform, next, query))

      if (first) {
        setSelectedId(first.id)
      }
    }
  }

  async function handleToggle(platform: MessagingPlatformInfo, enabled: boolean) {
    setSaving(`enabled:${platform.id}`)

    try {
      const result = await updateMessagingPlatform(platform.id, { enabled }, scopeProfile)
      setPlatforms(
        current =>
          current?.map(row =>
            row.id === platform.id
              ? {
                  ...row,
                  enabled,
                  state: optimisticToggleState(enabled, row.configured, result)
                }
              : row
          ) ?? current
      )
      settleAfterUpdate(platform.id, result)
      notify({
        kind: 'success',
        title: enabled ? m.platformEnabled(platform.name) : m.platformDisabled(platform.name),
        message: needsCredentials(result)
          ? m.states.not_configured
          : appliedLive(result)
            ? m.appliedLive
            : restartReason(result, m.restartToApply)
      })
    } catch (err) {
      notifyError(err, m.failedUpdate(platform.name))
    } finally {
      setSaving(null)
    }
  }

  async function handleSave(platform: MessagingPlatformInfo) {
    const update = platformChanges(platform, edits[platform.id] || {})

    if (!hasChanges(update)) {
      return
    }

    setSaving(`env:${platform.id}`)

    try {
      const result = await updateMessagingPlatform(platform.id, update, scopeProfile)
      // Refresh before dropping the drafts so list editors re-seed from the saved value, not the old one.
      await refreshPlatforms()
      setEdits(current => ({ ...current, [platform.id]: {} }))
      settleAfterUpdate(platform.id, result)
      notify({
        kind: 'success',
        title: m.setupSaved(platform.name),
        message: needsCredentials(result)
          ? m.states.not_configured
          : appliedLive(result)
            ? m.connectingLive
            : restartReason(result, m.restartToReconnect)
      })
    } catch (err) {
      notifyError(err, m.failedSave(platform.name))
    } finally {
      setSaving(null)
    }
  }

  async function handleClear(platform: MessagingPlatformInfo, key: string) {
    setSaving(`clear:${key}`)

    try {
      const result = await updateMessagingPlatform(platform.id, { clear_env: [key] }, scopeProfile)
      setEdits(current => ({
        ...current,
        [platform.id]: {
          ...(current[platform.id] || {}),
          [key]: ''
        }
      }))
      await refreshPlatforms()
      settleAfterUpdate(platform.id, result)
      notify({ kind: 'success', title: m.keyCleared(key), message: m.setupUpdated(platform.name) })
    } catch (err) {
      notifyError(err, m.failedClear(key))
    } finally {
      setSaving(null)
    }
  }

  // QR onboarding wrote the token + allowlist and asked the backend to restart
  // the gateway. restart_started only means the child spawned; watch its exit
  // so a failed restart lands in the banner instead of a silent "stopped".
  async function handleTelegramApplied(result: TelegramOnboardingApplyResponse) {
    await refreshPlatforms(true)

    if (result.restart_started) {
      const connectedBot = result.bot_username ? `${m.states.connected}: @${result.bot_username}` : null

      notify({
        kind: 'success',
        title: m.setupSaved('Telegram'),
        message: [connectedBot, m.telegramQr.savedRestarting].filter(Boolean).join(' · ')
      })
      setRestartNeeded(false)
      const ok = await watchGatewayRestartOutcome(restartScope)

      if (!ok) {
        setRestartNeeded(true)
        notify({
          kind: 'error',
          title: m.restartFailedManual,
          message: m.restartFailedManualDetail,
          action: { label: m.restartAgain, onClick: () => void runGatewayRestart(restartScope) },
          secondaryAction: {
            label: m.openLogs,
            onClick: () => void window.hermesDesktop?.revealLogs?.().catch(() => undefined)
          }
        })
      }

      void refreshPlatforms(true)

      return
    }

    if (result.needs_restart) {
      // Backend could not spawn the restart (or is too old to try): fall back
      // to the app's own restart action, same as the manual-save path.
      await restartGatewayNow()

      if (result.restart_error) {
        notifyError(new Error(result.restart_error), m.telegramQr.savedRestartFailed(`: ${result.restart_error}`))
        setRestartNeeded(true)
      }
    }
  }

  // Approve/revoke paint from a snapshot immediately, then let the
  // authoritative refresh have the last word. A failed write restores the
  // snapshot so the row never silently disappears on an error.
  async function handleApprove(user: PairingUser) {
    if (!user.request_id) {
      return
    }

    const key = pairingKey(user)
    const snapshot = pairing
    setApproving(key)
    setPairing(current => ({
      approved: current.approved,
      pending: current.pending.filter(row => pairingKey(row) !== key)
    }))

    try {
      await approvePairing(user.platform, user.request_id, scopeProfile)
      notify({ kind: 'success', title: m.approvedUser(pairingLabel(user)), message: m.approvedHint })
      await refreshPairing()
    } catch (err) {
      setPairing(snapshot)
      // 429 is the code path's brute-force lockout — a distinct condition the
      // operator can only wait out, so it gets its own message.
      const lockedOut = err instanceof Error && err.message.includes('429')
      notifyError(err, lockedOut ? m.pairingLockedOut : m.failedApprove(pairingLabel(user)))
    } finally {
      setApproving(null)
    }
  }

  // ConfirmDialog owns the pending → done → close beat and shows an inline
  // error when onConfirm throws, so this rethrows instead of swallowing.
  async function handleRevoke(user: PairingUser) {
    const key = pairingKey(user)
    const snapshot = pairing
    setPairing(current => ({
      approved: current.approved.filter(row => pairingKey(row) !== key),
      pending: current.pending
    }))

    try {
      await revokePairing(user.platform, user.user_id, scopeProfile)
      notify({ kind: 'success', title: m.revokedUser(pairingLabel(user)), message: user.platform })
      await refreshPairing()
    } catch (err) {
      setPairing(snapshot)
      throw err
    }
  }

  const platformActions = selected && (
    <PlatformActionBar
      hasEdits={hasChanges(platformChanges(selected, edits[selected.id] || {}))}
      onSave={() => void handleSave(selected)}
      onToggle={enabled => void handleToggle(selected, enabled)}
      platform={selected}
      saving={saving}
    />
  )

  const restartNotice = (restartNeeded || restartPlatforms.size > 0) && (
    <RestartNotice onRestart={() => void restartGatewayNow()} restarting={gatewayRestarting} />
  )

  const platformContent = (
    <MessagingDetailContent
      approvedByPlatform={approvedByPlatform}
      approving={approving}
      catalogInstall={catalogInstall}
      edits={edits}
      onApprove={user => void handleApprove(user)}
      onClear={(platform, key) => void handleClear(platform, key)}
      onEdit={(platformId, key, value) =>
        setEdits(current => ({
          ...current,
          [platformId]: { ...(current[platformId] || {}), [key]: value }
        }))
      }
      onRevoke={setPendingRevoke}
      onTelegramApplied={result => void handleTelegramApplied(result)}
      pendingByPlatform={pendingByPlatform}
      restartNotice={restartNotice}
      saving={saving}
      scopeProfile={scopeProfile}
      selected={selected}
      selectedCatalog={selectedCatalog}
    />
  )

  const revokeDialog = (
    <ConfirmDialog
      busyLabel={m.revoking}
      cancelLabel={t.common.cancel}
      confirmLabel={m.revoke}
      description={pendingRevoke ? m.revokeDesc(pairingLabel(pendingRevoke)) : null}
      destructive
      onClose={() => setPendingRevoke(null)}
      onConfirm={() => (pendingRevoke ? handleRevoke(pendingRevoke) : undefined)}
      open={Boolean(pendingRevoke)}
      title={m.revokeTitle}
    />
  )

  if (agentLayout) {
    return (
      <AgentMessaging
        {...props}
        onSelectPlatform={setSelectedId}
        pendingByPlatform={pendingByPlatform}
        platformActions={platformActions}
        platformContent={platformContent}
        platforms={platforms}
        restartNotice={restartNotice}
        revokeDialog={revokeDialog}
        selected={selected}
      />
    )
  }

  const embeddedInRedesign = embedded && portal
  const sticky = buildMessagingStickyProps({
    activeStatusFilter,
    embeddedInRedesign,
    m,
    onQueryChange: setQuery,
    onStatusFilter: handleStatusFilter,
    platforms,
    presentTones,
    query,
    tryHint: t.common.tryHint
  })

  return (
    <PageSearchShell
      headerless={embedded}
      pageDescription={frame.messagingDescription}
      pageTitle={pinnedOwner ? undefined : t.sidebar.nav.messaging}
      {...props}
      onSearchChange={sticky.shellOnSearchChange}
      searchHidden={sticky.shellSearchHidden}
      searchHints={sticky.searchHints}
      searchPlaceholder={m.search}
      searchTrailingAction={sticky.shellTrailingAction}
      searchValue={query}
    >
      <MessagingStickyTools
        active={embeddedInRedesign}
        hints={sticky.searchHints}
        onQueryChange={setQuery}
        placeholder={m.search}
        query={query}
        searchHidden={sticky.searchHidden}
        statusTabs={sticky.statusTabs}
      />
      {!platforms ? (
        <MessagingLoading label={m.loading} />
      ) : (
        <div className="flex h-full min-h-0 flex-col">
          {/* Which profile's gateway this page configures (hidden for
              single-profile users, and when embedded inside Capabilities which owns the scope header). */}
          {!embedded && <SettingsProfileScope className="border-b border-(--ui-stroke-secondary) px-3 py-2" />}
          <div className="min-h-0 flex-1">
            <MasterDetail>
              <ListColumn>
                <ul className="space-y-1">
                  {visiblePlatforms.map(platform => (
                    <li key={platform.id}>
                      <PlatformRow
                        active={selected?.id === platform.id}
                        onSelect={() => setSelectedId(platform.id)}
                        pendingCount={pendingByPlatform[platform.id]?.length ?? 0}
                        platform={platform}
                      />
                    </li>
                  ))}
                </ul>
                <CatalogPlatformList
                  activeName={selectedCatalog?.name}
                  onSelect={row => setSelectedId(catalogRowId(row))}
                  rows={visibleAvailable}
                  title={<SectionTitle>{m.catalog.sectionTitle}</SectionTitle>}
                />
              </ListColumn>

              <DetailColumn actionBar={platformActions}>{platformContent}</DetailColumn>
            </MasterDetail>
          </div>
        </div>
      )}

      {revokeDialog}
    </PageSearchShell>
  )
}
function buildMessagingStickyProps({
  activeStatusFilter,
  embeddedInRedesign,
  m,
  onQueryChange,
  onStatusFilter,
  platforms,
  presentTones,
  query: _query,
  tryHint
}: {
  activeStatusFilter: 'all' | StatusTone
  embeddedInRedesign: boolean
  m: ReturnType<typeof useI18n>['t']['messaging']
  onQueryChange: (value: string) => void
  onStatusFilter: (value: 'all' | StatusTone) => void
  platforms: MessagingPlatformInfo[] | null
  presentTones: readonly StatusTone[]
  query: string
  tryHint: (name: string) => string
}) {
  const searchHints = platforms?.slice(0, 5).map(platform => tryHint(platform.name.toLowerCase()))
  const statusTabs =
    presentTones.length > 1 ? (
      <ResponsiveTabs
        align="end"
        onChange={id => onStatusFilter(id as 'all' | StatusTone)}
        tabs={(['all', ...presentTones] as const).map(id => ({ id, label: m.statusFilter[id] }))}
        value={activeStatusFilter}
      />
    ) : null
  const searchHidden = (platforms?.length ?? 0) === 0

  return {
    searchHidden,
    searchHints,
    shellOnSearchChange: embeddedInRedesign ? undefined : onQueryChange,
    shellSearchHidden: embeddedInRedesign || searchHidden,
    shellTrailingAction: embeddedInRedesign ? undefined : statusTabs,
    statusTabs
  }
}

function MessagingStickyTools({
  active,
  hints,
  onQueryChange,
  placeholder,
  query,
  searchHidden,
  statusTabs
}: {
  active: boolean
  hints?: string[]
  onQueryChange: (value: string) => void
  placeholder: string
  query: string
  searchHidden: boolean
  statusTabs: React.ReactNode
}) {
  if (!active || (searchHidden && !statusTabs)) {
    return null
  }

  return (
    <PageStickyControls>
      {!searchHidden && (
        <div className="page-header-search">
          <SearchField
            containerClassName="w-full min-w-0"
            hints={hints}
            onChange={onQueryChange}
            placeholder={placeholder}
            value={query}
            variant="box"
          />
        </div>
      )}
      {statusTabs}
    </PageStickyControls>
  )
}

function MessagingDetailContent({
  approvedByPlatform,
  approving,
  catalogInstall,
  edits,
  onApprove,
  onClear,
  onEdit,
  onRevoke,
  onTelegramApplied,
  pendingByPlatform,
  restartNotice,
  saving,
  scopeProfile,
  selected,
  selectedCatalog
}: {
  approvedByPlatform: Record<string, PairingUser[]>
  approving: null | string
  catalogInstall: CatalogInstallHandlers
  edits: Record<string, Record<string, string>>
  onApprove: (user: PairingUser) => void
  onClear: (platform: MessagingPlatformInfo, key: string) => void
  onEdit: (platformId: string, key: string, value: string) => void
  onRevoke: (user: PairingUser) => void
  onTelegramApplied: (result: TelegramOnboardingApplyResponse) => void
  pendingByPlatform: Record<string, PairingUser[]>
  restartNotice: React.ReactNode
  saving: null | string
  scopeProfile: ProfileScope | undefined
  selected: MessagingPlatformInfo | null | undefined
  selectedCatalog: MessagingCatalogPlatform | null | undefined
}) {
  return (
    <>
      {restartNotice}
      {selectedCatalog && (
        <CatalogPlatformDetail {...catalogInstall} row={selectedCatalog} scopeProfile={scopeProfile} />
      )}
      {selected && (
        <PlatformDetail
          approved={approvedByPlatform[selected.id] ?? []}
          approving={approving}
          edits={edits[selected.id] || {}}
          onApprove={onApprove}
          onClear={key => onClear(selected, key)}
          onEdit={(key, value) => onEdit(selected.id, key, value)}
          onRevoke={onRevoke}
          onTelegramApplied={onTelegramApplied}
          pending={pendingByPlatform[selected.id] ?? []}
          platform={selected}
          saving={saving}
          scopeProfile={scopeProfile}
        />
      )}
    </>
  )
}

const SKELETON_PLATFORMS = 6

/** The redesign waits in the list's own shape; classic keeps its spinner. */
function MessagingLoading({ label }: { label: string }) {
  return usePortalShell() ? <MessagingSkeleton label={label} /> : <PageLoader label={label} />
}

/** Messaging while its platforms load (redesign): the loaded list's 36px rows on the token surfaces,
 *  beside the empty detail, so the list lands where its placeholder stood. */
function MessagingSkeleton({ label }: { label: string }) {
  return (
    <div aria-busy="true" aria-label={label} className="flex h-full min-h-0 flex-col" role="status">
      <div className="min-h-0 flex-1">
        <MasterDetail>
          <ListColumn>
            <ul aria-hidden className="space-y-1">
              {Array.from({ length: SKELETON_PLATFORMS }, (_, index) => (
                <li className="flex h-9 items-center gap-2 px-2" key={index}>
                  <Skeleton className="size-6 shrink-0" />
                  <Skeleton className="h-3.5 w-24" />
                </li>
              ))}
            </ul>
          </ListColumn>
          <DetailColumn>{null}</DetailColumn>
        </MasterDetail>
      </div>
    </div>
  )
}

function PlatformRow({
  active,
  onSelect,
  pendingCount,
  platform
}: {
  active: boolean
  onSelect: () => void
  pendingCount: number
  platform: MessagingPlatformInfo
}) {
  const { t } = useI18n()

  return (
    <button
      className={cn(
        'row-hover flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-left hover:text-foreground',
        active ? 'bg-(--ui-row-active-background) text-foreground' : 'text-(--ui-text-secondary)'
      )}
      onClick={onSelect}
      type="button"
    >
      <PlatformAvatar platformId={platform.id} platformName={platform.name} />
      <span className="flex min-w-0 flex-1 items-center justify-between gap-2">
        <span className="truncate text-[length:var(--conversation-text-font-size)] font-normal">{platform.name}</span>
        <span className="flex shrink-0 items-center gap-1.5">
          {/* Someone is waiting to be let in — the only way this page tells
              you so before you open the platform. */}
          {pendingCount > 0 && (
            <span
              aria-label={t.messaging.pendingAria(pendingCount)}
              className={cn(
                'inline-flex min-w-4 items-center justify-center rounded-full px-1 text-xs font-medium tabular-nums',
                PILL_TONE.warn
              )}
            >
              {pendingCount}
            </span>
          )}
          <StatusDot tone={platformStatusTone(platform)} />
        </span>
      </span>
    </button>
  )
}

function TeamsChecklist({ checklist }: { checklist: TeamsPreflightChecklist }) {
  const groups: Array<[string, TeamsChecklistItem[]]> = [
    ['Capacidades', checklist.capabilities],
    ['Permissões', checklist.permissions]
  ]

  const statusLabel = (status: TeamsChecklistItem['status']) => {
    if (status === 'verified') {
      return 'Verificado localmente'
    }

    if (status === 'failed') {
      return 'Falhou'
    }

    return 'Não verificável neste teste'
  }

  const statusClass = (status: TeamsChecklistItem['status']) => {
    if (status === 'verified') {
      return 'text-primary'
    }

    if (status === 'failed') {
      return 'text-destructive'
    }

    return 'text-amber-600 dark:text-amber-300'
  }

  const fallbackNextStep = (status: TeamsChecklistItem['status']) => {
    if (status === 'verified') {
      return 'Continue with a local send test.'
    }

    if (status === 'failed') {
      return 'Review this requirement and run the preflight again.'
    }

    return 'Ask a Teams administrator to verify this requirement.'
  }

  return (
    <section className="mt-3 rounded-md border bg-background/50 p-3" data-testid="teams-preflight-checklist">
      <p className="font-medium">Checklist do preflight</p>
      <div className="mt-2 grid gap-3">
        {groups.map(([label, items]) => (
          <div key={label}>
            <p className="text-xs font-medium uppercase tracking-wide text-muted-foreground">{label}</p>
            <div className="mt-1 grid gap-2">
              {items.map(item => (
                <div className="rounded border p-2" key={`${label}:${item.name}`}>
                  <div className="flex flex-wrap items-baseline justify-between gap-2">
                    <span className="font-medium">{item.name}</span>
                    <span className={cn('text-xs font-medium', statusClass(item.status))}>
                      {statusLabel(item.status)}
                    </span>
                  </div>
                  {item.note && <p className="mt-1 text-xs text-muted-foreground">{item.note}</p>}
                  <p className="mt-1 text-xs">Próximo passo: {item.next_step || fallbackNextStep(item.status)}</p>
                </div>
              ))}
            </div>
          </div>
        ))}
      </div>
    </section>
  )
}

function PlatformDetail({
  approved,
  approving,
  edits,
  onApprove,
  onClear,
  onEdit,
  onRevoke,
  onTelegramApplied,
  pending,
  platform,
  saving,
  scopeProfile
}: {
  approved: PairingUser[]
  approving: null | string
  edits: Record<string, string>
  onApprove: (user: PairingUser) => void
  onClear: (key: string) => void
  onEdit: (key: string, value: string) => void
  onRevoke: (user: PairingUser) => void
  onTelegramApplied: (result: TelegramOnboardingApplyResponse) => void
  pending: PairingUser[]
  platform: MessagingPlatformInfo
  saving: string | null
  scopeProfile: ProfileScope | undefined
}) {
  const { t } = useI18n()
  const m = t.messaging
  const [showAdvanced, setShowAdvanced] = useState(false)
  const [preflight, setPreflight] = useState<'idle' | 'loading' | 'error' | 'success'>('idle')
  const [preflightChecklist, setPreflightChecklist] = useState<TeamsPreflightChecklist | null>(null)
  const [preflightMessage, setPreflightMessage] = useState('')

  async function handleTeamsPreflight() {
    const config = Object.fromEntries(Object.entries(edits).filter(([, value]) => value.trim()))
    setPreflight('loading')
    setPreflightChecklist(null)

    try {
      const result = await preflightTeamsConfig(config, scopeProfile)
      setPreflight(result.ok ? 'success' : 'error')
      setPreflightChecklist(result.checklist || null)
      setPreflightMessage(result.message)
    } catch (error) {
      setPreflight('error')
      setPreflightChecklist(null)
      setPreflightMessage(error instanceof Error ? error.message : 'Teams configuration test failed.')
    }
  }

  const requiredFields = platform.env_vars.filter(field => field.required)
  const optionalFields = platform.env_vars.filter(field => !field.required && !fieldCopy(field, m).advanced)
  const advancedFields = platform.env_vars.filter(field => !field.required && fieldCopy(field, m).advanced)
  const hiddenCount = advancedFields.length

  const connectionId = useStore($activeConnectionId)
  const viaRelay = Boolean(platform.relay_exclusive)

  return (
    <>
      <header className="flex items-start gap-3">
        <PlatformAvatar platformId={platform.id} platformName={platform.name} />
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-2">
            <h3 className="min-w-0 truncate text-sm font-semibold tracking-tight">{platform.name}</h3>
            {viaRelay ? (
              <SetupPill active>{m.relayLink.title}</SetupPill>
            ) : (
              <StatePill tone={platformStatusTone(platform)}>{stateLabel(platform.state, m)}</StatePill>
            )}
            {/* Resting states earn no pill — only actionable ones. */}
            {!platform.configured && !viaRelay && <SetupPill active={false}>{m.needsSetup}</SetupPill>}
            {/* The state pill already reads "gateway stopped" when that is the
                platform's whole story; only add the hint when it is not. */}
            {!platform.gateway_running && platform.state !== 'gateway_stopped' && (
              <SetupPill active={false}>{m.gatewayStopped}</SetupPill>
            )}
          </div>
          <p className="mt-1 text-[length:var(--conversation-caption-font-size)] leading-(--conversation-caption-line-height) text-(--ui-text-tertiary)">
            {platform.description}
          </p>
          <PlatformHint platform={platform} />
        </div>
      </header>

      {platform.id === 'teams' && (
        <section className="mt-3 rounded-md border border-amber-500/30 bg-amber-500/5 p-3 text-sm">
          <p className="font-medium">Teste a configuração do Teams antes de salvar</p>
          <p className="mt-1 text-muted-foreground">Este teste não habilita o Teams nem reinicia o gateway.</p>
          <Button
            className="mt-2"
            disabled={preflight === 'loading'}
            onClick={() => void handleTeamsPreflight()}
            size="sm"
            variant="secondary"
          >
            {preflight === 'loading' ? 'Testando…' : 'Testar configuração'}
          </Button>
          {preflightMessage && (
            <p className={cn('mt-2', preflight === 'success' ? 'text-primary' : 'text-destructive')}>
              {preflightMessage}
            </p>
          )}
          {preflightChecklist && <TeamsChecklist checklist={preflightChecklist} />}
        </section>
      )}

      {platform.error_message && <ErrorBanner>{platform.error_message}</ErrorBanner>}

      {/* Pending pairing requests. Rendered only when someone is actually
          waiting — an empty-state card here would be permanent chrome on a
          page that is usually about credentials, not approvals. */}
      {pending.length > 0 && (
        <section>
          <SectionTitle>{m.pendingRequests(pending.length)}</SectionTitle>
          <div className="mt-1 grid gap-1">
            {pending.map(user => {
              const busy = approving === pairingKey(user)
              const waited = typeof user.age_minutes === 'number' ? m.waitingSince(user.age_minutes) : null

              return (
                <ListRow
                  action={
                    <Button
                      disabled={busy || !user.request_id}
                      onClick={() => onApprove(user)}
                      size="sm"
                      variant="secondary"
                    >
                      {busy ? m.approving : m.approve}
                    </Button>
                  }
                  // An unnamed requester is only a user id — showing it as
                  // both title and description just repeats itself.
                  description={[user.user_name ? user.user_id : null, waited].filter(Boolean).join(' · ')}
                  key={pairingKey(user)}
                  title={pairingLabel(user)}
                />
              )
            })}
          </div>
        </section>
      )}

      {approved.length > 0 && (
        <section>
          <SectionTitle>{m.approvedUsers(approved.length)}</SectionTitle>
          <div className="mt-1 grid gap-1">
            {approved.map(user => (
              <ListRow
                action={
                  <Button
                    aria-label={m.revokeAria(pairingLabel(user))}
                    onClick={() => onRevoke(user)}
                    size="sm"
                    variant="ghost"
                  >
                    {m.revoke}
                  </Button>
                }
                description={user.user_name ? user.user_id : undefined}
                key={pairingKey(user)}
                title={pairingLabel(user)}
              />
            ))}
          </div>
        </section>
      )}

      {platform.relay_fronted && (
        <section>
          <RelayLinkSetup
            // A new backend or profile is a new flow: no code, poll or account list carries over.
            key={`${typeof scopeProfile === 'object' && scopeProfile !== null ? `${scopeProfile.connectionId ?? 'local'}:${scopeProfile.profile ?? ''}` : `${connectionId ?? 'local'}:${scopeProfile ?? ''}`}:${platform.id}`}
            platform={platform}
            scopeProfile={scopeProfile}
          />
        </section>
      )}

      {/* Not carried by the shared bot yet switched off at every start: say so instead of a toggle
          that reverts (#141175). */}
      {platform.disabled_by_relay && !platform.relay_exclusive && (
        <p className="text-xs text-muted-foreground">{m.relayLink.managedNote(platform.name)}</p>
      )}

      {/* Under an exclusive relay a direct bot is switched off at every start: the shared-bot link
          above is the whole setup, so the credential sections would only lead nowhere (#141546). */}
      {!platform.relay_exclusive && (
        <DirectSetupSections
          edits={edits}
          onClear={onClear}
          onEdit={onEdit}
          onTelegramApplied={onTelegramApplied}
          platform={platform}
          saving={saving}
          scopeProfile={scopeProfile}
        />
      )}
    </>
  )
}

function DirectSetupSections({
  edits,
  onClear,
  onEdit,
  onTelegramApplied,
  platform,
  saving,
  scopeProfile
}: {
  edits: Record<string, string>
  onClear: (key: string) => void
  onEdit: (key: string, value: string) => void
  onTelegramApplied: (result: TelegramOnboardingApplyResponse) => void
  platform: MessagingPlatformInfo
  saving: string | null
  scopeProfile: ProfileScope | undefined
}) {
  const { t } = useI18n()
  const m = t.messaging
  const [showAdvanced, setShowAdvanced] = useState(false)

  const requiredFields = platform.env_vars.filter(field => field.required)
  const optionalFields = platform.env_vars.filter(field => !field.required && !fieldCopy(field, m).advanced)
  const advancedFields = platform.env_vars.filter(field => !field.required && fieldCopy(field, m).advanced)
  const hiddenCount = advancedFields.length

  return (
    <>
      {platform.id === 'telegram' && (
        <section>
          <SectionTitle>{m.telegramQr.quickSetup}</SectionTitle>
          <div className="mt-3">
            <TelegramQrSetup onApplied={onTelegramApplied} platform={platform} scopeProfile={scopeProfile} />
          </div>
        </section>
      )}

      <section>
        <SectionTitle>{m.getCredentials}</SectionTitle>
        <p className="mt-1 text-[length:var(--conversation-caption-font-size)] leading-(--conversation-caption-line-height) text-(--ui-text-tertiary)">
          {introCopy(platform, m)}
        </p>
        {platform.docs_url && (
          <div className="mt-3">
            <Button asChild size="sm" variant="textStrong">
              <a
                href={platform.docs_url}
                onClick={event => {
                  // Route through the validated external opener instead of
                  // letting Electron resolve the anchor. A packaged build's
                  // empty/relative href resolves to the app's own
                  // index.html file path, which shell.openPath then fails to
                  // open ("file not found"). Plugin platforms (Teams, etc.)
                  // ship no docs_url, so this guard + handler keeps the
                  // button from ever pointing at a local bundle path.
                  event.preventDefault()
                  openExternalLink(platform.docs_url)
                }}
                rel="noreferrer"
                target="_blank"
              >
                {m.openSetupGuide}
                <ExternalLink className="size-3.5" />
              </a>
            </Button>
          </div>
        )}
      </section>

      <section>
        <SectionTitle>{m.required}</SectionTitle>
        <div className="mt-3 grid gap-1">
          {requiredFields.length > 0 ? (
            requiredFields.map(field => (
              <MessagingField
                edits={edits}
                field={field}
                key={field.key}
                onClear={onClear}
                onEdit={onEdit}
                saving={saving}
              />
            ))
          ) : (
            <p className="text-[length:var(--conversation-caption-font-size)] leading-(--conversation-caption-line-height) text-(--ui-text-tertiary)">
              {m.noTokenNeeded}
            </p>
          )}
        </div>
      </section>

      {optionalFields.length > 0 && (
        <section>
          <SectionTitle>{m.recommended}</SectionTitle>
          <div className="mt-3 grid gap-1">
            {optionalFields.map(field => (
              <MessagingField
                edits={edits}
                field={field}
                key={field.key}
                onClear={onClear}
                onEdit={onEdit}
                saving={saving}
              />
            ))}
          </div>
        </section>
      )}

      {hiddenCount > 0 && (
        <section>
          <button
            className="flex w-full items-center justify-between gap-2 py-0.5 text-left text-xs font-semibold uppercase tracking-[0.14em] text-muted-foreground transition-colors hover:text-foreground"
            onClick={() => setShowAdvanced(value => !value)}
            type="button"
          >
            <span>{m.advanced(hiddenCount)}</span>
            <DisclosureCaret open={showAdvanced} size="0.875rem" />
          </button>
          {showAdvanced && (
            <div className="mt-3 grid gap-1">
              {advancedFields.map(field => (
                <MessagingField
                  edits={edits}
                  field={field}
                  key={field.key}
                  onClear={onClear}
                  onEdit={onEdit}
                  saving={saving}
                />
              ))}
            </div>
          )}
        </section>
      )}
    </>
  )
}

function PlatformActionBar({
  hasEdits,
  onSave,
  onToggle,
  platform,
  saving
}: {
  hasEdits: boolean
  onSave: () => void
  onToggle: (enabled: boolean) => void
  platform: MessagingPlatformInfo
  saving: string | null
}) {
  const { t } = useI18n()
  const m = t.messaging
  const isSavingEnv = saving === `env:${platform.id}`

  // Under an exclusive relay the direct adapter never runs; the link panel is the whole setup.
  if (platform.relay_exclusive) {
    return null
  }

  return (
    <>
      <label className="flex cursor-pointer items-center gap-2 text-xs text-muted-foreground">
        <Switch
          aria-label={platform.enabled ? m.disableAria(platform.name) : m.enableAria(platform.name)}
          checked={platform.enabled}
          disabled={platform.disabled_by_relay || saving === `enabled:${platform.id}`}
          onCheckedChange={onToggle}
          size="xs"
        />
        {platform.disabled_by_relay ? m.relayLink.managed : platform.enabled ? m.enabled : m.disabled}
      </label>

      <div className="ml-auto flex items-center gap-2">
        {hasEdits && <span className="text-xs text-muted-foreground">{m.unsavedChanges}</span>}
        <Button disabled={!hasEdits || isSavingEnv} onClick={onSave} size="sm">
          <Save />
          {isSavingEnv ? m.saving : m.saveChanges}
        </Button>
      </div>
    </>
  )
}

const PLATFORM_INTRO: Record<string, string> = {
  telegram:
    'In Telegram, talk to @BotFather, run /newbot, and copy the token it gives you. Then grab your numeric user ID from @userinfobot.',
  discord:
    'Open the Discord Developer Portal, create an application, add a Bot, then copy its token. Invite the bot to your server with the right scopes.',
  slack:
    'Create a Slack app, enable Socket Mode, install it to your workspace, then copy the bot token and app-level token.',
  mattermost:
    'On your Mattermost server, create a bot account or personal access token, then paste the server URL and token here.',
  matrix: 'Sign in to your homeserver with the bot account, then copy the access token, user ID, and homeserver URL.',
  signal:
    'Run a signal-cli REST bridge somewhere reachable, then point Hermes at the URL and the registered phone number.',
  whatsapp:
    'Start the WhatsApp bridge that ships with Hermes, scan the QR code on first run, then enable the platform.',
  bluebubbles:
    'Run BlueBubbles Server on a Mac with iMessage, expose its API, then point Hermes at the URL with the server password.',
  homeassistant:
    'In Home Assistant, open your profile and create a long-lived access token. Paste it here along with your HA URL.',
  email:
    'Use a dedicated mailbox. For Gmail/Workspace, create an app password and use imap.gmail.com / smtp.gmail.com.',
  sms: 'Get your Twilio Account SID and Auth Token from the Twilio console, plus a phone number that can send SMS.',
  dingtalk: 'Create a DingTalk app in the developer console, then copy the Client ID (App key) and Client Secret here.',
  feishu:
    'Create a Feishu / Lark app, configure the bot capability, and copy the App ID, App secret, and event encryption keys.',
  wecom:
    'Add a group robot in WeCom and copy its webhook key as WECOM_BOT_ID. Send-only — use the WeCom (app) option for two-way.',
  wecom_callback:
    'Set up a WeCom self-built app, expose its callback URL, and provide the corp ID, secret, agent ID, and AES key.',
  weixin:
    "Run `hermes gateway setup`, select Weixin, then scan and confirm the QR code with a personal WeChat account. Hermes connects through Tencent's iLink Bot API and saves the credentials.",
  qqbot: 'Register an app on the QQ Open Platform (q.qq.com) and copy the App ID and Client Secret.',
  api_server:
    'Expose Hermes as an OpenAI-compatible API. Set an auth key, then point Open WebUI / LobeChat / etc. at the host:port.',
  webhook:
    'Run an HTTP server that other tools (GitHub, GitLab, custom apps) can POST to. Use the secret to verify signatures.'
}

const introCopy = (platform: MessagingPlatformInfo, m: Translations['messaging']) =>
  m.platformIntro[platform.id] || PLATFORM_INTRO[platform.id] || platform.description

function MessagingField({
  edits,
  field,
  onClear,
  onEdit,
  saving
}: {
  edits: Record<string, string>
  field: MessagingEnvVarInfo
  onClear: (key: string) => void
  onEdit: (key: string, value: string) => void
  saving: string | null
}) {
  const { t } = useI18n()
  const m = t.messaging
  const copy = fieldCopy(field, m)
  const fieldId = `messaging-field-${field.key}`

  const tools = (
    <>
      {field.url && (
        <Tip label={m.openDocs}>
          <Button asChild className="size-8 shrink-0" variant="ghost">
            <a href={field.url} rel="noreferrer" target="_blank">
              <ExternalLink className="size-3.5" />
            </a>
          </Button>
        </Tip>
      )}
      {/* A list clears by removing its last entry and saving; a second trash icon would read as "remove row". */}
      {field.is_set && !field.is_list && (
        <Tip label={m.clearField(field.key)}>
          <Button
            className="size-8 shrink-0"
            disabled={saving === `clear:${field.key}`}
            onClick={() => onClear(field.key)}
            variant="ghost"
          >
            <Trash2 className="size-3.5" />
          </Button>
        </Tip>
      )}
    </>
  )

  return (
    <ListRow
      action={
        field.is_list ? (
          <AllowlistField
            field={field}
            fieldId={fieldId}
            label={copy.label}
            onEdit={onEdit}
            pending={edits[field.key]}
            tools={tools}
          />
        ) : (
          <div className="flex w-full items-center gap-2 @2xl:w-88">
            <Input
              className={CREDENTIAL_CONTROL_CLASS}
              id={fieldId}
              onChange={event => onEdit(field.key, event.target.value)}
              placeholder={field.is_set ? credentialPreview(field.redacted_value) || m.replaceValue : copy.placeholder}
              type={field.is_password ? 'password' : 'text'}
              value={edits[field.key] || ''}
            />
            {tools}
          </div>
        )
      }
      description={copy.help}
      title={
        <span className="flex flex-wrap items-center gap-2">
          <label htmlFor={fieldId}>{copy.label}</label>
          {field.is_set && <span className="text-xs font-medium text-primary">{m.saved}</span>}
        </span>
      }
    />
  )
}

function SectionTitle({ children }: { children: React.ReactNode }) {
  return <h4 className="text-xs font-semibold uppercase tracking-[0.14em] text-muted-foreground">{children}</h4>
}

function PlatformHint({ platform }: { platform: MessagingPlatformInfo }) {
  const { t } = useI18n()

  // A served secondary's api_server/webhook live on the shared gateway listener under
  // /p/<profile>/: the state pill says connected, this line says where to point the client.
  if (platform.ingress_url) {
    return (
      <p className="mt-2 text-xs leading-5 text-muted-foreground break-all">
        {t.messaging.sharedListenerUrl}{' '}
        <code className="font-mono text-foreground" data-slot="ingress-url">
          {platform.ingress_url}
        </code>
      </p>
    )
  }

  if (!platform.enabled || platform.state === 'connected') {
    return null
  }

  const hint =
    platform.state === 'pending_restart'
      ? t.messaging.hintPendingRestart
      : platform.gateway_running
        ? null
        : t.messaging.hintGatewayStopped

  return hint ? <p className="mt-2 text-xs leading-5 text-muted-foreground">{hint}</p> : null
}

function StatePill({ children, tone }: { children: string; tone: StatusTone }) {
  return (
    <span
      className={cn(
        'inline-flex shrink-0 items-center gap-1.5 rounded-full px-2 py-0.5 text-xs font-medium',
        PILL_TONE[tone]
      )}
    >
      <StatusDot tone={tone} />
      {children}
    </span>
  )
}

function SetupPill({ active, children }: { active: boolean; children: string }) {
  return (
    <span
      className={cn(
        'inline-flex items-center rounded-full px-2 py-0.5 text-xs font-medium',
        PILL_TONE[active ? 'good' : 'muted']
      )}
    >
      {children}
    </span>
  )
}
