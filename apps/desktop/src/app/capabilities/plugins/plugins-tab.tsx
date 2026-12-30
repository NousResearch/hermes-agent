import { useStore } from '@nanostores/react'
import { createElement, memo, type ReactNode, useCallback, useEffect, useMemo, useState } from 'react'

import { settingsOwnerElsewhere } from '@/app/settings/profile-scope'
import { Alert, AlertDescription } from '@/components/ui/alert'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger
} from '@/components/ui/dropdown-menu'
import { Switch } from '@/components/ui/switch'
import { Tip } from '@/components/ui/tooltip'
import { $pluginRecords, enablePackageDesktopHalf, type PluginRecord, setPluginEnabled } from '@/contrib/plugins-store'
import { useContributions } from '@/contrib/react/use-contributions'
import { pluginSettingsRouteHref, SETTINGS_PLUGINS_AREA } from '@/contrib/settings-pages'
import type { ProfileScope } from '@/hermes'
import { useI18n } from '@/i18n'
import { triggerHaptic } from '@/lib/haptics'
import {
  AlertTriangle,
  CheckCircle2,
  FolderOpen,
  Loader2,
  Monitor,
  MoreHorizontal,
  Package,
  RefreshCw,
  Trash2
} from '@/lib/icons'
import { queryClient } from '@/lib/query-client'
import { cn } from '@/lib/utils'
import {
  $agentPluginsPendingRestart,
  agentPluginRestartNotificationId,
  isAgentPluginRestartRequired,
  pendingRestartKeysInScope
} from '@/store/agent-plugin-restart'
import {
  $agentPluginBusy,
  $agentPlugins,
  $agentPluginsError,
  $agentPluginsOwnerKey,
  $agentPluginsProfile,
  $agentPluginsStatus,
  type AgentPluginRow,
  type AgentPluginServerState,
  type AgentPluginToggleResult,
  isDesktopRelevantPlugin,
  loadAgentPlugins,
  toggleAgentPlugin
} from '@/store/agent-plugins'
import { confirm } from '@/store/confirm'
import { notify, notifyError } from '@/store/notifications'
import { openCatalogPluginInstall } from '@/store/plugin-catalog-install'
import { openPluginInstallRequest } from '@/store/plugin-install-request'
import {
  $pluginAutoUpdate,
  $pluginUpdateAllRunning,
  isPluginUpdateAllRunning,
  loadPluginAutoUpdate,
  setPluginAutoUpdate
} from '@/store/plugin-update-all'
import { $connection, $gatewayState } from '@/store/session'
import { $capabilitiesManagedPerAgent } from '@/store/shell-policy'
import { usePortalShell } from '@/store/shell-variant'
import { $gatewayRestarting, runGatewayRestart } from '@/store/system-actions'

import { Pill } from '../../settings/primitives'
import { useSettingsOwner } from '../../settings/profile-scope'
import { useSettingsGatewayRequest } from '../../settings/settings-owner-request'
import { useDeepLinkHighlight } from '../../settings/use-deep-link-highlight'
import { CatalogAlert } from '../catalog/catalog-alert'
import { CatalogBrowser } from '../catalog/catalog-browser'
import { type CatalogEntry, parseCatalog } from '../catalog/catalog-data'
import { CatalogSwitch } from '../catalog/catalog-switch'

import { DesktopHalfMismatchNotice, DesktopHalfRefusalNotice } from './desktop-half-mismatch'
import { useDesktopPluginToggle } from './desktop-toggle'
import { installDesktopHalves } from './plugin-desktop-halves'
import { PluginFolderAccess } from './plugin-folder-access'
import {
  desktopHalfPlan,
  type DesktopHalfPlan,
  mergePluginPackages,
  type PackageKind,
  type PluginPackage
} from './plugin-packages'
import { PluginPageAccess } from './plugin-page-access'
import { removableAgentPlugin, rescanAll, runAgentPluginUninstall, runDesktopPluginUninstall } from './plugin-uninstall'
import { runPluginUpdate, updateTargetLabel } from './plugin-update'
import { checkPluginUpdates, PluginUpdateAllActions, updateAllPlugins } from './plugin-update-all'

/** Deep-link anchor for a package row (`/capabilities?tab=plugins&plugin=<key>`).
 *  Accepts the agent key, the agent name, or the desktop record id. */
export const pluginElementId = (target: string) => `plugin-${target}`

/** Join a row's optional controls: none renders nothing, one renders as-is, and several share a
 *  single inline flex group so a catalog card header never stacks or crowds them. */
export function pluginControlGroup(controls: (ReactNode | false | null | undefined)[]): ReactNode {
  const present = controls.filter((control): control is ReactNode => Boolean(control))

  if (present.length === 0) {
    return null
  }

  return present.length === 1
    ? present[0]
    : createElement('span', { className: 'inline-flex shrink-0 items-center gap-2' }, ...present)
}

/** Derive the bare profile name a `plugins.manage` call should target. */
function profileParam(scope: ProfileScope): null | string {
  if (!scope) {
    return null
  }

  return typeof scope === 'string' ? scope : (scope.profile ?? null)
}

function reveal(file: string) {
  void window.hermesDesktop?.revealPath?.(file)?.catch(() => undefined)
}

async function revealPluginsDir() {
  try {
    // Electron owns the app-level plugin root — deriving it from the backend's
    // hermes_home breaks against a remote backend (#66899).
    const dir = await window.hermesDesktop?.desktopPluginsRoot?.()

    if (!dir) {
      notifyError('Desktop plugins are unavailable', 'Could not resolve the plugins folder')

      return
    }

    const result = await window.hermesDesktop?.openDir?.(dir)

    if (result && !result.ok) {
      notifyError(result.error ?? 'unknown error', 'Could not open the plugins folder')
    }
  } catch (err) {
    notifyError(err, 'Could not resolve the plugins folder')
  }
}

/** Open the dual-target install modal pre-filled to install ONLY the agent
 *  half of a unified package into the scoped profile (the desktop half is
 *  already here). Provenance comes from the package marker Electron stamped
 *  when it copied the half out (catalog sidecar or git remote). */
function installAgentHalfHere(record: PluginRecord, profile: null | string) {
  const origin = record.packageOrigin

  if (!origin?.repo) {
    return
  }

  // The package marker carries no tier, so read it from the cached catalog
  // (a plugin row's `source` is its tier). Not cached: the dialog keeps the
  // generic Verified badge.
  const tier = origin.catalogName
    ? queryClient
        .getQueryData<CatalogEntry[]>(['public-catalog', 'plugins'])
        ?.find(entry => entry.name === origin.catalogName)?.source
    : undefined

  openPluginInstallRequest({
    catalogName: origin.catalogName,
    legacyHint: 'agent',
    profile,
    repo: origin.repo,
    sha: origin.sha,
    tier
  })
}

const SERVER_TONE = {
  connected: 'success',
  app_not_running: 'warn',
  hermes_not_connected: 'warn',
  endpoint_unavailable: 'warn',
  no_interactive_session: 'warn',
  unknown: 'warn',
  version_too_old: 'destructive',
  missing_app: 'destructive',
  unsupported_gpu: 'destructive'
} as const satisfies Record<AgentPluginServerState, 'destructive' | 'success' | 'warn'>

function KindBadge({ kind }: { kind: PackageKind }) {
  const { t } = useI18n()
  const p = t.skills.plugins

  return (
    <span className="inline-flex items-center gap-1 rounded border border-(--ui-stroke-tertiary) px-1.5 py-px text-[0.65rem] text-(--ui-text-tertiary)">
      {kind !== 'desktop' && <Package aria-hidden className="size-3" />}
      {kind !== 'agent' && <Monitor aria-hidden className="size-3" />}
      {kind === 'both' ? p.kindBoth : kind === 'agent' ? p.kindAgent : p.kindDesktop}
    </span>
  )
}

// Official in the accent, verified green with a check, community stays neutral.
const TIER_TONE: Record<string, 'muted' | 'primary' | 'success'> = { official: 'primary', verified: 'success' }

/** Provenance pill: where the package came from. */
function ProvenancePill({ pkg }: { pkg: PluginPackage }) {
  const { t } = useI18n()
  const p = t.skills.plugins
  const tierLabel = t.assistant.catalogInstall.tier

  if (pkg.agent?.catalog_name) {
    return (
      <Tip label={p.catalogProvenance(pkg.agent.installed_sha?.slice(0, 8) ?? '')}>
        <span>
          <Pill tone={TIER_TONE[pkg.agent.catalog_tier ?? ''] ?? 'muted'}>
            {pkg.agent.catalog_tier === 'verified' && <CheckCircle2 />}
            {tierLabel[pkg.agent.catalog_tier as keyof typeof tierLabel] ?? tierLabel.community}
          </Pill>
        </span>
      </Tip>
    )
  }

  if (pkg.agent?.pinned_sha) {
    return (
      <Tip label={p.pinnedProvenance(pkg.agent.pinned_sha.slice(0, 8))}>
        <span>
          <Pill>
            <span className="font-mono">{p.pinnedBadge(pkg.agent.pinned_sha.slice(0, 8))}</span>
          </Pill>
        </span>
      </Tip>
    )
  }

  if (pkg.agent) {
    return <Pill>{pkg.agent.source}</Pill>
  }

  if (pkg.desktop) {
    return <Pill>{t.settings.plugins.kinds[pkg.desktop.kind]}</Pill>
  }

  return null
}

/** Controls for one installed plugin half in the detail pane. */
function HalfCell({ label, labelContent, children }: { label: string; labelContent?: ReactNode; children: ReactNode }) {
  return (
    <div aria-label={label} className="flex w-full items-center gap-3" role="cell">
      <span className="min-w-0 flex-1 text-xs text-(--ui-text-tertiary)">{labelContent ?? label}</span>
      {children}
    </div>
  )
}

function Dash() {
  return (
    <span aria-hidden className="w-9 text-center text-(--ui-text-quaternary)">
      —
    </span>
  )
}

function UninstallRow({
  name,
  note,
  disabled,
  onUninstall
}: {
  name: string
  note: string
  disabled?: boolean
  onUninstall: () => void
}) {
  const { t } = useI18n()
  const p = t.skills.plugins

  return (
    <div className="flex items-center gap-3 border-t border-(--ui-stroke-tertiary) pt-4">
      <div className="min-w-0 flex-1 text-[length:var(--conversation-caption-font-size)] text-(--ui-text-tertiary)">
        {note}
      </div>
      <Button
        aria-label={`${p.uninstall}: ${name}`}
        className="text-destructive hover:text-destructive"
        disabled={disabled}
        onClick={onUninstall}
        size="xs"
        variant="text"
      >
        {p.uninstall}
      </Button>
    </div>
  )
}

interface PackageSettingsButtonProps {
  pkg: PluginPackage
  scope: null | string
}

/** One settings entry covers both halves and hands the selected profile to Settings. */
function PackageSettingsButton({ pkg, scope }: PackageSettingsButtonProps) {
  const { t } = useI18n()
  const owner = useSettingsOwner()
  const p = t.skills.plugins
  const desktop = pkg.desktop
  const agent = pkg.agent
  // Settings live in Settings ▸ Plugins: a manifest `config_schema` gets an
  // automatic page there, a desktop half may register its own. The gear is
  // the shortcut to that page (#46600, #87934).
  const settingsPages = useContributions(SETTINGS_PLUGINS_AREA)

  const desktopSettings =
    !owner && Boolean(desktop && settingsPages.some(page => page.source === `plugin:${desktop.id}`))

  const agentSettings = Boolean(agent?.key) && Boolean(agent?.settings_schema?.length)
  const hasSettings = desktopSettings || agentSettings

  const openSettings = () => {
    // A desktop page absorbs the package's schema form as a sub-page, so its
    // plugin id is the one entry that covers both halves. The link carries
    // the profile THIS page has selected: Settings keeps its own scope, and
    // without the hand-off the page would open (and save) that one instead.
    const route = desktopSettings ? { plugin: desktop!.id } : { agent: agent!.key! }

    if (owner) {
      const params = new URLSearchParams({ panel: 'settings', tab: 'plugins', agentProfile: owner.profile })
      params.set('agent', agent!.key!)

      if (owner.connectionId) {
        params.set('connection', owner.connectionId)
      }

      window.location.hash = `#/settings?${params}`
    } else {
      window.location.hash = `#${pluginSettingsRouteHref(route, scope)}`
    }
  }

  return (
    // Keep the gear slot aligned even when the package has no settings page.
    <span className="flex size-7 shrink-0 items-center justify-center">
      {hasSettings && (
        <Tip label={p.settingsToggle(pkg.name)}>
          <Button aria-label={p.settingsToggle(pkg.name)} onClick={openSettings} size="icon" variant="ghost">
            <Codicon name="settings-gear" size="0.85rem" />
          </Button>
        </Tip>
      )}
    </span>
  )
}

function PluginRestartBadge() {
  const { t } = useI18n()
  const p = t.skills.plugins

  return (
    <Tip label={p.restartRequiredTip}>
      <span className="inline-flex shrink-0">
        <Pill data-slot="plugin-restart-badge" tone="warn">
          <AlertTriangle aria-hidden className="size-3" />
          {p.restartRequired}
        </Pill>
      </span>
    </Tip>
  )
}

type PluginCopy = ReturnType<typeof useI18n>['t']['skills']['plugins']

/** The app-level Desktop half of one package: its switch, a repair affordance, or the honest
 *  state when this machine cannot have it. Split out of PackageRow so each stays readable. */
function DesktopHalfCell({
  desktop,
  desktopOn,
  desktopBusy,
  missing,
  name,
  plan,
  p,
  remoteBackend,
  scopeLabel,
  onInstall,
  onToggleDesktop
}: {
  desktop: null | PluginRecord
  desktopOn: boolean
  desktopBusy: boolean
  missing: boolean
  name: string
  plan: DesktopHalfPlan | null
  p: PluginCopy
  remoteBackend: boolean
  scopeLabel: string
  onInstall: (plan: DesktopHalfPlan) => void
  onToggleDesktop: (id: string, on: boolean) => void
}) {
  if (desktop) {
    return (
      <>
        <Switch
          aria-label={`${p.halfDesktop}: ${name}`}
          checked={desktopOn}
          disabled={desktopBusy}
          onCheckedChange={on => onToggleDesktop(desktop.id, on)}
        />
        {plan?.state === 'stale' && (
          <Tip label={p.desktopHalfStaleTip(name)}>
            <Button
              className="h-5 px-1.5 text-[0.65rem]"
              disabled={desktopBusy}
              onClick={() => onInstall(plan)}
              size="xs"
              variant="outline"
            >
              {p.reinstallDesktopHere}
            </Button>
          </Tip>
        )}
      </>
    )
  }

  if (!missing) {
    return <Dash />
  }

  if (!plan) {
    return (
      <Tip label={remoteBackend ? p.desktopHalfRemoteTip : p.desktopHalfPendingTip}>
        <span className="text-[0.65rem] text-(--ui-text-tertiary)">
          {remoteBackend ? p.desktopHalfRemote : p.desktopHalfPending}
        </span>
      </Tip>
    )
  }

  return (
    <Tip label={p.installMissingDesktopsConsent(scopeLabel)}>
      <Button
        className="h-5 px-1.5 text-[0.65rem]"
        disabled={desktopBusy}
        onClick={() => onInstall(plan)}
        size="xs"
        variant="outline"
      >
        {p.installDesktopHere}
      </Button>
    </Tip>
  )
}

function PluginRestartBanner({
  agentLayout,
  names,
  onRestart,
  restarting
}: {
  agentLayout: boolean
  names: string[]
  onRestart: () => void
  restarting: boolean
}) {
  const { t } = useI18n()
  const p = t.skills.plugins

  return (
    <Alert
      className={cn(
        'items-center border-ds-warning/40 bg-ds-warning/10 text-foreground [&>svg]:mt-0 [&>svg]:text-ds-warning',
        !agentLayout && 'mx-6 mt-3 w-auto shrink-0'
      )}
      data-slot="plugin-restart-banner"
      variant="warning"
    >
      <AlertTriangle />
      <AlertDescription className="flex w-full flex-wrap items-center justify-between gap-2 text-foreground">
        <span>{p.restartRequiredBanner(names.length, names.join(', '))}</span>
        <Button disabled={restarting} onClick={onRestart} size="sm" variant="secondary">
          <RefreshCw className={restarting ? 'animate-spin' : undefined} />
          {restarting ? t.messaging.restarting : t.commandCenter.restartGateway}
        </Button>
      </AlertDescription>
    </Alert>
  )
}

function PluginRestartInlineNotice({ onRestart, restarting }: { onRestart: () => void; restarting: boolean }) {
  const { t } = useI18n()
  const p = t.skills.plugins

  return (
    <div
      className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-ds-warning/40 bg-ds-warning/10 px-3 py-2 text-xs text-foreground"
      data-slot="plugin-restart-notice"
      role="status"
    >
      <span className="inline-flex min-w-0 items-center gap-2">
        <AlertTriangle aria-hidden className="size-3.5 shrink-0 text-ds-warning" />
        <span>{p.restartRequiredTip}</span>
      </span>
      <Button disabled={restarting} onClick={onRestart} size="xs" variant="secondary">
        <RefreshCw className={restarting ? 'animate-spin' : undefined} />
        {restarting ? t.messaging.restarting : t.commandCenter.restartGateway}
      </Button>
    </div>
  )
}

function PackageRow({
  pkg,
  scope,
  profile,
  scopeLabel,
  scopeSelector,
  busy,
  onAgentToggle,
  onAgentUpdate,
  onAgentRemove,
  onDesktopRemove,
  desktopPlan,
  onDesktopInstall,
  agentControls,
  restartNotice
}: {
  pkg: PluginPackage
  scope: null | string
  profile: ProfileScope
  scopeLabel: string
  scopeSelector?: ReactNode
  busy: boolean
  onAgentToggle: (row: AgentPluginRow, enable: boolean) => void
  onAgentUpdate: (row: AgentPluginRow) => void
  onAgentRemove: (row: AgentPluginRow, desktop: null | PluginRecord) => void
  onDesktopRemove: (record: PluginRecord) => void
  /** What this machine's Desktop half needs, when the row can prove it (repo + revision). */
  desktopPlan: DesktopHalfPlan | null
  onDesktopInstall: (plan: DesktopHalfPlan) => void
  agentControls: boolean
  restartNotice?: ReactNode
}) {
  const { t } = useI18n()
  const owner = useSettingsOwner()
  const [desktopBusy, setDesktopBusy] = useState(false)
  const p = t.skills.plugins
  const d = t.settings.plugins
  const desktop = pkg.desktop
  const agent = pkg.agent

  const desktopOn = desktop ? desktop.status !== 'disabled' : false
  const agentOn = agent?.status === 'enabled'
  const agentToggleable = Boolean(agent?.key)
  const agentRemovable = agent ? removableAgentPlugin(agent) : false
  const unavailableServers = agent?.servers?.filter(server => server.state !== 'connected') ?? []
  // A STANDALONE desktop plugin (a folder in <HERMES_HOME>/desktop-plugins with
  // no agent package behind it) is deleted by Electron. A unified package's
  // desktop half is not offered here: uninstalling the agent half prunes it.
  const desktopRemovable = desktop?.kind === 'disk' && !desktop.packageName && !agent
  const toggleDesktop = useDesktopPluginToggle()
  // Electron's desktop-half reconcile only walks THIS machine's homes, so a
  // package installed on a remote backend can never materialize here (#114079).
  const remoteBackend = useStore($connection)?.mode === 'remote'

  return (
    <>
      <div
        className="flex flex-col gap-5"
        data-testid={`plugin-row-${pkg.key}`}
        id={pluginElementId(agent?.key ?? agent?.name ?? desktop?.id ?? pkg.key)}
        role="row"
      >
        <div className="flex w-full min-w-0 flex-1 items-start gap-2" role="cell">
          <div className="min-w-0 flex-1">
            <div className="flex flex-wrap items-center gap-2 text-[length:var(--conversation-text-font-size)] font-medium text-foreground">
              <span>{pkg.name}</span>
              {agent?.version && <span className="text-(--ui-text-quaternary)">v{agent.version}</span>}
              <KindBadge kind={pkg.kind} />
              <ProvenancePill pkg={pkg} />
              {agent?.portable && <Pill>{p.portableBadge}</Pill>}
              {desktopPlan?.state === 'stale' && <Pill tone="primary">{p.desktopHalfStale}</Pill>}
              {agent?.servers?.map(server => (
                <Pill data-testid={`server-pill-${server.name}`} key={server.name} tone={SERVER_TONE[server.state]}>
                  {server.name}: {p.serverStates[server.state]}
                </Pill>
              ))}
              {desktop?.status === 'error' && <Pill tone="primary">{d.failed}</Pill>}
            </div>
            {(desktop?.status === 'error' ? desktop.error : pkg.description) && (
              <div
                className={cn(
                  'mt-0.5 text-[length:var(--conversation-caption-font-size)] break-words',
                  desktop?.status === 'error' ? 'text-(--ui-danger,#f87171)' : 'text-(--ui-text-tertiary)'
                )}
              >
                {desktop?.status === 'error' ? desktop.error : pkg.description}
              </div>
            )}
            <PluginPageAccess plugin={desktop} pluginName={pkg.name} />
            {unavailableServers.map(server =>
              server.sentence ? (
                <div
                  className="mt-0.5 text-[length:var(--conversation-caption-font-size)] break-words text-(--ui-text-secondary)"
                  key={server.name}
                >
                  {server.sentence}
                </div>
              ) : null
            )}
          </div>
          {/* Fixed slot so the switch column stays straight whether or not
            this row has a folder to reveal (bundled plugins have none). */}
          <span className="flex size-7 shrink-0 items-center justify-center">
            {desktop?.file && (
              <Tip label={d.reveal}>
                <Button onClick={() => reveal(desktop.file!)} size="icon" variant="ghost">
                  <Codicon name="folder-opened" size="0.85rem" />
                </Button>
              </Tip>
            )}
          </span>
          <PackageSettingsButton pkg={pkg} scope={scope} />
        </div>

        <PluginFolderAccess name={pkg.name} plugin={desktop} />

        {/* The two halves. Desktop is app-level and reads the same whichever
          profile is selected; Agent follows the selector. A half the package
          lacks shows a dash; a half it has but which is missing on this side
          shows the install affordance. An agent's own page switches a
          desktop-only package from its row instead (app-wide, like the row's
          Uninstall). */}
        {!owner && (
          <HalfCell label={p.halfDesktop}>
            <DesktopHalfCell
              desktop={desktop}
              desktopBusy={desktopBusy}
              desktopOn={desktopOn}
              missing={pkg.desktopMissing}
              name={pkg.name}
              onInstall={onDesktopInstall}
              onToggleDesktop={(_id, on) => {
                triggerHaptic('selection')
                if (desktop) {
                  setDesktopBusy(true)
                  void toggleDesktop(desktop, on, profile, scopeLabel).finally(() => setDesktopBusy(false))
                }
              }}
              p={p}
              plan={desktopPlan}
              remoteBackend={remoteBackend}
              scopeLabel={scopeLabel}
            />
          </HalfCell>
        )}

        <HalfCell label={p.halfAgentIn(scopeLabel)} labelContent={scopeSelector}>
          {agent ? (
            <>
              {agent.update_available && (
                <Button
                  className="h-5 px-1.5 text-[0.65rem]"
                  disabled={busy}
                  onClick={() => onAgentUpdate(agent)}
                  size="xs"
                  variant="outline"
                >
                  {p.updateToPin(updateTargetLabel(agent))}
                </Button>
              )}
              {busy && <Loader2 className="size-3.5 animate-spin text-(--ui-text-tertiary)" />}
              {agentControls &&
                (agentToggleable ? (
                  <Switch
                    aria-label={`${p.halfAgent}: ${pkg.name}`}
                    checked={agentOn}
                    disabled={busy}
                    onCheckedChange={on => onAgentToggle(agent, on)}
                  />
                ) : (
                  <Tip label={p.legacyBackend}>
                    <span>
                      <Switch aria-label={`${p.halfAgent}: ${pkg.name}`} checked={agentOn} disabled />
                    </span>
                  </Tip>
                ))}
            </>
          ) : pkg.agentMissingInProfile && desktop ? (
            <Tip label={desktop.packageOrigin?.repo ? p.installAgentHereTip(scopeLabel) : p.installAgentHereNoOrigin}>
              <span>
                <Button
                  className="h-5 px-1.5 text-[0.65rem]"
                  disabled={!desktop.packageOrigin?.repo}
                  onClick={() => installAgentHalfHere(desktop, scope)}
                  size="xs"
                  variant="outline"
                >
                  {p.installAgentHere}
                </Button>
              </span>
            </Tip>
          ) : (
            <Dash />
          )}
        </HalfCell>

        <DesktopHalfMismatchNotice
          agent={agent}
          agentLabel={scopeLabel}
          desktop={desktop}
          profile={scope}
          remoteRepairAvailable={desktopPlan?.state === 'stale'}
        />

        <DesktopHalfRefusalNotice agent={agent} desktop={desktop} />

        {restartNotice}

        {/* Uninstall lives here, not on the card: the card only installs (+)
          and switches. Bundled and pip plugins have no row. */}
        {agent && agentRemovable ? (
          <UninstallRow
            disabled={busy}
            name={pkg.name}
            note={p.uninstallTip(pkg.name, scopeLabel)}
            onUninstall={() => onAgentRemove(agent, desktop)}
          />
        ) : (
          desktop &&
          desktopRemovable && (
            <UninstallRow
              name={pkg.name}
              note={p.uninstallDesktopTip(pkg.name)}
              onUninstall={() => onDesktopRemove(desktop)}
            />
          )
        )}
      </div>
    </>
  )
}

/** The Plugins header's actions. `install` off where the page lists only what is installed: the
 *  ways in (the catalog, a Git repository) are on the Capabilities page. */
export function PluginActions({
  profile,
  install = true,
  checkForUpdates = false,
  pendingUpdates = 0,
  desktopPlans = [],
  onInstallDesktops
}: {
  profile: ProfileScope
  install?: boolean
  /** The agent's own Plugins page: offer the on-demand update check (never the classic header). */
  checkForUpdates?: boolean
  /** Installed plugins with an upstream update; the `···` menu badges Update all when > 0. */
  pendingUpdates?: number
  /** Repairs this machine can do for packages the selected profile has installed. */
  desktopPlans?: DesktopHalfPlan[]
  onInstallDesktops?: (plans: DesktopHalfPlan[]) => void
}) {
  const { t } = useI18n()
  const portal = usePortalShell()
  const d = t.settings.plugins
  const p = t.skills.plugins
  const requestGateway = useSettingsGatewayRequest()
  const owner = useSettingsOwner()
  const gatewayState = useStore($gatewayState)
  const scope = profileParam(profile)
  const auto = useStore($pluginAutoUpdate)
  const autoForScope = auto && auto.profile === scope && auto.ownerKey === requestGateway.ownerKey ? auto : null
  const updateRunning = isPluginUpdateAllRunning(useStore($pluginUpdateAllRunning), scope, requestGateway.ownerKey)
  const [checking, setChecking] = useState(false)

  const runCheckForUpdates = async () => {
    if (checking) {
      return
    }

    setChecking(true)

    try {
      await checkPluginUpdates(requestGateway, scope, p)
    } finally {
      setChecking(false)
    }
  }

  useEffect(() => {
    if (portal && !checkForUpdates && gatewayState === 'open') {
      void loadPluginAutoUpdate(requestGateway, scope).catch(() => undefined)
    }
  }, [checkForUpdates, gatewayState, portal, requestGateway, scope])

  // Foundations 03.1 / HADESK-624: the redesigned tab row keeps two 32px icon controls — `+`
  // (Install from Git) and `···` (this menu), grouped into Updates and Local Files so the actions
  // read as the groups they belong to.
  if (portal && !checkForUpdates) {
    const runUpdateAll = async () => {
      if (updateRunning) {
        return
      }

      await updateAllPlugins(requestGateway, scope, owner, p)
    }

    const sectionClass =
      'px-2 pb-1 pt-0.5 text-[0.625rem] font-semibold uppercase tracking-wider text-(--ui-text-tertiary)'

    return (
      <>
        {desktopPlans.length > 0 && onInstallDesktops && (
          <Tip label={p.installMissingDesktopsTip}>
            <Button
              className="h-9 shrink-0 whitespace-nowrap"
              onClick={() => onInstallDesktops(desktopPlans)}
              size="sm"
              type="button"
              variant="secondary"
            >
              {p.installMissingDesktops(desktopPlans.length)}
            </Button>
          </Tip>
        )}
        {install && (
          <Tip label={d.installModal.installFromGit}>
            <Button
              aria-label={d.installModal.installFromGit}
              onClick={() =>
                openPluginInstallRequest({
                  profile: scope,
                  repo: '',
                  ...(requestGateway.ownerKey ? { legacyHint: 'agent' as const } : {})
                })
              }
              size="icon-sm"
              type="button"
              variant="ghost"
            >
              <Codicon name="add" />
            </Button>
          </Tip>
        )}
        <DropdownMenu>
          <Tip label={p.pluginOptions}>
            <DropdownMenuTrigger asChild>
              <Button aria-label={p.pluginOptions} size="icon-sm" type="button" variant="ghost">
                <MoreHorizontal className="size-4" />
              </Button>
            </DropdownMenuTrigger>
          </Tip>
          <DropdownMenuContent align="end" className="w-64">
            <DropdownMenuLabel className={sectionClass}>{p.updatesSection}</DropdownMenuLabel>
            {autoForScope && (
              <DropdownMenuItem
                aria-checked={autoForScope.autoApply}
                onSelect={event => {
                  // Keep the menu open so the switch is seen flipping.
                  event.preventDefault()
                  void setPluginAutoUpdate(requestGateway, scope, !autoForScope.autoApply).catch(err =>
                    notifyError(err, p.autoUpdateFailed)
                  )
                }}
                role="menuitemcheckbox"
              >
                <span className="flex min-w-0 flex-1 flex-col">
                  <span>{p.autoUpdate}</span>
                  <span className="text-(--ui-text-tertiary)">{p.autoUpdateHint}</span>
                </span>
                <span
                  aria-hidden="true"
                  className={cn(
                    'inline-flex h-4 w-7 shrink-0 items-center rounded-full border transition-colors',
                    autoForScope.autoApply
                      ? 'border-transparent bg-primary'
                      : 'border-[color-mix(in_srgb,var(--dt-foreground)_18%,transparent)] bg-[color-mix(in_srgb,var(--dt-background)_58%,var(--dt-input))]'
                  )}
                >
                  <span
                    className={cn(
                      'block size-3 rounded-full transition-transform',
                      autoForScope.autoApply ? 'translate-x-3.5 bg-background' : 'translate-x-0 bg-foreground'
                    )}
                  />
                </span>
              </DropdownMenuItem>
            )}
            <DropdownMenuItem disabled={checking} onSelect={() => void runCheckForUpdates()}>
              <RefreshCw className={cn('size-3.5', checking && 'animate-spin')} />
              <span>{checking ? p.checkingForUpdates : p.checkForUpdates}</span>
            </DropdownMenuItem>
            <DropdownMenuItem disabled={updateRunning} onSelect={() => void runUpdateAll()}>
              <RefreshCw className={cn('size-3.5', updateRunning && 'animate-spin')} />
              <span>{updateRunning ? p.updatingAll : p.updateAll}</span>
              {pendingUpdates > 0 && (
                <span className="ms-auto rounded-full bg-(--ui-bg-tertiary) px-1.5 text-[0.625rem] tabular-nums text-(--ui-text-secondary)">
                  {pendingUpdates}
                </span>
              )}
            </DropdownMenuItem>
            <DropdownMenuSeparator />
            <DropdownMenuLabel className={sectionClass}>{p.localFilesSection}</DropdownMenuLabel>
            {!requestGateway.ownerKey && (
              <DropdownMenuItem onSelect={() => void revealPluginsDir()}>
                <FolderOpen className="size-3.5" />
                <span>{d.openFolder}</span>
              </DropdownMenuItem>
            )}
            <DropdownMenuItem
              onSelect={() => {
                triggerHaptic('selection')
                void rescanAll(requestGateway, scope, owner)
              }}
            >
              <RefreshCw className="size-3.5" />
              <span className="flex min-w-0 flex-1 flex-col">
                <span>{p.reloadLocalPlugins}</span>
                <span className="text-(--ui-text-tertiary)">{p.reloadLocalPluginsHint}</span>
              </span>
            </DropdownMenuItem>
          </DropdownMenuContent>
        </DropdownMenu>
      </>
    )
  }

  return (
    <>
      <PluginUpdateAllActions checkForUpdates={checkForUpdates} scope={scope} />
      {desktopPlans.length > 0 && onInstallDesktops && (
        <Tip label={p.installMissingDesktopsTip}>
          <Button onClick={() => onInstallDesktops(desktopPlans)} size="xs" variant="outline">
            {p.installMissingDesktops(desktopPlans.length)}
          </Button>
        </Tip>
      )}
      {install && (
        <Button
          onClick={() =>
            openPluginInstallRequest({
              profile: scope,
              repo: '',
              ...(requestGateway.ownerKey ? { legacyHint: 'agent' as const } : {})
            })
          }
          size="xs"
          variant="textStrong"
        >
          {d.installModal.installFromGit}
        </Button>
      )}
      {!requestGateway.ownerKey && (
        <Tip label={d.openFolder}>
          <Button aria-label={d.openFolder} onClick={() => void revealPluginsDir()} size="icon-xs" variant="ghost">
            <FolderOpen />
          </Button>
        </Tip>
      )}
      <Tip label={d.rescan}>
        <Button
          aria-label={d.rescan}
          onClick={() => {
            triggerHaptic('selection')
            void rescanAll(requestGateway, scope, owner)
          }}
          size="icon-xs"
          variant="ghost"
        >
          <RefreshCw />
        </Button>
      </Tip>
    </>
  )
}

/** Installed packages retain both halves' controls in the native detail pane.
 *  Browse shares the Skills catalog; navigation and search belong to the shell. */
export const PluginsTab = memo(function PluginsTab({
  profile,
  scopeSelector,
  scopeLabel,
  query,
  onQueryChange,
  agentControls = true,
  agentLayout = false,
  installedOnly = false,
  drilldownActive = false,
  onDrilldownChange
}: {
  profile: ProfileScope
  query?: string
  onQueryChange?: (value: string) => void
  /** The profile selector governs only the Agent half, not the app-level Desktop half. */
  scopeSelector?: ReactNode
  /** Display name of the selected profile for the Agent half label. */
  scopeLabel?: string
  agentControls?: boolean
  agentLayout?: boolean
  /** The agent's own settings page: what it has installed, nothing to install. A dialog that embeds
   *  the agent layout (creating or editing a bot) keeps the library and its ways in. */
  installedOnly?: boolean
  /** A category drill-down owns the page header while open. */
  drilldownActive?: boolean
  onDrilldownChange?: (active: boolean) => void
}) {
  const { t } = useI18n()
  const owner = useSettingsOwner()
  const redesigned = useStore($capabilitiesManagedPerAgent)
  const p = t.skills.plugins
  const requestGateway = useSettingsGatewayRequest()
  const toggleDesktopPlugin = useDesktopPluginToggle()
  const [desktopBusyId, setDesktopBusyId] = useState<string | null>(null)

  const desktopRecords = useStore($pluginRecords)
  const loadedRows = useStore($agentPlugins)
  const loadedOwnerKey = useStore($agentPluginsOwnerKey)
  const loadedProfile = useStore($agentPluginsProfile)
  const ownsList = loadedOwnerKey === requestGateway.ownerKey && loadedProfile === profileParam(profile)
  const agentRows = useMemo(() => (ownsList ? loadedRows : []), [loadedRows, ownsList])
  const status = useStore($agentPluginsStatus)
  const error = useStore($agentPluginsError)
  const gatewayState = useStore($gatewayState)
  const busyKey = useStore($agentPluginBusy)
  const pendingRestart = useStore($agentPluginsPendingRestart)
  const restarting = useStore($gatewayRestarting)

  const scope = profileParam(profile)
  const label = scopeLabel ?? scope ?? t.skills.plugins.defaultProfile

  // Restart the gateway these toggles reached: an embedded owner's, on its connection; otherwise the
  // active socket's, for the profile the requests named (unset → the active one). A classic scope
  // selector's connection is not where `requestGateway` sent them.
  const triggerRestart = useCallback(() => {
    void runGatewayRestart(owner ?? scope ?? undefined)
  }, [owner, scope])

  const notifyIfRestartRequired = useCallback(
    (key: string, name: string, result: AgentPluginToggleResult, enable: boolean) => {
      // Only a reply that marked the entry raises its toast: one the store dropped (it predates a teardown) does not.
      const pending = isAgentPluginRestartRequired(
        $agentPluginsPendingRestart.get(),
        key,
        scope,
        requestGateway.ownerKey
      )

      if (!enable || !result.ok || !result.restartPending || !pending) {
        return
      }

      notify({
        id: agentPluginRestartNotificationId(key, scope, requestGateway.ownerKey),
        kind: 'warning',
        message: p.restartRequiredToast(name),
        action: {
          label: t.commandCenter.restartGateway,
          onClick: triggerRestart
        }
      })
    },
    [p, requestGateway.ownerKey, scope, t.commandCenter.restartGateway, triggerRestart]
  )

  useEffect(() => {
    if (gatewayState === 'open') {
      void loadAgentPlugins(requestGateway, scope)
    }
  }, [requestGateway, scope, gatewayState])

  // An agent's Plugins page splits the app's desktop plugins into their own
  // "Runs in the app" section (agent-catalog-sections.ts): they are app-wide,
  // user-toggleable, and never agent-owned copies. This is the same inventory
  // the classic page lists — a unified package's desktop half joins its agent
  // package, and a standalone desktop plugin keeps its own row.
  const packages = useMemo(
    () => mergePluginPackages(Object.values(desktopRecords), agentRows.filter(isDesktopRelevantPlugin)),
    [agentRows, desktopRecords]
  )

  // Repairs this machine can do with what the backend and the app each recorded. Empty in a
  // browser-hosted tab (no Electron installer), on an agent's own page (its list drops the app's
  // Desktop records, so every half would look missing), and for rows with no provable source.
  const desktopPlans = useMemo(
    () =>
      !owner && window.hermesDesktop?.installDesktopPlugin
        ? packages.map(desktopHalfPlan).filter((plan): plan is DesktopHalfPlan => plan !== null)
        : [],
    [owner, packages]
  )

  const plansByKey = useMemo(() => new Map(desktopPlans.map(plan => [plan.key, plan])), [desktopPlans])

  const [selectedEntryId, setSelectedEntryId] = useState<string | null>(null)

  const packageForTarget = useCallback(
    (target: string) =>
      packages.find(pkg => [pkg.key, pkg.agent?.key, pkg.agent?.name, pkg.desktop?.id].includes(target)),
    [packages]
  )

  useDeepLinkHighlight({
    param: 'plugin',
    ready: target => Boolean(packageForTarget(target)),
    elementId: target => {
      const pkg = packageForTarget(target)

      return pluginElementId(pkg?.agent?.key ?? pkg?.agent?.name ?? pkg?.desktop?.id ?? target)
    },
    onResolve: useCallback(
      (target: string) => {
        const pkg = packageForTarget(target)

        if (pkg) {
          onQueryChange?.('')
          setSelectedEntryId(`installed:${pkg.key}`)
        }
      },
      [onQueryChange, packageForTarget]
    )
  })

  // One update path for the detail pane's button and the installed-only row's: re-pin/pull, then rescan
  // so a unified package's desktop half follows the agent half.
  const handleAgentUpdate = useCallback(
    (row: AgentPluginRow) => {
      void runPluginUpdate(requestGateway, row, scope, p).then(outcome => {
        if (outcome.kind === 'applied') {
          void rescanAll(requestGateway, scope, owner)
        }
      })
    },
    [owner, p, requestGateway, scope]
  )

  const installedEntries = useMemo(() => {
    const updateKeys = new Set<string>()

    for (const pkg of packages) {
      if (pkg.agent?.update_available) {
        updateKeys.add(pkg.key)
      }
    }

    return parseCatalog(
      'plugins',
      packages.map(pkg => ({
        name: pkg.name,
        identifier: pkg.key,
        description: pkg.description,
        category: pkg.kind === 'desktop' ? 'desktop' : 'general',
        tier: pkg.agent?.catalog_tier ?? pkg.agent?.source ?? pkg.desktop?.kind ?? '',
        repo: pkg.desktop?.packageOrigin?.repo ?? '',
        sha: pkg.agent?.installed_sha ?? pkg.desktop?.packageOrigin?.sha ?? '',
        version: pkg.agent?.version ?? ''
      }))
    ).map(entry => ({
      ...entry,
      id: `installed:${entry.identifier}`,
      updateAvailable: updateKeys.has(entry.identifier)
    }))
  }, [packages])

  const packageById = useMemo(() => new Map(packages.map(pkg => [`installed:${pkg.key}`, pkg])), [packages])

  const installedByCatalogName = useMemo(() => {
    const byName = new Map<string, CatalogEntry>()

    for (const entry of installedEntries) {
      const pkg = packageById.get(entry.id)
      const name = pkg?.agent?.catalog_name ?? pkg?.desktop?.packageOrigin?.catalogName

      if (name) {
        byName.set(name, entry)
      }
    }

    return byName
  }, [installedEntries, packageById])

  const matchInstalled = useCallback(
    (entry: CatalogEntry) => installedByCatalogName.get(entry.name),
    [installedByCatalogName]
  )

  // Stable identity so CatalogBrowser's memoArgs(catalogResults) hits across re-renders instead of
  // re-filtering and re-sorting the entire catalog on every keystroke, click, or busy-state tick.
  const isInstalled = useCallback((entry: CatalogEntry) => packageById.has(entry.id), [packageById])

  // Filter after matching the feed against this profile. Removing a default makes it
  // discoverable again; the installed page always keeps its controls and updates.
  const isPreinstalled = useCallback(
    (entry: CatalogEntry) => packageById.get(entry.id)?.agent?.catalog_default === true,
    [packageById]
  )

  const handleAgentRemove = useCallback(
    (row: AgentPluginRow, desktop: null | PluginRecord) =>
      void runAgentPluginUninstall(requestGateway, row, desktop, { owner, scope, scopeLabel: label }, p),
    [label, owner, p, requestGateway, scope]
  )

  const handleDesktopRemove = useCallback(
    (record: PluginRecord) => void runDesktopPluginUninstall(requestGateway, record, scope, p),
    [p, requestGateway, scope]
  )

  // One switch turns a package on or off whole — its agent half for the selected profile and its
  // desktop half — in classic and on the redesign's Capabilities inventory alike. An agent's own
  // Plugins column (the redesign's agent settings) switches only that agent's half: the per-agent
  // override on top of what the inventory set.
  const perAgent = redesigned && agentControls

  const toggleListedDesktop = useCallback(
    (record: PluginRecord, on: boolean) => {
      setDesktopBusyId(record.id)
      void toggleDesktopPlugin(record, on, profile, label).finally(() => setDesktopBusyId(null))
    },
    [label, profile, toggleDesktopPlugin]
  )

  const packageSwitch = useCallback(
    (pkg: PluginPackage) => {
      const { agent, desktop } = pkg
      // A desktop-only package has no agent half, so its switch is the desktop
      // plugin's own — plus the toolset it gates on THIS agent's backend.
      const desktopOnly = Boolean(owner && !agent && desktop)

      const setEnabled = (enable: boolean) => {
        if (agent?.key) {
          const agentKey = agent.key
          void toggleAgentPlugin(requestGateway, agentKey, enable, p.toggleFailed(agent.name), scope).then(result =>
            notifyIfRestartRequired(agentKey, pkg.name, result, enable)
          )
        } else if (desktopOnly && desktop) {
          toggleListedDesktop(desktop, enable)

          return
        }

        if (!perAgent && desktop) {
          void setPluginEnabled(desktop.id, enable)
        }
      }

      // On only when every half it actuates is on: a package whose desktop half
      // is off (pane missing) must not read On just because its agent half is.
      const on = perAgent
        ? agent
          ? agent.status === 'enabled'
          : desktop?.status !== 'disabled'
        : (!agent || agent.status === 'enabled') && (!desktop || desktop.status !== 'disabled')

      if (perAgent && !agent && !desktopOnly) {
        return null
      }

      // The badge follows the agent half, as the banner and the detail notice do: a desktop half the user
      // left off keeps the package switch off, but the agent half still waits on the restart.
      const needsRestart = Boolean(
        agent?.status === 'enabled' &&
        agent.key &&
        isAgentPluginRestartRequired(pendingRestart, agent.key, scope, requestGateway.ownerKey)
      )

      const control = (
        <CatalogSwitch
          aria-label={pkg.name}
          checked={on}
          disabled={
            agent
              ? !agent.key || busyKey === (agent.key ?? agent.name) || busyKey === agent.name
              : Boolean(desktop && desktopBusyId === desktop.id)
          }
          onCheckedChange={setEnabled}
          size="xs"
        />
      )

      return needsRestart ? (
        <span className="inline-flex shrink-0 items-center gap-2">
          <PluginRestartBadge />
          {control}
        </span>
      ) : (
        control
      )
    },
    [
      busyKey,
      desktopBusyId,
      notifyIfRestartRequired,
      owner,
      p,
      pendingRestart,
      perAgent,
      requestGateway,
      scope,
      toggleListedDesktop
    ]
  )

  const handleInstall = useCallback(
    (entry: CatalogEntry) => openCatalogPluginInstall(entry, scope, { tier: entry.source }),
    [scope]
  )

  // Card/row controls for an installed plugin: Update whenever its catalog or git target moved (the
  // market shows it on the card too). Removal is not a neighbourly click away from the switch: it
  // lives in the row's ⋯ menu, and every entry point confirms first.
  const installedRowUpdate = useCallback(
    (pkg: PluginPackage) => {
      const { agent, desktop } = pkg
      const busy = agent
        ? busyKey === (agent.key ?? agent.name) || busyKey === agent.name
        : Boolean(desktop && desktopBusyId === desktop.id)
      const updateLabel = agent ? p.updateToPin(updateTargetLabel(agent)) : ''

      return agent && agent.update_available ? (
        <Button
          aria-label={updateLabel}
          className={installedOnly ? undefined : 'whitespace-nowrap'}
          disabled={busy}
          key="update"
          onClick={() => handleAgentUpdate(agent)}
          size="xs"
          variant="textStrong"
        >
          {/* The market's narrow cards get the short label; the agent page spells out the target. */}
          {installedOnly ? updateLabel : t.common.update}
        </Button>
      ) : null
    },
    [busyKey, desktopBusyId, handleAgentUpdate, installedOnly, p, t.common.update]
  )

  // Uninstall lives behind the row's ⋯ menu, after the switch: removing a plugin must not sit one
  // stray click from turning it off. Only the agent page's row and a standalone desktop plugin own
  // removal here; the detail panel keeps its full-width UninstallRow.
  const installedRowMenu = useCallback(
    (pkg: PluginPackage) => {
      const { agent, desktop } = pkg
      const canUninstall = Boolean(installedOnly && agent && removableAgentPlugin(agent))
      const desktopRemovable = Boolean(
        installedOnly && desktop && desktop.kind === 'disk' && !desktop.packageName && !agent
      )

      if (!canUninstall && !desktopRemovable) {
        return null
      }

      const busy = agent
        ? busyKey === (agent.key ?? agent.name) || busyKey === agent.name
        : Boolean(desktop && desktopBusyId === desktop.id)
      const uninstall = () => {
        if (canUninstall && agent) {
          handleAgentRemove(agent, desktop ?? null)
        } else if (desktopRemovable && desktop) {
          handleDesktopRemove(desktop)
        }
      }

      return (
        <DropdownMenu>
          <DropdownMenuTrigger asChild>
            <Button
              aria-label={`${t.catalog.more}: ${pkg.name}`}
              disabled={busy}
              size="icon-xs"
              type="button"
              variant="ghost"
            >
              <MoreHorizontal className="size-4" />
            </Button>
          </DropdownMenuTrigger>
          <DropdownMenuContent align="end">
            <DropdownMenuItem disabled={busy} onSelect={uninstall} variant="destructive">
              <Trash2 className="size-3.5" />
              <span>{p.uninstall}</span>
            </DropdownMenuItem>
          </DropdownMenuContent>
        </DropdownMenu>
      )
    },
    [busyKey, desktopBusyId, handleAgentRemove, handleDesktopRemove, installedOnly, p.uninstall, t.catalog.more]
  )

  // One consent covers every planned repair: the sheet names each package, its recorded source and
  // the exact commit. Installs run one at a time, then the folders are rescanned so the rows flip
  // to their new state.
  const handleDesktopInstall = useCallback(
    (plans: DesktopHalfPlan[]) => {
      const install = window.hermesDesktop?.installDesktopPlugin

      if (!install || !plans.length) {
        return
      }

      void confirm({
        confirmLabel: p.installMissingDesktops(plans.length),
        description: p.installMissingDesktopsConsent(label),
        details: plans.map(plan => ({
          label: plan.name,
          value: `${plan.identifier} @ ${plan.sha.slice(0, 12)}`
        })),
        onConfirm: async () => {
          const summary = await installDesktopHalves(plans, payload => install(payload))

          await rescanAll(requestGateway, scope, owner)
          notify({
            detail:
              summary.rows
                .filter(row => row.status === 'failed')
                .map(row => `${row.name}: ${row.error || 'failed'}`)
                .join('\n') || undefined,
            kind: summary.failed ? 'warning' : 'success',
            message: p.installDesktopsDone(summary.installed, summary.failed)
          })
        },
        title: p.installMissingDesktops(plans.length)
      })
    },
    [label, owner, p, requestGateway, scope]
  )

  const renderInstalledAction = useCallback(
    (entry: CatalogEntry, surface: 'detail' | 'item' = 'item') => {
      const pkg = packageById.get(entry.id)

      if (!pkg) {
        return null
      }

      // The detail's own panel spells out update and uninstall; a row keeps them in its controls,
      // with removal after the switch in its ⋯ menu.
      const controls =
        surface === 'item' ? [installedRowUpdate(pkg), packageSwitch(pkg), installedRowMenu(pkg)] : [packageSwitch(pkg)]

      return pluginControlGroup(controls)
    },
    [installedRowMenu, installedRowUpdate, packageById, packageSwitch]
  )

  const renderInstalledDetail = useCallback(
    (entry: CatalogEntry) => {
      const pkg = packageById.get(entry.id)

      if (!pkg) {
        return null
      }

      const busy = pkg.agent ? busyKey === (pkg.agent.key ?? pkg.agent.name) || busyKey === pkg.agent.name : false
      const needsRestart = Boolean(
        pkg.agent?.status === 'enabled' &&
        pkg.agent.key &&
        isAgentPluginRestartRequired(pendingRestart, pkg.agent.key, scope, requestGateway.ownerKey)
      )

      return (
        <PackageRow
          agentControls={agentControls}
          busy={busy}
          desktopPlan={plansByKey.get(pkg.key) ?? null}
          key={pkg.key}
          onAgentRemove={handleAgentRemove}
          onAgentToggle={(row, enable) => {
            if (!row.key) {
              return
            }

            const rowKey = row.key
            void toggleAgentPlugin(requestGateway, rowKey, enable, p.toggleFailed(row.name), scope).then(result => {
              notifyIfRestartRequired(rowKey, pkg.name, result, enable)

              const half = pkg.desktop?.packageName

              if (!perAgent && result.ok && enable && half) {
                void enablePackageDesktopHalf(half, { keepUserChoice: true })
              }
            })
          }}
          onAgentUpdate={handleAgentUpdate}
          onDesktopInstall={plan => handleDesktopInstall([plan])}
          onDesktopRemove={handleDesktopRemove}
          pkg={pkg}
          profile={profile}
          restartNotice={
            needsRestart ? <PluginRestartInlineNotice onRestart={triggerRestart} restarting={restarting} /> : null
          }
          scope={scope}
          scopeLabel={label}
          scopeSelector={scopeSelector}
        />
      )
    },
    [
      agentControls,
      busyKey,
      handleAgentRemove,
      handleAgentUpdate,
      handleDesktopInstall,
      handleDesktopRemove,
      label,
      notifyIfRestartRequired,
      p,
      packageById,
      pendingRestart,
      perAgent,
      plansByKey,
      profile,
      requestGateway,
      restarting,
      scope,
      scopeSelector,
      triggerRestart
    ]
  )

  const pendingUpdateCount = useMemo(
    () => installedEntries.filter(entry => entry.updateAvailable).length,
    [installedEntries]
  )
  const updateAllRunning = isPluginUpdateAllRunning(useStore($pluginUpdateAllRunning), scope, requestGateway.ownerKey)
  const onUpdateAll = useCallback(
    () => void updateAllPlugins(requestGateway, scope, owner, p),
    [owner, p, requestGateway, scope]
  )

  const headerActions = useMemo(
    () => (
      <PluginActions
        checkForUpdates={installedOnly}
        desktopPlans={desktopPlans}
        install={!installedOnly || settingsOwnerElsewhere(owner)}
        onInstallDesktops={handleDesktopInstall}
        pendingUpdates={pendingUpdateCount}
        profile={profile}
      />
    ),
    [desktopPlans, handleDesktopInstall, installedOnly, owner, pendingUpdateCount, profile]
  )

  const pendingRestartNames = useMemo(() => {
    const keys = pendingRestartKeysInScope(pendingRestart, scope, requestGateway.ownerKey)

    if (keys.length === 0) {
      return []
    }

    const keySet = new Set(keys)

    return packages
      .filter(pkg => pkg.agent?.status === 'enabled' && pkg.agent.key && keySet.has(pkg.agent.key))
      .map(pkg => pkg.name)
  }, [packages, pendingRestart, requestGateway.ownerKey, scope])

  const notice = useMemo(() => {
    const loadAlert =
      status === 'error' ? (
        <CatalogAlert
          onRetry={() => void loadAgentPlugins(requestGateway, scope)}
          retryLabel={t.catalog.retry}
          title={p.loadFailed}
        >
          {error}
        </CatalogAlert>
      ) : null

    const restartAlert =
      pendingRestartNames.length > 0 ? (
        <PluginRestartBanner
          agentLayout={agentLayout}
          names={pendingRestartNames}
          onRestart={triggerRestart}
          restarting={restarting}
        />
      ) : null

    if (!loadAlert && !restartAlert) {
      return null
    }

    return (
      <>
        {loadAlert}
        {restartAlert}
      </>
    )
  }, [
    agentLayout,
    error,
    p.loadFailed,
    pendingRestartNames,
    requestGateway,
    restarting,
    scope,
    status,
    t.catalog.retry,
    triggerRestart
  ])

  return (
    <CatalogBrowser
      agentLayout={agentLayout}
      drilldownActive={drilldownActive}
      // Installing is the Capabilities page's, which reaches only the open machine's agents: an agent
      // on another machine keeps its one way in here.
      headerActions={headerActions}
      installedEntries={installedEntries}
      installedFailed={status === 'error'}
      // An agent's own Plugins page is its installed plugins and nothing else, like a phone's list
      // of installed apps: switch one, or uninstall it. Installing is the Capabilities page's.
      installedOnly={installedOnly}
      installedPending={status !== 'ready' || !ownsList}
      isInstalled={isInstalled}
      isSuperseded={installedOnly ? undefined : isPreinstalled}
      kind="plugins"
      matchInstalled={matchInstalled}
      notice={notice}
      onDrilldownChange={onDrilldownChange}
      // A plugin row's `source` IS its catalog tier (catalog-data.ts::catalogEntry);
      // CatalogEntry has no `tier` field, so don't "fix" this to entry.tier.
      onInstall={handleInstall}
      onQueryChange={onQueryChange}
      onUpdateAll={onUpdateAll}
      query={query}
      renderInstalledAction={renderInstalledAction}
      renderInstalledDetail={renderInstalledDetail}
      selectedEntryId={selectedEntryId}
      updateAllRunning={updateAllRunning}
    />
  )
})
