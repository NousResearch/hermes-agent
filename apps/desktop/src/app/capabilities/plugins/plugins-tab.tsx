import { useStore } from '@nanostores/react'
import { memo, type ReactNode, useCallback, useEffect, useMemo, useState } from 'react'

import { getToolsets, setToolsetEnabled } from '@/api/toolsets'
import { useGatewayRequest } from '@/app/gateway/hooks/use-gateway-request'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { Switch } from '@/components/ui/switch'
import { Tip } from '@/components/ui/tooltip'
import { revokeGrantsIfUninstalled } from '@/contrib/plugin-files'
import { $pluginRecords, enablePackageDesktopHalf, type PluginRecord, setPluginEnabled } from '@/contrib/plugins-store'
import { useContributions } from '@/contrib/react/use-contributions'
import { discoverRuntimePlugins, uninstallDiskPlugin } from '@/contrib/runtime-loader'
import { pluginSettingsRouteHref, SETTINGS_PLUGINS_AREA } from '@/contrib/settings-pages'
import type { ProfileScope } from '@/hermes'
import { useI18n } from '@/i18n'
import { DESKTOP_PLUGIN_TOOLSETS } from '@/lib/desktop-toolsets'
import { triggerHaptic } from '@/lib/haptics'
import { CheckCircle2, FolderOpen, Loader2, Monitor, Package, RefreshCw } from '@/lib/icons'
import { isBrowserHostedDesktop } from '@/lib/platform'
import { queryClient } from '@/lib/query-client'
import { cn } from '@/lib/utils'
import { removeDesktopPluginHalf } from '@/store/agent-plugins'
import {
  $agentPluginBusy,
  $agentPlugins,
  $agentPluginsError,
  $agentPluginsStatus,
  type AgentPluginRow,
  type AgentPluginServerState,
  type GatewayRequest,
  isDesktopRelevantPlugin,
  loadAgentPlugins,
  removeAgentPlugin,
  toggleAgentPlugin
} from '@/store/agent-plugins'
import { confirm } from '@/store/confirm'
import { notify, notifyError } from '@/store/notifications'
import { openCatalogPluginInstall } from '@/store/plugin-catalog-install'
import { openPluginInstallRequest } from '@/store/plugin-install-request'
import { desktopBackendKey, refreshUpdatedDesktopHalf } from '@/store/plugin-update-desktop'
import { $connection, $gatewayState } from '@/store/session'

import { Pill } from '../../settings/primitives'
import { useDeepLinkHighlight } from '../../settings/use-deep-link-highlight'
import { CatalogAlert } from '../catalog/catalog-alert'
import { CatalogBrowser } from '../catalog/catalog-browser'
import { type CatalogEntry, parseCatalog } from '../catalog/catalog-data'
import { CatalogSwitch } from '../catalog/catalog-switch'
import { TOOLSETS_QUERY_KEY } from '../toolsets/toolsets-data'

import { PluginFolderAccess } from './plugin-folder-access'
import { mergePluginPackages, type PackageKind, type PluginPackage } from './plugin-packages'
import { PluginPageAccess } from './plugin-page-access'
import { runPluginUpdate } from './plugin-update'
import { PluginUpdateAllActions } from './plugin-update-all'

/** Deep-link anchor for a package row (`/capabilities?tab=plugins&plugin=<key>`).
 *  Accepts the agent key, the agent name, or the desktop record id. */
export const pluginElementId = (target: string) => `plugin-${target}`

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

/** Copy any changed unified desktop halves into the app root FIRST, then
 *  rescan the root — a concurrent scan would read the pre-copy state. */
async function rescanAll(requestGateway: GatewayRequest, scope: null | string) {
  await window.hermesDesktop?.reconcileDesktopPlugins?.().catch(() => undefined)
  await discoverRuntimePlugins()
  await loadAgentPlugins(requestGateway, scope)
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

/** What the Update button moves to: the catalog's version label or short pin, else a git install's target. */
const updateTargetLabel = (agent: AgentPluginRow) =>
  agent.catalog_version ?? agent.catalog_sha?.slice(0, 8) ?? shortTarget(agent.update_target)

/** A full commit shortens to 8 characters; a feed version stays as it is. */
const shortTarget = (target?: string) => (target && /^[0-9a-f]{40}$/i.test(target) ? target.slice(0, 8) : (target ?? ''))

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

function PackageRow({
  pkg,
  scope,
  profile,
  scopeLabel,
  scopeSelector,
  busy,
  request,
  onAgentToggle,
  onAgentUpdate,
  onAgentRemove,
  onDesktopRemove,
  inventoryReady
}: {
  inventoryReady: boolean
  pkg: PluginPackage
  scope: null | string
  profile: ProfileScope
  scopeLabel: string
  scopeSelector?: ReactNode
  busy: boolean
  request: GatewayRequest
  onAgentToggle: (row: AgentPluginRow, enable: boolean) => void
  onAgentUpdate: (row: AgentPluginRow) => void
  onAgentRemove: (row: AgentPluginRow, desktop: null | PluginRecord) => void
  onDesktopRemove: (record: PluginRecord) => void
}) {
  const { t } = useI18n()
  const p = t.skills.plugins
  const d = t.settings.plugins
  const desktop = pkg.desktop
  const agent = pkg.agent
  const owner = desktop?.packageOwner
  const desktopSha = owner?.kind === 'remote' ? (owner.sha ?? desktop?.packageOrigin?.sha) : desktop?.packageOrigin?.sha
  const agentSha = agent?.installed_sha
  const shaMismatch = Boolean(desktopSha && agentSha && desktopSha.toLowerCase() !== agentSha.toLowerCase())
  const ownerLabel = owner?.kind === 'remote' ? owner.backend : owner?.kind === 'local' ? owner.home : 'unknown'
  // Settings live in Settings ▸ Plugins: a manifest `config_schema` gets an
  // automatic page there, a desktop half may register its own. The gear is
  // the shortcut to that page (#46600, #87934).
  const settingsPages = useContributions(SETTINGS_PLUGINS_AREA)
  const desktopSettings = Boolean(desktop && settingsPages.some(page => page.source === `plugin:${desktop.id}`))
  const agentSettings = Boolean(agent?.key) && Boolean(agent?.settings_schema?.length)
  const hasSettings = desktopSettings || agentSettings

  const openSettings = () => {
    // A desktop page absorbs the package's schema form as a sub-page, so its
    // plugin id is the one entry that covers both halves. The link carries
    // the profile THIS page has selected: Settings keeps its own scope, and
    // without the hand-off the page would open (and save) that one instead.
    const route = desktopSettings ? { plugin: desktop!.id } : { agent: agent!.key! }

    window.location.hash = `#${pluginSettingsRouteHref(route, scope)}`
  }

  const [desktopBusy, setDesktopBusy] = useState(false)
  const desktopOn = desktop ? desktop.status !== 'disabled' : false
  const agentOn = agent?.status === 'enabled'
  const agentToggleable = Boolean(agent?.key)
  // Only what lives under the profile's plugins dir ("user", or "git" when it
  // was cloned there) can be uninstalled here: bundled plugins are refused by
  // the backend and entrypoint (pip-installed) ones go with their package.
  const agentRemovable = agent?.source === 'user' || agent?.source === 'git'
  const unavailableServers = agent?.servers?.filter(server => server.state !== 'connected') ?? []
  // A STANDALONE desktop plugin (a folder in <HERMES_HOME>/desktop-plugins with
  // no agent package behind it) is deleted by Electron. A unified package's
  // desktop half is not offered here: uninstalling the agent half prunes it.
  const desktopRemovable = desktop?.kind === 'disk' && !desktop.packageName && !agent
  // Electron's desktop-half reconcile only walks THIS machine's homes, so a
  // package installed on a remote backend can never materialize here (#114079).
  const remoteBackend = useStore($connection)?.mode === 'remote'
  const backend = remoteBackend ? desktopBackendKey() : undefined
  const linkedRemote = Boolean(remoteBackend && agent && owner?.kind === 'local' && desktop?.packageLinked)
  const ownerMismatch = shaMismatch || Boolean(desktop?.packageConflict) || linkedRemote
  const orphan = inventoryReady && !agent && owner?.kind === 'remote' && backend && (owner.backend === backend || owner.backend === 'legacy')

  const reinstall = (overrideLinked: boolean) => {
    if (!agent) {return}
    setDesktopBusy(true)
    void refreshUpdatedDesktopHalf(agent, true, true, agent.catalog_name, agent.name, overrideLinked)
      .then(ok => { if (!ok) {notify({ kind: 'warning', message: p.updateDesktopPartial(pkg.name) })} })
      .catch(error => notifyError(error, p.updateFailed(pkg.name)))
      .finally(() => setDesktopBusy(false))
  }

  // #96969: when the feature's agent-side tools live in a toolset (the
  // built-in Kanban board has no agent-plugin half), the Desktop switch flips
  // that per-profile opt-in with the panel, through the same
  // PUT /api/tools/toolsets/{name} the Toolsets tab uses. The backend write
  // goes first and the panel follows what the backend actually holds, so a
  // failed write can't leave the two halves disagreeing. A rejected PUT may
  // still have committed (a timeout leaves it unknown), so re-read instead of
  // assuming a rollback; if even that fails the panel stays put and the
  // switch is live again for a retry.
  const toggleDesktop = async (id: string, on: boolean) => {
    const toolset = DESKTOP_PLUGIN_TOOLSETS[id]

    if (!toolset) {
      return setPluginEnabled(id, on)
    }

    setDesktopBusy(true)

    try {
      let toolsetOn: boolean | undefined

      try {
        await setToolsetEnabled(toolset, on, profile)
        toolsetOn = on
      } catch (err) {
        toolsetOn = await getToolsets(profile).then(
          list => list.find(row => row.name === toolset)?.enabled,
          () => undefined
        )

        if (toolsetOn !== on) {
          notifyError(err, p.toolsetToggleFailed(pkg.name))
        }
      }

      void queryClient.invalidateQueries({ queryKey: TOOLSETS_QUERY_KEY })

      if (toolsetOn === on) {
        await setPluginEnabled(id, on)
        notify({
          kind: 'success',
          message: on ? p.toolsetOn(pkg.name, scopeLabel) : p.toolsetOff(pkg.name, scopeLabel)
        })
      }
    } finally {
      setDesktopBusy(false)
    }
  }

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
            {ownerMismatch && (
              <div className="text-xs text-(--ui-danger,#f87171)" role="alert">
                {shaMismatch && desktopSha && agentSha ? p.desktopOwnerMismatch(ownerLabel, desktopSha.slice(0, 8), agentSha.slice(0, 8)) : desktop?.packageConflict ? p.desktopByteConflict(ownerLabel) : p.desktopLinkedConflict(ownerLabel)}
                {desktop?.packageName && window.hermesDesktop?.claimDesktopHalf && (
                  <Button disabled={desktopBusy} onClick={() => {
                    setDesktopBusy(true)
                    void window.hermesDesktop!.claimDesktopHalf!({ name: desktop.packageName!, owner: 'local' })
                      .then(async report => {
                        const refusal = report.refused.find(entry => entry.name === desktop.packageName)

                        if (refusal) {throw new Error(refusal.reason)}
                        await discoverRuntimePlugins()
                        const claimed = Object.values($pluginRecords.get()).find(record => record.packageName === desktop.packageName)

                        if (claimed?.packageOwner?.kind !== 'local') {throw new Error('Desktop half is not locally owned after claim')}
                      })
                      .catch(error => notifyError(error, p.updateFailed(pkg.name)))
                      .finally(() => setDesktopBusy(false))
                  }} size="xs" variant="outline">{p.desktopUseLocal}</Button>
                )}
                {agent && backend && agent.installed_repo && window.hermesDesktop?.installDesktopPlugin && (
                  <>
                    <Button disabled={desktopBusy} onClick={() => reinstall(false)} size="xs" variant="outline">{p.desktopReinstall(backend)}</Button>
                    {owner?.kind === 'local' && <Button disabled={desktopBusy} onClick={() => reinstall(true)} size="xs" variant="outline">{p.desktopReplaceLinked(backend)}</Button>}
                  </>
                )}
              </div>
            )}
            {orphan && desktop?.packageName && window.hermesDesktop?.releaseDesktopHalf && (
              <Button disabled={desktopBusy} onClick={() => {
                setDesktopBusy(true)
                void window.hermesDesktop!.releaseDesktopHalf!({ name: desktop.packageName!, owner: { kind: 'remote', backend } })
                  .then(async report => {
                    const refusal = report.refused.find(entry => entry.name === desktop.packageName)

                    if (refusal) {throw new Error(refusal.reason)}
                    await discoverRuntimePlugins()
                    await revokeGrantsIfUninstalled(desktop.id)
                  })
                  .catch(error => notifyError(error, p.uninstallFailed(pkg.name)))
                  .finally(() => setDesktopBusy(false))
              }} size="xs" variant="outline">{p.desktopRemoveOrphan}</Button>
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
          {/* Fixed slot for the settings gear: only plugins with a page in
            Settings ▸ Plugins (config_schema or a registered page) get one. */}
          <span className="flex size-7 shrink-0 items-center justify-center">
            {hasSettings && (
              <Tip label={p.settingsToggle(pkg.name)}>
                <Button aria-label={p.settingsToggle(pkg.name)} onClick={openSettings} size="icon" variant="ghost">
                  <Codicon name="settings-gear" size="0.85rem" />
                </Button>
              </Tip>
            )}
          </span>
        </div>

        <PluginFolderAccess name={pkg.name} plugin={desktop} />

        {/* The two halves. Desktop is app-level and reads the same whichever
          profile is selected; Agent follows the selector. A half the package
          lacks shows a dash; a half it has but which is missing on this side
          shows the install affordance. */}
        <HalfCell label={p.halfDesktop}>
          {desktop ? (
            <Switch
              aria-label={`${p.halfDesktop}: ${pkg.name}`}
              checked={desktopOn}
              disabled={desktopBusy}
              onCheckedChange={on => {
                triggerHaptic('selection')
                void toggleDesktop(desktop.id, on)
              }}
            />
          ) : pkg.desktopMissing ? (
            <Tip label={remoteBackend ? p.desktopHalfRemoteTip : p.desktopHalfPendingTip}>
              <span className="text-[0.65rem] text-(--ui-text-tertiary)">
                {remoteBackend ? p.desktopHalfRemote : p.desktopHalfPending}
              </span>
            </Tip>
          ) : (
            <Dash />
          )}
        </HalfCell>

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
              {agentToggleable ? (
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
              )}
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

export function PluginActions({ profile }: { profile: ProfileScope }) {
  const { t } = useI18n()
  const d = t.settings.plugins
  const { requestGateway } = useGatewayRequest()
  const scope = profileParam(profile)

  return (
    <>
      <PluginUpdateAllActions scope={scope} />
      <Button onClick={() => openPluginInstallRequest({ profile: scope, repo: '' })} size="xs" variant="textStrong">
        {d.installModal.installFromGit}
      </Button>
      <Tip label={d.openFolder}>
        <Button aria-label={d.openFolder} onClick={() => void revealPluginsDir()} size="icon-xs" variant="ghost">
          <FolderOpen />
        </Button>
      </Tip>
      <Tip label={d.rescan}>
        <Button
          aria-label={d.rescan}
          onClick={() => {
            triggerHaptic('selection')
            void rescanAll(requestGateway, scope)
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
  onQueryChange
}: {
  profile: ProfileScope
  query?: string
  onQueryChange?: (value: string) => void
  /** The profile selector governs only the Agent half, not the app-level Desktop half. */
  scopeSelector?: ReactNode
  /** Display name of the selected profile for the Agent half label. */
  scopeLabel?: string
}) {
  const { t } = useI18n()
  const p = t.skills.plugins
  const { requestGateway } = useGatewayRequest()

  const desktopRecords = useStore($pluginRecords)
  const agentRows = useStore($agentPlugins)
  const status = useStore($agentPluginsStatus)
  const error = useStore($agentPluginsError)
  const gatewayState = useStore($gatewayState)
  const busyKey = useStore($agentPluginBusy)

  const scope = profileParam(profile)
  const label = scopeLabel ?? scope ?? t.skills.plugins.defaultProfile

  useEffect(() => {
    if (gatewayState === 'open') {
      void loadAgentPlugins(requestGateway, scope)
    }
  }, [requestGateway, scope, gatewayState])

  const packages = useMemo(
    () => mergePluginPackages(Object.values(desktopRecords), agentRows.filter(isDesktopRelevantPlugin)),
    [agentRows, desktopRecords]
  )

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

  const agentBusy = (row: AgentPluginRow) => busyKey === (row.key ?? row.name) || busyKey === row.name

  const installedEntries = useMemo(
    () =>
      parseCatalog(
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
        updateAvailable: packages.some(pkg => pkg.key === entry.identifier && pkg.agent?.update_available)
      })),
    [packages]
  )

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

  const isInstalled = (entry: CatalogEntry) => packageById.has(entry.id)

  const handleAgentRemove = useCallback(
    (row: AgentPluginRow, desktop: null | PluginRecord) => {
      void confirm({
        confirmLabel: p.uninstall,
        description: p.uninstallConfirmBody(row.name, label),
        destructive: true,
        title: p.uninstallConfirmTitle(row.name)
      }).then(async ok => {
        if (!ok) {
          return
        }

        const backend = $connection.get()?.mode === 'remote' && !isBrowserHostedDesktop() ? desktopBackendKey() : undefined

        if (await removeAgentPlugin(requestGateway, row.name, p.uninstallFailed(row.name), scope)) {
          notify({ kind: 'success', message: p.uninstalled(row.name) })

          if (backend && window.hermesDesktop?.releaseDesktopHalf) {
            try {
              const report = await window.hermesDesktop.releaseDesktopHalf({ name: row.name, owner: { kind: 'remote', backend } })
              const refusal = report.refused.find(entry => entry.name === row.name)

              if (refusal) {notifyError(refusal.reason, p.uninstallFailed(row.name))}
            } catch (error) {
              notifyError(error, p.uninstallFailed(row.name))
            }
          }

          // Prunes the app-level desktop half whose source package just went
          // away; its folder grants go with it, and only then (another profile
          // may still install the package).
          void rescanAll(requestGateway, scope)
            .then(() => desktop && revokeGrantsIfUninstalled(desktop.id))
            .catch(error => notifyError(error, p.folderAccess.revokeFailed(row.name)))
        }
      })
    },
    [label, p, requestGateway, scope]
  )

  const handleDesktopRemove = useCallback(
    (record: PluginRecord) => {
      void confirm({
        confirmLabel: p.uninstall,
        description: p.uninstallDesktopConfirmBody(record.name),
        destructive: true,
        title: p.uninstallConfirmTitle(record.name)
      }).then(async ok => {
        if (!ok) {
          return
        }

        // A browser-hosted tab has no Electron to delete the folder: the host that serves it does.
        const result = await uninstallDiskPlugin(
          record.id,
          isBrowserHostedDesktop()
            ? ({ name }) => removeDesktopPluginHalf(requestGateway, { name, profile: scope })
            : undefined
        )

        if (result.ok) {
          notify({ kind: 'success', message: p.uninstalledDesktop(record.name) })
        } else {
          notifyError(result.error, p.uninstallFailed(record.name))
        }
      })
    },
    [p, requestGateway, scope]
  )

  // The card switch turns the whole package on or off, like a skill's; per-half
  // switches and Uninstall (with confirm) live in the detail's PackageRow.
  const packageSwitch = (pkg: PluginPackage) => {
    const { agent, desktop } = pkg

    const setEnabled = (enable: boolean) => {
      if (agent?.key) {
        void toggleAgentPlugin(requestGateway, agent.key, enable, p.toggleFailed(agent.name), scope)
      }

      if (desktop) {
        void setPluginEnabled(desktop.id, enable)
      }
    }

    // On only when every half it actuates is on: a package whose desktop half
    // is off (pane missing) must not read On just because its agent half is.
    const on = (!agent || agent.status === 'enabled') && (!desktop || desktop.status !== 'disabled')

    return (
      <CatalogSwitch
        aria-label={pkg.name}
        checked={on}
        disabled={agent ? !agent.key || agentBusy(agent) : false}
        onCheckedChange={setEnabled}
        size="xs"
      />
    )
  }

  const notice =
    status === 'error' ? (
      <CatalogAlert
        onRetry={() => void loadAgentPlugins(requestGateway, scope)}
        retryLabel={t.catalog.retry}
        title={p.loadFailed}
      >
        {error}
      </CatalogAlert>
    ) : null

  return (
    <CatalogBrowser
      headerActions={<PluginActions profile={profile} />}
      installedEntries={installedEntries}
      installedPending={status !== 'ready'}
      isInstalled={isInstalled}
      kind="plugins"
      matchInstalled={matchInstalled}
      notice={notice}
      // A plugin row's `source` IS its catalog tier (catalog-data.ts::catalogEntry);
      // CatalogEntry has no `tier` field, so don't "fix" this to entry.tier.
      onInstall={entry => openCatalogPluginInstall(entry, scope, { tier: entry.source })}
      onQueryChange={onQueryChange}
      query={query}
      renderInstalledAction={entry => {
        const pkg = packageById.get(entry.id)

        return pkg ? packageSwitch(pkg) : null
      }}
      renderInstalledDetail={entry => {
        const pkg = packageById.get(entry.id)

        if (!pkg) {
          return null
        }

        return (
          <PackageRow
            busy={pkg.agent ? agentBusy(pkg.agent) : false}
            inventoryReady={status === 'ready'}
            key={pkg.key}
            onAgentRemove={handleAgentRemove}
            onAgentToggle={(row, enable) => {
              if (!row.key) {
                return
              }

              void toggleAgentPlugin(requestGateway, row.key, enable, p.toggleFailed(row.name), scope).then(ok => {
                // Turning a unified package on turns its desktop half on too
                // (unless the user switched that half off on purpose). Off
                // stays per half: the desktop half is app-wide, and another
                // profile may still run the agent half.
                const half = pkg.desktop?.packageName

                if (ok && enable && half) {
                  void enablePackageDesktopHalf(half, { keepUserChoice: true })
                }
              })
            }}
            onAgentUpdate={row => {
              void runPluginUpdate(requestGateway, row, scope, p, $connection.get()?.mode === 'remote').then(outcome => {
                if (outcome.kind === 'applied') {
                  void rescanAll(requestGateway, scope)
                }
              })
            }}
            onDesktopRemove={handleDesktopRemove}
            pkg={pkg}
            profile={profile}
            request={requestGateway}
            scope={scope}
            scopeLabel={label}
            scopeSelector={scopeSelector}
          />
        )
      }}
      selectedEntryId={selectedEntryId}
    />
  )
})
