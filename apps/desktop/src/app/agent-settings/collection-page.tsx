import { useStore } from '@nanostores/react'
import { type ReactNode, useEffect, useRef, useState } from 'react'
import { useNavigate } from 'react-router'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger
} from '@/components/ui/dropdown-menu'
import { SearchField } from '@/components/ui/search-field'
import { Sheet, SheetCloseButton, SheetContent, SheetTitle } from '@/components/ui/sheet'
import { Switch } from '@/components/ui/switch'
import { $pluginRecords } from '@/contrib/plugins-store'
import { setSkillEnabled, setToolsetEnabled } from '@/hermes'
import { useI18n } from '@/i18n'
import { MoreHorizontal, Trash2 } from '@/lib/icons'
import { queryClient as sharedQueryClient } from '@/lib/query-client'
import { useRootAttribute } from '@/lib/root-attribute'
import { invalidateSlashCompletions } from '@/lib/slash-completion-cache'
import {
  $agentPlugins,
  $agentPluginsOwnerKey,
  $agentPluginsProfile,
  $agentPluginsStatus,
  type AgentPluginRow,
  isDesktopRelevantPlugin,
  loadAgentPlugins,
  toggleAgentPlugin
} from '@/store/agent-plugins'
import { notify } from '@/store/notifications'
import { defaultAgentDisplayName } from '@/store/profile'
import type { SkillInfo, ToolsetInfo } from '@/types/hermes'

import { DesktopHalfMismatchNotice } from '../capabilities/plugins/desktop-half-mismatch'
import { useDesktopPluginToggle } from '../capabilities/plugins/desktop-toggle'
import { pluginMayBeUnused, PluginUnusedControl } from '../capabilities/plugins/plugin-activity'
import { agentPackageName, desktopPackageName } from '../capabilities/plugins/plugin-packages'
import {
  removableAgentPlugin,
  rescanAll,
  runAgentPluginUninstall,
  runDesktopPluginUninstall
} from '../capabilities/plugins/plugin-uninstall'
import { runPluginUpdate, updateTargetLabel } from '../capabilities/plugins/plugin-update'
import { PluginUpdateAllActions } from '../capabilities/plugins/plugin-update-all'
import { skillsQueryKey, useSkillsQuery } from '../capabilities/skills/skills-data'
import { ToolsetDetail } from '../capabilities/toolsets/toolset-detail'
import { toolsetsQueryKey, useToolsetsQuery } from '../capabilities/toolsets/toolsets-data'
import { PageCard, PageSection } from '../redesign/page-section'
import { BrowserRealProfilePanel } from '../settings/browser-real-profile-panel'
import { ConfigSettings } from '../settings/config-settings'
import { toolsetDisplayLabel } from '../settings/helpers'
import { SettingsCard, SettingsDisclosure } from '../settings/settings-card'
import { useSettingsGatewayRequest } from '../settings/settings-owner-request'
import { VaultSettings } from '../settings/vault-settings'

import type { AgentCollection } from './agent-page-route'
import { agentPluginSettingsHref } from './agent-page-route'
import type { AgentRouteOwner } from './data'
import { useAgentOverviewCopy } from './overview-copy'
import { SheetError } from './overview-sheets'
import { AgentToolKeys } from './settings-editor'
import { useAgentSettingsLayoutCopy } from './settings-layout-copy'
import { agentCapabilityHref, agentSettingsFullHref } from './settings-routes'
import { useConfigFieldSave } from './use-config-field-save'

interface CollectionPageProps {
  collection: AgentCollection
  owner: AgentRouteOwner
}

/** Layer 2 (HADESK-380): each collection is a full page of names and switches. Every flip saves at
 *  once (the control is disabled while it is in flight and put back if the write fails), and a bulk
 *  action is one user action with an Undo toast. */
export function AgentCollectionPage({ collection, owner }: CollectionPageProps) {
  switch (collection) {
    case 'skills':
      return <SkillsCollection owner={owner} />
    case 'actions':
      return <ActionsCollection owner={owner} />
    case 'plugins':
      return <PluginsCollection owner={owner} />
    case 'memory':
      return <MemoryCollection owner={owner} />
    case 'browser':
      return <BrowserCollection owner={owner} />
  }
}

export interface CollectionItem {
  id: string
  name: string
  description?: string
  enabled: boolean
  needsSetup?: string
  /** A standalone desktop plugin can be removed from this app; bundled ones never can. */
  removable?: boolean
  /** False when the row has no settings page, hiding the gear its collection would otherwise show. */
  settings?: boolean
  /** The Update button's label, present only when an update is available. */
  update?: string
  /** A line under the row's text that states something the switch cannot (a desktop-half mismatch). */
  notice?: ReactNode
}

/** Desktop plugins are app-wide: the Plugins page lists them in their own section, outside the
 *  per-agent On/Off buckets, with the switch and app-wide removal they have on Capabilities. */
export interface CollectionAppWideSection {
  description: string
  items: readonly CollectionItem[]
  onRemove?: (item: CollectionItem) => Promise<unknown> | void
  onToggle: (item: CollectionItem, enabled: boolean) => Promise<void>
  title: string
}

/** What a row's status slot may do: it is disabled while the row's write is in flight, and its
 *  Turn off is the row's own switch-off (same owner, same failure banner). */
export interface CollectionRowStatusActions {
  disabled: boolean
  turnOff: () => Promise<void>
}

export interface SwitchCollectionProps {
  appWide?: CollectionAppWideSection
  bulkNoun: string
  failed: boolean
  findMore?: () => void
  items: readonly CollectionItem[]
  loading: boolean
  onConfigure?: (item: CollectionItem) => void
  /** Uninstall a `removable` row (it confirms first). */
  onRemove?: (item: CollectionItem) => Promise<unknown> | void
  onRetry: () => void
  onSetup?: (item: CollectionItem) => void
  onToggle: (item: CollectionItem, enabled: boolean) => Promise<void>
  onToggleAll: (enabled: boolean) => Promise<void>
  /** Apply the update a row's `update` label offers; the row is disabled until it settles. */
  onUpdate?: (item: CollectionItem) => Promise<void>
  /** A status control before a per-agent row's switch (Plugins: "Unused for N days"). Never drawn on
   *  app-wide rows: they are not this agent's to switch. */
  renderStatus?: (item: CollectionItem, actions: CollectionRowStatusActions) => ReactNode
  searchPlaceholder: string
  /** Extra toolbar controls beside the bulk switch (Plugins: update check, Update all). */
  toolbarActions?: ReactNode
}

/** The shared switch list: search when the list is long, On then Off, and a bulk action whose
 *  result carries Undo. */
export function SwitchCollection({
  appWide,
  bulkNoun,
  failed,
  findMore,
  items,
  loading,
  onConfigure,
  onRemove,
  onRetry,
  onSetup,
  onToggle,
  onToggleAll,
  onUpdate,
  renderStatus,
  searchPlaceholder,
  toolbarActions
}: SwitchCollectionProps) {
  const copy = useAgentOverviewCopy()
  const { t } = useI18n()
  const [search, setSearch] = useState('')
  const [pending, setPending] = useState<Set<string>>(new Set())
  const [banner, setBanner] = useState<null | { retry: () => void }>(null)
  const [bulkBusy, setBulkBusy] = useState(false)
  const appItems = appWide?.items ?? []
  const long = items.length + appItems.length > 8
  const needle = search.trim().toLocaleLowerCase()
  const matches = (item: CollectionItem) =>
    `${item.name}\n${item.description ?? ''}`.toLocaleLowerCase().includes(needle)
  const visible = needle ? items.filter(matches) : items
  const appVisible = needle ? appItems.filter(matches) : appItems
  const on = visible.filter(item => item.enabled && !item.needsSetup)
  const off = visible.filter(item => !item.enabled || item.needsSetup)

  /** One in-flight write per row: the row's controls are disabled until it settles. */
  async function withPending(item: CollectionItem, run: () => Promise<void>) {
    if (pending.has(item.id)) {
      return
    }

    setPending(previous => new Set(previous).add(item.id))

    try {
      await run()
    } finally {
      setPending(previous => {
        const next = new Set(previous)

        next.delete(item.id)

        return next
      })
    }
  }

  function flip(
    item: CollectionItem,
    enabled: boolean,
    toggle: (item: CollectionItem, enabled: boolean) => Promise<void> = onToggle
  ) {
    setBanner(null)

    return withPending(item, () =>
      toggle(item, enabled).catch(() => setBanner({ retry: () => void flip(item, enabled, toggle) }))
    )
  }

  async function bulk(enabled: boolean) {
    if (bulkBusy || !items.some(item => !item.needsSetup)) {
      return
    }

    setBulkBusy(true)
    setBanner(null)

    try {
      await onToggleAll(enabled)
    } catch {
      setBanner({ retry: () => void bulk(enabled) })
    } finally {
      setBulkBusy(false)
    }
  }

  const row = (
    item: CollectionItem,
    toggle: (item: CollectionItem, enabled: boolean) => Promise<void> = onToggle,
    remove?: (item: CollectionItem) => void,
    status?: SwitchCollectionProps['renderStatus']
  ) => (
    <div className="agent-collection-row" data-disabled={pending.has(item.id) ? '' : undefined} key={item.id}>
      <span className="agent-collection-row-text">
        <span className="agent-collection-row-title">{item.name}</span>
        {/* HADESK-305 §4: a row that needs setup says why under its name, no badge and no link. */}
        {item.needsSetup ? (
          <span className="agent-collection-row-reason" id={reasonId(item)}>
            {item.needsSetup}
          </span>
        ) : (
          item.description && <span className="agent-collection-row-description">{item.description}</span>
        )}
        {item.notice}
      </span>
      {item.needsSetup ? (
        // Set up stands where the switch goes; the switch returns once the row is set up.
        <Button
          aria-describedby={reasonId(item)}
          className="agent-collection-setup"
          onClick={() => onSetup?.(item)}
          size="sm"
          variant="secondary"
        >
          {copy.setUp}
        </Button>
      ) : (
        <>
          {status?.(item, {
            disabled: pending.has(item.id) || bulkBusy,
            // The review handles its own retry. Let the dialog see a failed save.
            turnOff: () => withPending(item, () => toggle(item, false))
          })}
          {onConfigure && item.settings !== false && (
            <Button
              aria-label={`${copy.settings}: ${item.name}`}
              onClick={() => onConfigure(item)}
              size="icon-xs"
              variant="ghost"
            >
              <Codicon aria-hidden name="settings" />
            </Button>
          )}
          {onUpdate && item.update && (
            <Button
              disabled={pending.has(item.id) || bulkBusy}
              onClick={() => void withPending(item, () => onUpdate(item))}
              size="xs"
              variant="text"
            >
              {item.update}
            </Button>
          )}
          <Switch
            aria-disabled={pending.has(item.id) || bulkBusy}
            aria-label={`${item.name}: ${item.enabled ? copy.on : copy.off}`}
            checked={item.enabled}
            disabled={pending.has(item.id) || bulkBusy}
            onCheckedChange={checked => void flip(item, checked, toggle)}
          />
          {remove && item.removable && (
            <DropdownMenu>
              <DropdownMenuTrigger asChild>
                <Button
                  aria-label={`${t.catalog.more}: ${item.name}`}
                  disabled={pending.has(item.id) || bulkBusy}
                  size="icon-xs"
                  type="button"
                  variant="ghost"
                >
                  <MoreHorizontal className="size-4" />
                </Button>
              </DropdownMenuTrigger>
              <DropdownMenuContent align="end">
                <DropdownMenuItem
                  disabled={pending.has(item.id) || bulkBusy}
                  onSelect={() =>
                    void withPending(item, async () => {
                      await remove(item)
                    })
                  }
                  variant="destructive"
                >
                  <Trash2 className="size-3.5" />
                  <span>{t.skills.plugins.uninstall}</span>
                </DropdownMenuItem>
              </DropdownMenuContent>
            </DropdownMenu>
          )}
        </>
      )}
    </div>
  )

  if (loading) {
    return (
      <div aria-busy="true" className="agent-collection">
        <PageSection heading="h3" title={copy.on}>
          <PageCard className="agent-overview-card">
            {Array.from({ length: 3 }, (_, index) => (
              <div aria-hidden className="agent-collection-row" key={index}>
                <span className="agent-collection-row-text">
                  <span className="agent-overview-skeleton" style={{ width: '9rem' }} />
                  <span className="agent-overview-skeleton mt-2" style={{ width: '6rem' }} />
                </span>
              </div>
            ))}
          </PageCard>
        </PageSection>
      </div>
    )
  }

  if (failed) {
    return (
      <div className="agent-collection agent-collection-failed">
        <p className="agent-collection-empty" role="alert">
          {copy.loadFailed}
        </p>
        <Button onClick={onRetry} variant="secondary">
          {copy.retry}
        </Button>
      </div>
    )
  }

  return (
    <div className="agent-collection">
      {banner && (
        <SheetError
          message={copy.saveFailed}
          onRetry={() => {
            banner.retry()
            setBanner(null)
          }}
          retryLabel={copy.tryAgain}
        />
      )}
      <div className="agent-collection-toolbar">
        {long && (
          <SearchField
            containerClassName="agent-collection-search"
            escapeClears
            onChange={setSearch}
            placeholder={searchPlaceholder}
            value={search}
            variant="box"
          />
        )}
        <Button
          disabled={bulkBusy || !items.some(item => !item.needsSetup)}
          onClick={() => void bulk(!items.filter(item => !item.needsSetup).every(item => item.enabled))}
          size="sm"
          variant="secondary"
        >
          {items.filter(item => !item.needsSetup).every(item => item.enabled) ? copy.turnAllOff : copy.turnAllOn}
        </Button>
        {toolbarActions}
        {findMore && (
          <Button onClick={findMore} size="sm" variant="textStrong">
            {copy.findMore}
            <Codicon aria-hidden name="chevron-right" />
          </Button>
        )}
      </div>
      {on.length > 0 && (
        <PageSection heading="h3" title={copy.on}>
          <PageCard className="agent-overview-card">
            {on.map(item => row(item, onToggle, onRemove, renderStatus))}
          </PageCard>
        </PageSection>
      )}
      {appWide && appVisible.length > 0 && (
        <PageSection description={appWide.description} heading="h3" title={appWide.title}>
          <PageCard className="agent-overview-card">
            {appVisible.map(item => row(item, appWide.onToggle, appWide.onRemove))}
          </PageCard>
        </PageSection>
      )}
      {off.length > 0 && (
        <PageSection heading="h3" title={copy.off}>
          <PageCard className="agent-overview-card">
            {off.map(item => row(item, onToggle, onRemove, renderStatus))}
          </PageCard>
        </PageSection>
      )}
      {!visible.length && !appVisible.length && <p className="agent-collection-empty">{copy.noItems}</p>}
      <span className="sr-only">{bulkNoun}</span>
    </div>
  )
}

/** The id the Set up button points its description at. */
function reasonId(item: CollectionItem): string {
  return `agent-collection-reason-${item.id.replace(/[^\w-]/g, '_')}`
}

export function bulkDelta(items: readonly CollectionItem[], enabled: boolean): CollectionItem[] {
  return items.filter(item => !item.needsSetup && item.enabled !== enabled)
}

/** Optimistic enable state in the shared cache, undone on a failed write. */
function setEnabledInCache<T extends { name: string; enabled: boolean }>(
  key: readonly unknown[],
  names: Set<string>,
  value: boolean
) {
  sharedQueryClient.setQueryData<T[]>(key, rows =>
    rows?.map(row => (names.has(row.name) ? { ...row, enabled: value } : row))
  )
}

function SkillsCollection({ owner }: { owner: AgentRouteOwner }) {
  const copy = useAgentOverviewCopy()
  const navigate = useNavigate()
  const skills = useSkillsQuery(owner)
  const key = skillsQueryKey(owner)
  const [busy, setBusy] = useState(false)

  async function setMany(targets: SkillInfo[], enabled: boolean) {
    const names = new Set(targets.map(skill => skill.name))
    await sharedQueryClient.cancelQueries({ queryKey: key, exact: true })
    setEnabledInCache<SkillInfo>(key, names, enabled)
    let succeeded = 0

    try {
      for (const [index, skill] of targets.entries()) {
        await setSkillEnabled(skill.name, enabled, owner)
        succeeded = index + 1
      }
    } catch (error) {
      // Only the item that failed and the ones never attempted go back; the server already has
      // the succeeded prefix, and Undo must not claim it did not.
      setEnabledInCache<SkillInfo>(key, new Set(targets.slice(succeeded).map(skill => skill.name)), !enabled)
      throw error
    } finally {
      invalidateSlashCompletions()
      void sharedQueryClient.invalidateQueries({ queryKey: key, exact: true })
    }
  }

  const items: CollectionItem[] = (skills.data ?? []).map(skill => ({
    description: skill.description || undefined,
    enabled: skill.enabled,
    id: skill.name,
    name: skill.name
  }))

  return (
    <SwitchCollection
      bulkNoun={copy.skills}
      failed={skills.isError}
      findMore={() => navigate(agentCapabilityHref('skills', owner))}
      items={items}
      loading={skills.isPending}
      onRetry={() => void skills.refetch()}
      onToggle={async (item, enabled) => {
        const skill = skills.data?.find(row => row.name === item.id)

        if (skill) {
          await setMany([skill], enabled)
        }
      }}
      onToggleAll={async enabled => {
        if (busy) {
          return
        }

        const changed = (skills.data ?? []).filter(skill => skill.enabled !== enabled)

        if (!changed.length) {
          return
        }

        setBusy(true)

        try {
          await setMany(changed, enabled)
          notify({
            action: {
              label: copy.undo,
              onClick: () =>
                void setMany(
                  changed.filter(skill => skills.data?.some(row => row.name === skill.name)),
                  !enabled
                )
            },
            kind: 'success',
            message: copy.bulkDone(changed.length, enabled),
            title: copy.skills
          })
        } finally {
          setBusy(false)
        }
      }}
      searchPlaceholder={copy.searchPlaceholder(items.length, copy.skills.toLocaleLowerCase())}
    />
  )
}

export function ActionsCollection({ owner }: { owner: AgentRouteOwner }) {
  const copy = useAgentOverviewCopy()
  const { t } = useI18n()
  const layout = useAgentSettingsLayoutCopy()
  const navigate = useNavigate()
  const tools = useToolsetsQuery(owner)
  const key = toolsetsQueryKey(owner)
  const importInputRef = useRef<HTMLInputElement | null>(null)
  const [setup, setSetup] = useState<ToolsetInfo | null>(null)
  const [busy, setBusy] = useState(false)
  useRootAttribute('data-agent-sheet', setup !== null)

  async function setMany(targets: ToolsetInfo[], enabled: boolean) {
    const names = new Set(targets.map(toolset => toolset.name))
    await sharedQueryClient.cancelQueries({ queryKey: key, exact: true })
    setEnabledInCache<ToolsetInfo>(key, names, enabled)
    let succeeded = 0

    try {
      for (const [index, toolset] of targets.entries()) {
        await setToolsetEnabled(toolset.name, enabled, owner)
        succeeded = index + 1
      }
    } catch (error) {
      setEnabledInCache<ToolsetInfo>(
        key,
        new Set(targets.slice(succeeded).map(toolset => toolset.name)),
        !enabled
      )
      throw error
    } finally {
      invalidateSlashCompletions()
      void sharedQueryClient.invalidateQueries({ queryKey: key, exact: true })
    }
  }

  const items: CollectionItem[] = (tools.data ?? []).map(toolset => ({
    description: toolset.description || undefined,
    enabled: toolset.enabled,
    id: toolset.name,
    name: toolsetDisplayLabel(toolset),
    needsSetup: toolset.configured ? undefined : copy.needsKey
  }))

  return (
    <>
      <SwitchCollection
        bulkNoun={copy.actions}
        failed={tools.isError}
        findMore={() => navigate(agentCapabilityHref('toolsets', owner))}
        items={items}
        loading={tools.isPending}
        onConfigure={item => setSetup(tools.data?.find(row => row.name === item.id) ?? null)}
        onRetry={() => void tools.refetch()}
        onSetup={item => setSetup(tools.data?.find(row => row.name === item.id) ?? null)}
        onToggle={async (item, enabled) => {
          const toolset = tools.data?.find(row => row.name === item.id)

          if (toolset) {
            await setMany([toolset], enabled)
          }
        }}
        onToggleAll={async enabled => {
          if (busy) {
            return
          }

          const changed = (tools.data ?? []).filter(
            toolset => toolset.configured && toolset.enabled !== enabled
          )

          if (!changed.length) {
            return
          }

          setBusy(true)

          try {
            await setMany(changed, enabled)
            notify({
              action: {
                label: copy.undo,
                onClick: () => {
                  void setMany(
                    changed.filter(toolset => tools.data?.some(row => row.name === toolset.name)),
                    !enabled
                  ).catch(() => {})
                }
              },
              kind: 'success',
              message: copy.bulkDone(changed.length, enabled),
              title: copy.actions
            })
          } finally {
            setBusy(false)
          }
        }}
        searchPlaceholder={copy.searchPlaceholder(items.length, copy.actions.toLocaleLowerCase())}
      />
      {/* The context engine is a choice, not an action switch: point to where it is picked. */}
      <button className="agent-sheet-more" onClick={() => navigate(agentSettingsFullHref(owner, 'memory'))} type="button">
        {copy.contextEngineLink}
        <Codicon aria-hidden name="chevron-right" />
      </button>
      <SettingsDisclosure description={layout.summaries.tools} title={t.settings.sections.advanced}>
        <AgentToolKeys owner={owner} />
        <ConfigSettings activeSectionId="advanced" importInputRef={importInputRef} subpage="tools" />
      </SettingsDisclosure>
      {setup && (
        <Sheet onOpenChange={open => !open && setSetup(null)} open>
          <SheetContent className="agent-sheet" data-page-surface="" showCloseButton={false}>
            <div className="agent-sheet-toprow">
              <SheetCloseButton aria-label={t.common.close} asDialogClose className="agent-sheet-close" srLabel={t.common.close} />
            </div>
            <header className="agent-sheet-header">
              <SheetTitle className="agent-sheet-title">{toolsetDisplayLabel(setup)}</SheetTitle>
              {!setup.configured && <p className="agent-sheet-description">{copy.needsKey}</p>}
            </header>
            <div className="agent-sheet-body">
              <ToolsetDetail
                onConfiguredChange={() => void tools.refetch()}
                profile={owner}
                toolCalls={{}}
                toolset={setup}
              />
            </div>
          </SheetContent>
        </Sheet>
      )}
    </>
  )
}

export function PluginsCollection({ owner }: { owner: AgentRouteOwner }) {
  const copy = useAgentOverviewCopy()
  const { t } = useI18n()
  const navigate = useNavigate()
  const request = useSettingsGatewayRequest()
  const rows = useStore($agentPlugins)
  const desktopRecords = useStore($pluginRecords)
  const toggleDesktop = useDesktopPluginToggle()
  const ownerKey = useStore($agentPluginsOwnerKey)
  const loadedProfile = useStore($agentPluginsProfile)
  const status = useStore($agentPluginsStatus)
  const owned = status === 'ready' && ownerKey === request.ownerKey && loadedProfile === owner.profile
  const [busy, setBusy] = useState(false)
  const p = t.skills.plugins

  useEffect(() => {
    if (!owned) {
      void loadAgentPlugins(request, owner.profile)
    }
  }, [owned, request, owner.profile])

  const installed = rows.filter(row => isDesktopRelevantPlugin(row))
  const rowFor = (item: CollectionItem) => installed.find(candidate => (candidate.key ?? candidate.name) === item.id)
  const desktopHalfOf = (row: AgentPluginRow) =>
    Object.values(desktopRecords).find(record => desktopPackageName(record) === agentPackageName(row)) ?? null
  const items: CollectionItem[] = installed.map(row => ({
    description: row.description,
    enabled: row.status === 'enabled',
    id: row.key ?? row.name,
    name: row.name,
    notice: (
      <DesktopHalfMismatchNotice
        agent={row}
        agentLabel={defaultAgentDisplayName(owner.profile)}
        desktop={desktopHalfOf(row)}
        profile={owner.profile}
      />
    ),
    removable: removableAgentPlugin(row),
    settings: Boolean(row.key && row.settings_schema?.length),
    // Catalog installs record the reviewed SHA as `pinned_sha`, so every catalog row carries one.
    // `update_available` is the real signal that the catalog pin moved past the installed SHA.
    update: row.update_available ? p.updateToPin(updateTargetLabel(row)) : undefined
  }))
  const desktopPlugins = new Map(Object.values(desktopRecords).map(record => [`desktop:${record.id}`, record]))
  const appWideItems: CollectionItem[] = [...desktopPlugins].map(([id, record]) => ({
    description: record.description,
    enabled: record.status !== 'disabled',
    id,
    name: record.name,
    removable: record.kind === 'disk' && !record.packageName,
    settings: false
  }))

  function openSettings(item: CollectionItem) {
    const row = rowFor(item)

    if (row?.key) {
      void navigate(agentPluginSettingsHref(owner, row.key))
    }
  }

  async function setMany(targets: CollectionItem[], enabled: boolean) {
    let saved = true

    try {
      for (const item of targets) {
        const row = rows.find(candidate => (candidate.key ?? candidate.name) === item.id)

        if (!row) {
          continue
        }

        const result = await toggleAgentPlugin(request, row.key ?? row.name, enabled, copy.saveFailed, owner.profile)

        if (!result.ok) {
          saved = false
        }
      }

      return saved
    } finally {
      // The store patches each successful toggle itself; the reload settles the ones that failed.
      void loadAgentPlugins(request, owner.profile)
    }
  }

  async function setDesktop(item: CollectionItem, enabled: boolean) {
    const record = desktopPlugins.get(item.id)

    if (record) {
      await toggleDesktop(record, enabled, owner, owner.profile)
    }
  }

  async function update(item: CollectionItem) {
    const row = rowFor(item)

    if (row && (await runPluginUpdate(request, row, owner.profile, p)).kind === 'applied') {
      await rescanAll(request, owner.profile, owner)
    }
  }

  function remove(item: CollectionItem) {
    const row = rowFor(item)

    if (!row) {
      return
    }

    // A unified package's desktop half goes with its agent half; its folder grants follow.
    const desktop = desktopHalfOf(row)

    return runAgentPluginUninstall(
      request,
      row,
      desktop,
      { owner, scope: owner.profile, scopeLabel: defaultAgentDisplayName(owner.profile) },
      p
    )
  }

  function removeDesktop(item: CollectionItem) {
    const record = desktopPlugins.get(item.id)

    return record ? runDesktopPluginUninstall(request, record, owner.profile, p) : undefined
  }

  return (
    <SwitchCollection
      appWide={{
        description: copy.runsInAppHint,
        items: appWideItems,
        onRemove: removeDesktop,
        onToggle: setDesktop,
        title: copy.runsInApp
      }}
      bulkNoun={copy.plugins}
      failed={status === 'error'}
      findMore={() => navigate(agentCapabilityHref('plugins', owner))}
      items={items}
      loading={!owned && status !== 'error'}
      onConfigure={openSettings}
      onRemove={remove}
      onRetry={() => void loadAgentPlugins(request, owner.profile)}
      onToggle={async (item, enabled) => {
        if (!(await setMany([item], enabled))) {
          throw new Error(copy.saveFailed)
        }
      }}
      onToggleAll={async enabled => {
        if (busy) {
          return
        }

        const changed = items.filter(item => item.enabled !== enabled)

        if (!changed.length) {
          return
        }

        setBusy(true)

        try {
          if (!(await setMany(changed, enabled))) {
            throw new Error(copy.saveFailed)
          }
          notify({
            action: {
              label: copy.undo,
              onClick: () => void setMany(changed.filter(item => items.some(row => row.id === item.id)), !enabled)
            },
            kind: 'success',
            message: copy.bulkDone(changed.length, enabled),
            title: copy.plugins
          })
        } finally {
          setBusy(false)
        }
      }}
      onUpdate={update}
      renderStatus={(item, { disabled, turnOff }) => {
        const row = rowFor(item)

        // This page switches the agent half only, so the review never claims an app-wide effect.
        // Keyed by owner: a review opened for one agent never survives onto another's list.
        return row && pluginMayBeUnused(row) ? (
          <PluginUnusedControl
            agent={row}
            disabled={disabled}
            key={JSON.stringify([request.ownerKey, owner.profile, item.id])}
            onDisable={turnOff}
          />
        ) : null
      }}
      searchPlaceholder={copy.searchPlaceholder(items.length + appWideItems.length, copy.plugins.toLocaleLowerCase())}
      toolbarActions={<PluginUpdateAllActions checkForUpdates scope={owner.profile} />}
    />
  )
}

export function MemoryCollection({ owner }: { owner: AgentRouteOwner }) {
  const copy = useAgentOverviewCopy()
  const navigate = useNavigate()
  const { config, saveFields, get } = useConfigFieldSave(owner)
  const [pending, setPending] = useState<null | string>(null)
  const [banner, setBanner] = useState<null | { key: string; next: boolean }>(null)
  const enabled = (key: string) => get(key) !== false

  const items = [
    {
      description: copy.memoryDescription,
      id: 'memory.memory_enabled',
      name: copy.memory
    },
    {
      description: '',
      id: 'memory.user_profile_enabled',
      name: 'USER.md'
    }
  ]

  async function flip(key: string, next: boolean) {
    setPending(key)
    setBanner(null)

    try {
      await saveFields([{ key, value: next }])
    } catch {
      setBanner({ key, next })
    } finally {
      setPending(null)
    }
  }

  return (
    <div className="agent-collection">
      {banner && (
        <SheetError
          message={copy.saveFailed}
          onRetry={() => {
            if (banner) {
              void flip(banner.key, banner.next)
            }
          }}
          retryLabel={copy.retry}
        />
      )}
      <PageSection heading="h3" title={copy.on}>
        <PageCard className="agent-overview-card">
          {items.map(item => (
            <div className="agent-collection-row" key={item.id}>
              <span className="agent-collection-row-text">
                <span className="agent-collection-row-title">{item.name}</span>
                {item.description && <span className="agent-collection-row-description">{item.description}</span>}
              </span>
              <Switch
                aria-label={`${item.name}: ${enabled(item.id) ? copy.on : copy.off}`}
                checked={enabled(item.id)}
                disabled={pending === item.id || !config.data}
                onCheckedChange={checked => void flip(item.id, checked)}
              />
            </div>
          ))}
        </PageCard>
      </PageSection>
      <button className="agent-sheet-more" onClick={() => navigate(agentSettingsFullHref(owner, 'memory'))} type="button">
        {copy.moreSettings}
        <Codicon aria-hidden name="chevron-right" />
      </button>
    </div>
  )
}

export function BrowserCollection({ owner }: { owner: AgentRouteOwner }) {
  return (
    <div className="agent-collection agent-collection-config">
      <VaultSettings
        after={
          <SettingsCard>
            <BrowserRealProfilePanel profile={owner} />
          </SettingsCard>
        }
      />
    </div>
  )
}
