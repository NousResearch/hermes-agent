import { useStore } from '@nanostores/react'
import { useEffect, useRef, useState } from 'react'
import { useNavigate } from 'react-router'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { SearchField } from '@/components/ui/search-field'
import { Sheet, SheetCloseButton, SheetContent, SheetTitle } from '@/components/ui/sheet'
import { Switch } from '@/components/ui/switch'
import { $pluginRecords } from '@/contrib/plugins-store'
import { uninstallDiskPlugin } from '@/contrib/runtime-loader'
import { setSkillEnabled, setToolsetEnabled } from '@/hermes'
import { useI18n } from '@/i18n'
import { getServers, serverEnabled } from '@/lib/mcp-servers'
import { isBrowserHostedDesktop } from '@/lib/platform'
import { queryClient as sharedQueryClient } from '@/lib/query-client'
import { useRootAttribute } from '@/lib/root-attribute'
import { invalidateSlashCompletions } from '@/lib/slash-completion-cache'
import {
  $agentPlugins,
  $agentPluginsOwnerKey,
  $agentPluginsProfile,
  $agentPluginsStatus,
  isDesktopRelevantPlugin,
  loadAgentPlugins,
  removeDesktopPluginHalf,
  toggleAgentPlugin
} from '@/store/agent-plugins'
import { confirm } from '@/store/confirm'
import { notify, notifyError } from '@/store/notifications'
import type { SkillInfo, ToolsetInfo } from '@/types/hermes'

import { joinLocalServers } from '../capabilities/connectors/data/join'
import { useConnectorsListQuery, usePluginServers } from '../capabilities/connectors/data/queries'
import { deriveCards } from '../capabilities/connectors/derive'
import { isConnectedCard } from '../capabilities/connectors/redesign/taxonomy'
import type { HostedConnectorInput, LocalServerInput } from '../capabilities/connectors/types'
import { useDesktopPluginToggle } from '../capabilities/plugins/desktop-toggle'
import { skillsQueryKey, useSkillsQuery } from '../capabilities/skills/skills-data'
import { ToolsetDetail } from '../capabilities/toolsets/toolset-detail'
import { toolsetsQueryKey, useToolsetsQuery } from '../capabilities/toolsets/toolsets-data'
import { useHermesConfigRecord } from '../hooks/use-config-record'
import { PageCard, PageSection } from '../redesign/page-section'
import { StatusLabel } from '../redesign/status-label'
import { CONNECTIONS_ROUTE } from '../routes'
import { BrowserRealProfilePanel } from '../settings/browser-real-profile-panel'
import { ConfigSettings } from '../settings/config-settings'
import { toolsetDisplayLabel } from '../settings/helpers'
import { SettingsDisclosure } from '../settings/settings-card'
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
    case 'addons':
      return <AddonsCollection owner={owner} />
    case 'memory':
      return <MemoryCollection owner={owner} />
    case 'browser':
      return <BrowserCollection owner={owner} />
    case 'apps':
      return <AppsCollection owner={owner} />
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
}

/** Desktop plugins are app-wide: the Add-ons page lists them in their own section, outside the
 *  per-agent On/Off buckets, with the switch and app-wide removal they have on Capabilities. */
export interface CollectionAppWideSection {
  description: string
  items: readonly CollectionItem[]
  onRemove?: (item: CollectionItem) => void
  onToggle: (item: CollectionItem, enabled: boolean) => Promise<void>
  title: string
}

export interface SwitchCollectionProps {
  appWide?: CollectionAppWideSection
  bulkNoun: string
  failed: boolean
  findMore?: () => void
  items: readonly CollectionItem[]
  loading: boolean
  onConfigure?: (item: CollectionItem) => void
  onRetry: () => void
  onSetup?: (item: CollectionItem) => void
  onToggle: (item: CollectionItem, enabled: boolean) => Promise<void>
  onToggleAll: (enabled: boolean) => Promise<void>
  searchPlaceholder: string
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
  onRetry,
  onSetup,
  onToggle,
  onToggleAll,
  searchPlaceholder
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

  async function flip(
    item: CollectionItem,
    enabled: boolean,
    toggle: (item: CollectionItem, enabled: boolean) => Promise<void> = onToggle
  ) {
    if (pending.has(item.id)) {
      return
    }

    setPending(previous => new Set(previous).add(item.id))
    setBanner(null)

    try {
      await toggle(item, enabled)
    } catch {
      setBanner({ retry: () => void flip(item, enabled, toggle) })
    } finally {
      setPending(previous => {
        const next = new Set(previous)

        next.delete(item.id)

        return next
      })
    }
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
    remove?: (item: CollectionItem) => void
  ) => (
    <div className="agent-collection-row" data-disabled={pending.has(item.id) ? '' : undefined} key={item.id}>
      <span className="agent-collection-row-text">
        <span className="agent-collection-row-title">{item.name}</span>
        {item.description && <span className="agent-collection-row-description">{item.description}</span>}
      </span>
      {item.needsSetup ? (
        <>
          <StatusLabel tone="warn">{item.needsSetup}</StatusLabel>
          <Button onClick={() => onSetup?.(item)} size="sm" variant="secondary">
            {copy.setUp}
          </Button>
        </>
      ) : (
        <>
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
          {remove && item.removable && (
            <Button
              aria-label={`${t.skills.plugins.uninstall}: ${item.name}`}
              className="text-destructive hover:text-destructive"
              disabled={pending.has(item.id) || bulkBusy}
              onClick={() => remove(item)}
              size="xs"
              variant="text"
            >
              {t.skills.plugins.uninstall}
            </Button>
          )}
          <Switch
            aria-disabled={pending.has(item.id) || bulkBusy}
            aria-label={`${item.name}: ${item.enabled ? copy.on : copy.off}`}
            checked={item.enabled}
            disabled={pending.has(item.id) || bulkBusy}
            onCheckedChange={checked => void flip(item, checked, toggle)}
          />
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
        {findMore && (
          <Button onClick={findMore} size="sm" variant="textStrong">
            {copy.findMore}
            <Codicon aria-hidden name="chevron-right" />
          </Button>
        )}
      </div>
      {on.length > 0 && (
        <PageSection heading="h3" title={copy.on}>
          <PageCard className="agent-overview-card">{on.map(item => row(item))}</PageCard>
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
          <PageCard className="agent-overview-card">{off.map(item => row(item))}</PageCard>
        </PageSection>
      )}
      {!visible.length && !appVisible.length && <p className="agent-collection-empty">{copy.noItems}</p>}
      <span className="sr-only">{bulkNoun}</span>
    </div>
  )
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

/** Runs a bulk flip's Undo. A revert that fails is reported the way a failed flip is, with a retry,
 *  rather than left as an unhandled rejection (or swallowed) while the list quietly snaps back. */
export function undoBulkFlip(revert: () => Promise<void>, copy: { retry: string; saveFailed: string }): void {
  revert().catch(error => {
    notifyError(error, copy.saveFailed, {
      action: { label: copy.retry, onClick: () => undoBulkFlip(revert, copy) }
    })
  })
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
                undoBulkFlip(
                  () =>
                    setMany(
                      changed.filter(skill => skills.data?.some(row => row.name === skill.name)),
                      !enabled
                    ),
                  copy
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
                onClick: () =>
                  undoBulkFlip(
                    () =>
                      setMany(
                        changed.filter(toolset => tools.data?.some(row => row.name === toolset.name)),
                        !enabled
                      ),
                    copy
                  )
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

export function AddonsCollection({ owner }: { owner: AgentRouteOwner }) {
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

  useEffect(() => {
    if (!owned) {
      void loadAgentPlugins(request, owner.profile)
    }
  }, [owned, request, owner.profile])

  const installed = rows.filter(row => isDesktopRelevantPlugin(row))
  const items: CollectionItem[] = installed.map(row => ({
    description: row.description,
    enabled: row.status === 'enabled',
    id: row.key ?? row.name,
    name: row.name,
    settings: Boolean(row.settings_schema?.length)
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
  const p = t.skills.plugins

  function openSettings(item: CollectionItem) {
    const row = installed.find(candidate => (candidate.key ?? candidate.name) === item.id)

    if (row) {
      void navigate(agentPluginSettingsHref(owner, row.key ?? row.name))
    }
  }

  async function setMany(targets: CollectionItem[], enabled: boolean) {
    try {
      for (const item of targets) {
        const row = rows.find(candidate => (candidate.key ?? candidate.name) === item.id)

        if (!row) {
          continue
        }

        await toggleAgentPlugin(request, row.key ?? row.name, enabled, copy.saveFailed, owner.profile)
      }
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

  function removeDesktop(item: CollectionItem) {
    const record = desktopPlugins.get(item.id)

    if (!record) {
      return
    }

    void confirm({
      confirmLabel: p.uninstall,
      description: p.uninstallDesktopConfirmBody(record.name),
      destructive: true,
      title: p.uninstallConfirmTitle(record.name)
    }).then(async ok => {
      if (!ok) {
        return
      }

      const result = await uninstallDiskPlugin(
        record.id,
        isBrowserHostedDesktop()
          ? ({ name }) => removeDesktopPluginHalf(request, { name, profile: owner.profile })
          : undefined
      )

      if (result.ok) {
        notify({ kind: 'success', message: p.uninstalledDesktop(record.name) })
      } else {
        notifyError(result.error, p.uninstallFailed(record.name))
      }
    })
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
      bulkNoun={copy.addons}
      failed={status === 'error'}
      findMore={() => navigate(agentCapabilityHref('plugins', owner))}
      items={items}
      loading={!owned && status !== 'error'}
      onConfigure={openSettings}
      onRetry={() => void loadAgentPlugins(request, owner.profile)}
      onToggle={(item, enabled) => setMany([item], enabled)}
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
          await setMany(changed, enabled)
          notify({
            action: {
              label: copy.undo,
              onClick: () => void setMany(changed.filter(item => items.some(row => row.id === item.id)), !enabled)
            },
            kind: 'success',
            message: copy.bulkDone(changed.length, enabled),
            title: copy.addons
          })
        } finally {
          setBusy(false)
        }
      }}
      searchPlaceholder={copy.searchPlaceholder(items.length + appWideItems.length, copy.addons.toLocaleLowerCase())}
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
  const { t } = useI18n()
  const layout = useAgentSettingsLayoutCopy()
  const importInputRef = useRef<HTMLInputElement | null>(null)

  return (
    <div className="agent-collection agent-collection-config">
      <VaultSettings
        after={
          <SettingsDisclosure description={layout.summaries.browser} title={t.settings.sections.advanced}>
            <BrowserRealProfilePanel profile={owner} />
            <ConfigSettings activeSectionId="browser" importInputRef={importInputRef} subpage="network" />
          </SettingsDisclosure>
        }
      />
    </div>
  )
}

function AppsCollection({ owner }: { owner: AgentRouteOwner }) {
  const copy = useAgentOverviewCopy()
  const navigate = useNavigate()
  const list = useConnectorsListQuery(owner)
  const config = useHermesConfigRecord(owner)
  const pluginServers = usePluginServers(owner)

  const hosted: HostedConnectorInput[] =
    !list.data || list.data.available === false
      ? []
      : list.data.connectors.map((row, index) => ({
          connected: row.connected,
          enabled: row.enabled !== false,
          slug: row.connector || `hosted-${index}`
        }))
  const raw = getServers(config.data ?? {})
  const localStatus: Record<string, 'ok' | 'off'> = {}

  for (const [name, entry] of Object.entries(raw)) {
    localStatus[name] = serverEnabled(entry) ? 'ok' : 'off'
  }

  const local: LocalServerInput[] = joinLocalServers({ servers: raw, status: localStatus })
  const cards = deriveCards({ hosted, local: [...local, ...pluginServers] })
  const connected = cards.filter(isConnectedCard)
  const failed = list.isError || config.isError
  const findMore = () =>
    navigate(
      `${CONNECTIONS_ROUTE}?agentProfile=${encodeURIComponent(owner.profile)}&connection=${encodeURIComponent(owner.connectionId)}`
    )

  return (
    <div className="agent-collection">
      {failed ? (
        <div className="agent-collection-failed">
          <p className="agent-collection-empty" role="alert">
            {copy.loadFailed}
          </p>
          <Button
            onClick={() => {
              void list.refetch()
              void config.refetch()
            }}
            variant="secondary"
          >
            {copy.retry}
          </Button>
        </div>
      ) : list.isPending || config.isPending ? (
        <PageCard className="agent-overview-card">
          {Array.from({ length: 3 }, (_, index) => (
            <div aria-hidden className="agent-collection-row" key={index}>
              <span className="agent-collection-row-text">
                <span className="agent-overview-skeleton" style={{ width: '9rem' }} />
              </span>
            </div>
          ))}
        </PageCard>
      ) : connected.length ? (
        <PageSection heading="h3" title={copy.connectedApps}>
          <PageCard className="agent-overview-card">
            {connected.map(card => (
              <button className="agent-collection-row portal-row-bleed-hover agent-app-row" key={card.slug} onClick={findMore} type="button">
                <span className="agent-collection-row-text">
                  <span className="agent-collection-row-title">{card.name}</span>
                  {card.description && <span className="agent-collection-row-description">{card.description}</span>}
                </span>
                <Codicon aria-hidden name="chevron-right" />
              </button>
            ))}
          </PageCard>
        </PageSection>
      ) : (
        <p className="agent-collection-empty">{copy.appsEmpty}</p>
      )}
      <Button onClick={findMore} size="sm" variant="textStrong">
        {copy.findMore}
        <Codicon aria-hidden name="chevron-right" />
      </Button>
    </div>
  )
}
