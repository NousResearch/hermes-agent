import { useStore } from '@nanostores/react'
import { useEffect, useState } from 'react'
import { useNavigate } from 'react-router'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { SearchField } from '@/components/ui/search-field'
import { Sheet, SheetCloseButton, SheetContent, SheetTitle } from '@/components/ui/sheet'
import { Switch } from '@/components/ui/switch'
import { setSkillEnabled, setToolsetEnabled } from '@/hermes'
import { useI18n } from '@/i18n'
import { queryClient as sharedQueryClient } from '@/lib/query-client'
import { invalidateSlashCompletions } from '@/lib/slash-completion-cache'
import {
  $agentPlugins,
  $agentPluginsOwnerKey,
  $agentPluginsProfile,
  $agentPluginsStatus,
  isDesktopRelevantPlugin,
  loadAgentPlugins,
  toggleAgentPlugin
} from '@/store/agent-plugins'
import { notify } from '@/store/notifications'
import type { SkillInfo, ToolsetInfo } from '@/types/hermes'

import { skillsQueryKey, useSkillsQuery } from '../capabilities/skills/skills-data'
import { ToolsetDetail } from '../capabilities/toolsets/toolset-detail'
import { toolsetsQueryKey, useToolsetsQuery } from '../capabilities/toolsets/toolsets-data'
import { PageCard, PageSection } from '../redesign/page-section'
import { StatusLabel } from '../redesign/status-label'
import { CONNECTIONS_ROUTE } from '../routes'
import { toolsetDisplayLabel } from '../settings/helpers'
import { useSettingsGatewayRequest } from '../settings/settings-owner-request'
import { VaultSettings } from '../settings/vault-settings'

import type { AgentCollection } from './agent-page-route'
import type { AgentRouteOwner } from './data'
import { useAgentOverviewCopy } from './overview-copy'
import { SheetError } from './overview-sheets'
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
      return (
        <div className="agent-collection agent-collection-config">
          <VaultSettings />
        </div>
      )
    case 'apps':
      return <AppsCollection owner={owner} />
  }
}

interface CollectionItem {
  id: string
  name: string
  description?: string
  enabled: boolean
  needsSetup?: string
}

interface SwitchCollectionProps {
  bulkNoun: string
  failed: boolean
  findMore?: () => void
  items: readonly CollectionItem[]
  loading: boolean
  onRetry: () => void
  onSetup?: (item: CollectionItem) => void
  onToggle: (item: CollectionItem, enabled: boolean) => Promise<void>
  onToggleAll: (enabled: boolean) => Promise<void>
  searchPlaceholder: string
}

/** The shared switch list: search when the list is long, On then Off, and a bulk action whose
 *  result carries Undo. */
function SwitchCollection({
  bulkNoun,
  failed,
  findMore,
  items,
  loading,
  onRetry,
  onSetup,
  onToggle,
  onToggleAll,
  searchPlaceholder
}: SwitchCollectionProps) {
  const copy = useAgentOverviewCopy()
  const [search, setSearch] = useState('')
  const [pending, setPending] = useState<Set<string>>(new Set())
  const [banner, setBanner] = useState<null | { retry: () => void }>(null)
  const [bulkBusy, setBulkBusy] = useState(false)
  const long = items.length > 8
  const needle = search.trim().toLocaleLowerCase()
  const visible = needle
    ? items.filter(item => `${item.name}\n${item.description ?? ''}`.toLocaleLowerCase().includes(needle))
    : items
  const on = visible.filter(item => item.enabled && !item.needsSetup)
  const off = visible.filter(item => !item.enabled || item.needsSetup)

  async function flip(item: CollectionItem, enabled: boolean) {
    if (pending.has(item.id)) {
      return
    }

    setPending(previous => new Set(previous).add(item.id))
    setBanner(null)

    try {
      await onToggle(item, enabled)
    } catch {
      setBanner({ retry: () => void flip(item, enabled) })
    } finally {
      setPending(previous => {
        const next = new Set(previous)

        next.delete(item.id)

        return next
      })
    }
  }

  async function bulk(enabled: boolean) {
    if (bulkBusy) {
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

  const row = (item: CollectionItem) => (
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
        <Switch
          aria-disabled={pending.has(item.id) || bulkBusy}
          aria-label={`${item.name}: ${item.enabled ? copy.on : copy.off}`}
          checked={item.enabled}
          disabled={pending.has(item.id) || bulkBusy}
          onCheckedChange={checked => void flip(item, checked)}
        />
      )}
    </div>
  )

  if (loading) {
    return <p className="agent-collection-empty">{copy.loadFailed}</p>
  }

  if (failed) {
    return (
      <div className="agent-collection">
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
          disabled={bulkBusy || !items.length}
          onClick={() => void bulk(!items.every(item => item.enabled))}
          size="sm"
          variant="secondary"
        >
          {items.every(item => item.enabled) ? copy.turnAllOff : copy.turnAllOn}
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
          <PageCard className="agent-overview-card">{on.map(row)}</PageCard>
        </PageSection>
      )}
      {off.length > 0 && (
        <PageSection heading="h3" title={copy.off}>
          <PageCard className="agent-overview-card">{off.map(row)}</PageCard>
        </PageSection>
      )}
      {!visible.length && <p className="agent-collection-empty">{copy.noItems}</p>}
      <span className="sr-only">{bulkNoun}</span>
    </div>
  )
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

    try {
      for (const skill of targets) {
        await setSkillEnabled(skill.name, enabled, owner)
      }
    } catch (error) {
      setEnabledInCache<SkillInfo>(key, names, !enabled)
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
      findMore={() => navigate(`/capabilities?tab=skills&agentProfile=${encodeURIComponent(owner.profile)}`)}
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

        setBusy(true)
        const previous = items.filter(item => item.enabled !== enabled)

        try {
          await setMany(skills.data ?? [], enabled)
          notify({
            action: { label: copy.undo, onClick: () => void setMany(previous.map(item => skills.data!.find(r => r.name === item.id)!), !enabled) },
            kind: 'success',
            message: copy.bulkDone(items.length, enabled),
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

function ActionsCollection({ owner }: { owner: AgentRouteOwner }) {
  const copy = useAgentOverviewCopy()
  const { t } = useI18n()
  const navigate = useNavigate()
  const tools = useToolsetsQuery(owner)
  const key = toolsetsQueryKey(owner)
  const [setup, setSetup] = useState<ToolsetInfo | null>(null)
  const [busy, setBusy] = useState(false)

  async function setMany(targets: ToolsetInfo[], enabled: boolean) {
    const names = new Set(targets.map(toolset => toolset.name))
    await sharedQueryClient.cancelQueries({ queryKey: key, exact: true })
    setEnabledInCache<ToolsetInfo>(key, names, enabled)

    try {
      for (const toolset of targets) {
        await setToolsetEnabled(toolset.name, enabled, owner)
      }
    } catch (error) {
      setEnabledInCache<ToolsetInfo>(key, names, !enabled)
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
        findMore={() => navigate(`/capabilities?tab=toolsets&agentProfile=${encodeURIComponent(owner.profile)}`)}
        items={items}
        loading={tools.isPending}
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

          setBusy(true)
          const previous = items.filter(item => item.enabled !== enabled)

          try {
            await setMany(tools.data ?? [], enabled)
            notify({
              action: {
                label: copy.undo,
                onClick: () =>
                  void setMany(
                    previous.map(item => tools.data!.find(row => row.name === item.id)!),
                    !enabled
                  )
              },
              kind: 'success',
              message: copy.bulkDone(items.length, enabled),
              title: copy.actions
            })
          } finally {
            setBusy(false)
          }
        }}
        searchPlaceholder={copy.searchPlaceholder(items.length, copy.actions.toLocaleLowerCase())}
      />
      {setup && (
        <Sheet onOpenChange={open => !open && setSetup(null)} open>
          <SheetContent className="agent-sheet" showCloseButton={false}>
            <SheetCloseButton aria-label={t.common.close} asDialogClose className="agent-sheet-close" srLabel={t.common.close} />
            <header className="agent-sheet-header">
              <SheetTitle className="agent-sheet-title">{toolsetDisplayLabel(setup)}</SheetTitle>
              <p className="agent-sheet-description">{copy.needsKey}</p>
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

function AddonsCollection({ owner }: { owner: AgentRouteOwner }) {
  const copy = useAgentOverviewCopy()
  const navigate = useNavigate()
  const request = useSettingsGatewayRequest()
  const rows = useStore($agentPlugins)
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
    name: row.name
  }))

  async function setMany(targets: CollectionItem[], enabled: boolean) {
    const previous = rows.map(row => ({ ...row }))

    try {
      for (const item of targets) {
        const row = rows.find(candidate => (candidate.key ?? candidate.name) === item.id)

        if (!row) {
          continue
        }

        await toggleAgentPlugin(request, row.key ?? row.name, enabled, copy.saveFailed, owner.profile)
      }
    } catch (error) {
      $agentPlugins.set(previous)
      throw error
    } finally {
      void loadAgentPlugins(request, owner.profile)
    }
  }

  return (
    <SwitchCollection
      bulkNoun={copy.addons}
      failed={status === 'error'}
      findMore={() => navigate(`/capabilities?tab=plugins&agentProfile=${encodeURIComponent(owner.profile)}`)}
      items={items}
      loading={!owned}
      onRetry={() => void loadAgentPlugins(request, owner.profile)}
      onToggle={(item, enabled) => setMany([item], enabled)}
      onToggleAll={async enabled => {
        if (busy) {
          return
        }

        setBusy(true)

        try {
          await setMany(items, enabled)
          notify({
            action: { label: copy.undo, onClick: () => void setMany(items, !enabled) },
            kind: 'success',
            message: copy.bulkDone(items.length, enabled),
            title: copy.addons
          })
        } finally {
          setBusy(false)
        }
      }}
      searchPlaceholder={copy.searchPlaceholder(items.length, copy.addons.toLocaleLowerCase())}
    />
  )
}

function MemoryCollection({ owner }: { owner: AgentRouteOwner }) {
  const copy = useAgentOverviewCopy()
  const { config, saveFields, get } = useConfigFieldSave(owner)
  const [pending, setPending] = useState<null | string>(null)
  const [banner, setBanner] = useState(false)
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
    setBanner(false)

    try {
      await saveFields([{ key, value: next }])
    } catch {
      setBanner(true)
    } finally {
      setPending(null)
    }
  }

  return (
    <div className="agent-collection">
      {banner && (
        <SheetError
          message={copy.saveFailed}
          onRetry={() => undefined}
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
    </div>
  )
}

function AppsCollection({ owner }: { owner: AgentRouteOwner }) {
  const copy = useAgentOverviewCopy()
  const navigate = useNavigate()

  return (
    <div className="agent-collection">
      <p className="agent-collection-note">{copy.connectedAppsDescription}</p>
      <Button
        onClick={() => navigate(`${CONNECTIONS_ROUTE}?agentProfile=${encodeURIComponent(owner.profile)}`)}
        variant="secondary"
      >
        {copy.connectedApps}
        <Codicon aria-hidden name="chevron-right" />
      </Button>
    </div>
  )
}
