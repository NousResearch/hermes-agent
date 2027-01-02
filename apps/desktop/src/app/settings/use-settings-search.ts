import { useStore } from '@nanostores/react'
import { useQuery } from '@tanstack/react-query'
import { useCallback, useMemo } from 'react'

import { useGatewayRequest } from '@/app/gateway/hooks/use-gateway-request'
import { $pluginRecords } from '@/contrib/plugins-store'
import { getEnvVars, getHermesConfigSchema } from '@/hermes'
import { useI18n } from '@/i18n'
import { type IconComponent, Monitor, Package, Settings2, SlidersHorizontal, Wrench } from '@/lib/icons'
import { type AgentPluginRow, isDesktopRelevantPlugin } from '@/store/agent-plugins'
import { $activeConnectionId } from '@/store/connections'
import { $activeGatewayProfile } from '@/store/profile'
import { $gatewayState } from '@/store/session'
import { usePortalShell } from '@/store/shell-variant'

import { useHermesConfigRecord } from '../hooks/use-config-record'
import { useOnProfileSwitch } from '../hooks/use-on-profile-switch'

import { SECTIONS } from './constants'
import { OTHER_SUBPAGES } from './other-subpages'
import { settingSearchTargets } from './settings-manifest'
import { buildConfigSearchEntries, buildCredentialSearchEntries, type SettingsSearchEntry } from './settings-search'
import { settingsSubpages } from './subpages'
import type { SettingsView } from './types'

/** An installed plugin row, deep-linkable as `/capabilities?tab=plugins&plugin=<id>`. */
export interface PluginSearchEntry {
  context: string
  description?: string
  icon: IconComponent
  id: string
  keywords: string[]
  label: string
  plugin: string
}

const EMPTY_CATALOG: {
  configEntries: SettingsSearchEntry[]
  credentialEntries: SettingsSearchEntry[]
  pluginEntries: PluginSearchEntry[]
  settingEntries: SettingsSearchEntry[]
  subpageEntries: SettingsSearchEntry[]
} = {
  configEntries: [],
  credentialEntries: [],
  pluginEntries: [],
  settingEntries: [],
  subpageEntries: []
}

/**
 * The granular settings-search catalog (appearance controls, config fields,
 * credentials) for the command palette's Settings page. Page destinations stay
 * on the palette side — it already owns section/page rows — this hook only
 * contributes the deep, schema-driven targets.
 */
export function useSettingsSearchCatalog(enabled: boolean) {
  const { locale, t } = useI18n()
  const portal = usePortalShell()
  const configQuery = useHermesConfigRecord(undefined, enabled)
  const schemaQuery = useQuery({
    queryKey: ['hermes-config-schema'],
    queryFn: () => getHermesConfigSchema(),
    enabled,
    staleTime: 5 * 60 * 1000
  })

  const {
    data: envVars,
    isError: envVarsError,
    isFetching: envVarsFetching,
    refetch: refetchEnvVars
  } = useQuery({
    queryKey: ['desktop-settings-search-env-vars'],
    queryFn: () => getEnvVars(),
    enabled,
    staleTime: 5 * 60 * 1000
  })

  const refreshCatalog = useCallback(() => {
    if (enabled) {
      void refetchEnvVars()
    }
  }, [enabled, refetchEnvVars])

  useOnProfileSwitch(refreshCatalog)

  // Search is a read-only consumer, not the owner of the Plugins editor's
  // inventory. Keep its ambient lookup separate from the pinned writable list.
  const { requestGateway } = useGatewayRequest()
  const gatewayState = useStore($gatewayState)
  const connectionId = useStore($activeConnectionId)
  const profile = useStore($activeGatewayProfile)
  const desktopPluginRecords = useStore($pluginRecords)

  const { data: agentPlugins = [] } = useQuery({
    queryKey: ['desktop-settings-search-plugins', connectionId, profile],
    queryFn: async () => {
      const result = await requestGateway<{ plugins?: AgentPluginRow[] }>('plugins.manage', { action: 'list' })

      return result?.plugins ?? []
    },
    enabled: enabled && gatewayState === 'open',
    retry: false
  })

  // Installed plugin rows (both halves) — they live on Capabilities → Plugins,
  // so each entry carries the `?plugin=` row selector for that page.
  const pluginEntries = useMemo<PluginSearchEntry[]>(() => {
    if (!enabled) {
      return EMPTY_CATALOG.pluginEntries
    }

    return [
      ...Object.values(desktopPluginRecords).map(record => ({
        context: t.settings.plugins.title,
        description: record.description,
        icon: Monitor,
        id: `plugin:desktop:${record.id}`,
        keywords: ['plugin', 'extension', 'desktop', record.id],
        label: record.name,
        plugin: record.id
      })),
      ...agentPlugins.filter(isDesktopRelevantPlugin).map(row => ({
        context: t.skills.plugins.agentTitle,
        description: row.description || undefined,
        icon: Package,
        id: `plugin:agent:${row.key ?? row.name}`,
        keywords: ['plugin', 'extension', 'agent', ...(row.key ? [row.key] : [])],
        label: row.name,
        plugin: row.key ?? row.name
      }))
    ]
  }, [agentPlugins, desktopPluginRecords, enabled, t.settings.plugins.title, t.skills.plugins.agentTitle])

  // Never expose stale profile-scoped targets while a catalog is refreshing.
  // Field/key results wait for the current profile's data rather than briefly
  // pointing into the previous one.
  const configEntries = useMemo<SettingsSearchEntry[]>(() => {
    if (!enabled || configQuery.isFetching || schemaQuery.isFetching || configQuery.isError || schemaQuery.isError) {
      return EMPTY_CATALOG.configEntries
    }

    return buildConfigSearchEntries(schemaQuery.data?.fields, configQuery.data, {
      fieldDescriptions: t.settings.fieldDescriptions,
      fieldLabels: t.settings.fieldLabels,
      sections: t.settings.sections
    })
  }, [
    configQuery.data,
    configQuery.isError,
    configQuery.isFetching,
    enabled,
    schemaQuery.data?.fields,
    schemaQuery.isError,
    schemaQuery.isFetching,
    t.settings.fieldDescriptions,
    t.settings.fieldLabels,
    t.settings.sections
  ])

  const credentialEntries = useMemo<SettingsSearchEntry[]>(() => {
    if (!enabled) {
      return EMPTY_CATALOG.credentialEntries
    }

    return buildCredentialSearchEntries(
      envVarsFetching || envVarsError ? null : envVars,
      {
        custom: t.settings.nav.keysCustom,
        settings: t.settings.nav.keysSettings,
        tools: t.settings.nav.keysTools
      },
      { custom: SlidersHorizontal, settings: Settings2, tools: Wrench }
    )
  }, [
    enabled,
    envVars,
    envVarsError,
    envVarsFetching,
    t.settings.nav.keysCustom,
    t.settings.nav.keysSettings,
    t.settings.nav.keysTools
  ])

  const { settingEntries, subpageEntries } = useMemo(() => {
    if (!enabled) {
      return { settingEntries: EMPTY_CATALOG.settingEntries, subpageEntries: EMPTY_CATALOG.subpageEntries }
    }

    const pageLabels: Record<string, string> = t.settings.nav

    // The pages that own rows: config sections and the standalone views.
    const parents = [
      ...SECTIONS.map(section => ({
        view: `config:${section.id}` as SettingsView,
        label: t.settings.sections[section.id] ?? section.label,
        icon: section.icon
      })),
      ...Object.keys(OTHER_SUBPAGES).map(view => ({
        view: view as SettingsView,
        label: pageLabels[view],
        icon: Settings2
      }))
    ]
    const parentByView = new Map(parents.map(parent => [parent.view, parent]))

    // Every hand-built settings row, straight from the manifest that also
    // routes and ids them — the palette cannot drift from the pages.
    const nextSettingEntries: SettingsSearchEntry[] = settingSearchTargets(t, portal, locale).map(
      ({ id, view, ...entry }) => {
        const parent = parentByView.get(view)

        return {
          ...entry,
          context: parent?.label ?? view,
          icon: parent?.icon ?? Settings2,
          id: `setting:${id}`,
          target: { setting: id, view }
        }
      }
    )

    // A page named after its one setting (Appearance › Theme) would show up as
    // two identical rows; the setting wins because it lands on the row itself.
    const settingLabels = new Set(nextSettingEntries.map(entry => `${entry.context}\u0000${entry.label}`))

    const nextSubpageEntries: SettingsSearchEntry[] = parents
      .flatMap(parent =>
        settingsSubpages(parent.view).map(page => ({
          context: parent.label,
          icon: parent.icon,
          id: `settings-page:${parent.view}:${page.id}`,
          keywords: [parent.label, page.id],
          label: t.settings.subpages[page.labelKey],
          target: { view: parent.view, subpage: page.id }
        }))
      )
      .filter(entry => !settingLabels.has(`${entry.context}\u0000${entry.label}`))

    return { settingEntries: nextSettingEntries, subpageEntries: nextSubpageEntries }
  }, [enabled, locale, portal, t])

  return useMemo(
    () =>
      enabled
        ? {
            subpageEntries,
            settingEntries,
            configEntries,
            credentialEntries,
            pluginEntries
          }
        : EMPTY_CATALOG,
    [configEntries, credentialEntries, enabled, pluginEntries, settingEntries, subpageEntries]
  )
}
