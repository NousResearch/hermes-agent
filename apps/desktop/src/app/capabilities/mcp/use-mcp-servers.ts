import { useStore } from '@nanostores/react'
import { useEffect, useMemo, useRef, useState } from 'react'

import { capabilityScoped } from '@/api/client'
import {
  deleteMcpServer,
  getHermesConfigRecord,
  hasStoredMcpSignIn,
  type HermesGateway,
  type McpTestResult,
  peekConfigReadOrigin,
  type ProfileScope,
  profileScopeKey,
  saveMcpServerEnabled,
  saveMcpServers,
  saveMcpServerTools,
  signOutMcpServer
} from '@/hermes'
import { useI18n } from '@/i18n'
import { isUnroutedRestPath } from '@/lib/gateway-rpc'
import { completeMcpOAuth } from '@/lib/mcp-oauth-host'
import { probeCache, probeKey } from '@/lib/mcp-probe-cache'
import { announceMcpReload, reloadMcp } from '@/lib/mcp-reload'
import { getServers, type McpServerEntry, type McpServers } from '@/lib/mcp-servers'
import { type McpToolsFilter, readToolsFilter, setDisabledTools, toggleToolInServer } from '@/lib/mcp-tool-filter'
import { queryClient } from '@/lib/query-client'
import { syncMcpServerConfigLogos } from '@/store/mcp-health'
import { dismissNotification, notify, notifyError } from '@/store/notifications'
import { $activeGatewayProfile, normalizeProfileKey } from '@/store/profile'
import { $activeSessionId } from '@/store/session'
import type { HermesConfigRecord } from '@/types/hermes'

import { hermesConfigCacheWriter, useHermesConfigRecord } from '../../hooks/use-config-record'
import { useOnProfileSwitch } from '../../hooks/use-on-profile-switch'
import { useProfileSwitchLatch } from '../../hooks/use-profile-switch-latch'
import { pluginServersQueryKey } from '../connectors/data/keys'

import { applyDocEdits, parseServersDoc, withEnabled } from './mcp-doc'
import { type ServerStatus, statusOf } from './mcp-status'
import { type McpDraft, useMcpDraft } from './use-mcp-draft'
import { type McpProbes, useMcpProbes } from './use-mcp-probes'

type ExpectedLocalOwner = { connectionId: 'local'; profile: string }

type PublishedProbes = Pick<McpProbes, 'costFor' | 'probes' | 'runProbe' | 'toolCounts' | 'usageByServer'>

export interface McpServersController extends McpDraft, PublishedProbes {
  addServerEntry: (name: string, entry: McpServerEntry, expectedOwner?: ExpectedLocalOwner) => Promise<boolean>
  authing: null | string
  authenticate: (name: string) => Promise<void>
  config: HermesConfigRecord | null
  configError: unknown
  configFailed: boolean
  configLoading: boolean
  names: string[]
  profilePending: boolean
  refetchConfig: () => void
  removeServer: (name: string) => Promise<boolean>
  saveDoc: () => Promise<void>
  saving: boolean
  servers: McpServers
  setServerEnabled: (name: string, enabled: boolean) => Promise<void>
  setServerTools: (
    name: string,
    disabled: string[],
    discovered: string[],
    baseFilter?: McpToolsFilter
  ) => Promise<boolean>
  statuses: Record<string, ServerStatus>
  /** Switches flipped and not yet saved and read back, with the value to show meanwhile. */
  switching: Readonly<Record<string, boolean>>
  toggleTool: (name: string, toolName: string) => Promise<void>
}

/** Gateways up to v1.1.1 match one path segment in the single-server routes, so a name like `org/server` reaches
 *  no route there. A route that ran and refused (its own 404, a 409) is not this. */
const lacksRouteFor = (serverName: string, error: unknown) =>
  serverName.includes('/') && (/(?:^\s*|error:\s*)405\b/i.test(String(error)) || isUnroutedRestPath(error))

export interface UseMcpServersOptions {
  gateway: HermesGateway | null
  pluginServers?: readonly { enabled: boolean; name: string }[]
  profile?: ProfileScope
}

export function useMcpServers({ gateway, pluginServers, profile }: UseMcpServersOptions): McpServersController {
  const { t } = useI18n()
  const m = t.settings.mcp
  const activeSessionId = useStore($activeSessionId)

  const appProfile = useStore($activeGatewayProfile)
  const scopeProfileKey = profile != null ? profileScopeKey(profile) : normalizeProfileKey(appProfile)

  const {
    data: config,
    isLoading: configLoading,
    isError: configFailed,
    error: configError,
    refetch: refetchConfigQuery,
    dataUpdatedAt: configUpdatedAt,
    errorUpdatedAt: configErroredAt
  } = useHermesConfigRecord(profile)

  const setConfig = hermesConfigCacheWriter(profile)

  const { arm: armProfileLatch, pending: profilePending } = useProfileSwitchLatch({
    dataUpdatedAt: configUpdatedAt,
    errorUpdatedAt: configErroredAt
  })

  const [saving, setSaving] = useState(false)
  const [switching, setSwitching] = useState<Record<string, boolean>>({})

  const [authing, setAuthing] = useState<null | string>(null)

  const servers = useMemo(() => getServers(config ?? null), [config])
  const names = useMemo(() => Object.keys(servers), [servers])

  const draft = useMcpDraft({ config, names, profilePending, servers, writable: !profilePending })

  const profileEpoch = useRef(0)

  useEffect(
    () => () => {
      profileEpoch.current += 1
    },
    [scopeProfileKey]
  )

  const fleet = useMcpProbes({ appProfile, pluginServers, profile, profileEpoch, scopeProfileKey, servers })

  useOnProfileSwitch(() => {
    profileEpoch.current += 1
    fleet.resetForProfileSwitch()
    setAuthing(null)
    setSwitching({})
    draft.reset()
    armProfileLatch()
  })

  const silentReload = async () => {
    if (!gateway) {
      return
    }

    try {
      announceMcpReload(await reloadMcp(gateway, activeSessionId))
    } catch (err) {
      notifyError(err, m.reloadFailed)
    }
  }

  // `scope` is where the failed sign-in ran: the button can be clicked after a switch.
  const signOut = async (serverName: string, scope: ProfileScope) => {
    const epoch = profileEpoch.current

    try {
      await signOutMcpServer(serverName, scope)
    } catch (err) {
      notifyError(err, t.settings.gateway.signOutFailed)

      return
    }

    notify({ kind: 'success', message: m.signedOut(serverName) })

    if (profileEpoch.current === epoch) {
      await silentReload()
      void fleet.runProbe(serverName, { refresh: true })
    }
  }

  const authenticate = async (serverName: string) => {
    const epoch = profileEpoch.current
    const scope = capabilityScoped(profile)
    const keptNotice = `mcp-sign-in-kept:${scopeProfileKey}:${serverName}`
    // Its Sign out is about the sign-in before this attempt; left up, it would delete the new one.
    dismissNotification(keptNotice)
    setAuthing(serverName)
    fleet.setProbe(serverName, 'probing')

    try {
      const flow = await completeMcpOAuth({
        serverName,
        profile,
        cancelled: () => profileEpoch.current !== epoch
      })

      const result: McpTestResult = { ok: true, tools: flow.tools ?? [] }

      if (profileEpoch.current !== epoch) {
        return
      }

      fleet.setProbe(serverName, result)
      const isConfigServer = serverName in servers
      const probedConfig = result.ok && isConfigServer ? { ...servers[serverName], auth: 'oauth' } : servers[serverName]
      probeCache.set(probeKey(serverName, probedConfig, scopeProfileKey), { at: Date.now(), result })

      if (result.ok) {
        if (isConfigServer) {
          const nextServers = { ...servers, [serverName]: { ...servers[serverName], auth: 'oauth' } }
          setConfig(current => (current ? { ...current, mcp_servers: nextServers } : current))

          if (draft.dirty) {
            draft.patchDraft(doc =>
              doc[serverName] ? { ...doc, [serverName]: { ...doc[serverName], auth: 'oauth' } } : doc
            )
          } else {
            draft.resetDraft(nextServers)
          }
        } else {
          void queryClient.invalidateQueries({ queryKey: pluginServersQueryKey(profile ?? null) })
        }

        notify({
          kind: 'success',
          title: m.authenticatedTitle,
          message: m.authenticatedMessage(serverName, result.tools.length)
        })
        void silentReload()
      } else if (result.error) {
        notifyError(new Error(result.error), serverName)
      }
    } catch (err) {
      const kept = profileEpoch.current === epoch && (await hasStoredMcpSignIn(serverName, scope))

      if (profileEpoch.current !== epoch) {
        return
      }

      if (kept) {
        // The row shows how the sign-in still in use does, not the attempt that failed.
        void fleet.runProbe(serverName)
        notifyError(err, serverName, {
          action: { label: m.keepSignIn, onClick: () => undefined },
          id: keptNotice,
          note: m.signInKept(serverName),
          secondaryAction: { label: t.settings.gateway.signOut, onClick: () => void signOut(serverName, scope) }
        })

        return
      }

      fleet.setProbe(serverName, { ok: false, error: err instanceof Error ? err.message : String(err), tools: [] })
      notifyError(err, serverName)
    } finally {
      if (profileEpoch.current === epoch) {
        setAuthing(null)
      }
    }
  }

  const statuses = useMemo(() => {
    const table: Record<string, ServerStatus> = {}

    for (const [serverName, server] of Object.entries(servers)) {
      table[serverName] = statusOf(server, fleet.probes[serverName])
    }

    return table
  }, [fleet.probes, servers])

  // Saves the whole map, so `change` runs on the map as it is now: this view's copy may predate servers
  // added by another window, the CLI or the agent.
  const persist = async (
    change: (current: McpServers) => McpServers,
    expectedOwner?: ExpectedLocalOwner
  ): Promise<McpServers | null> => {
    const epoch = profileEpoch.current
    const record = await getHermesConfigRecord(profile ?? undefined)
    const origin = peekConfigReadOrigin(record)
    // Discovery approval named one local profile. A stale/ambient/remote
    // fresh GET may never retarget that candidate before the PUT.
    if (expectedOwner && (
      origin?.connectionId !== expectedOwner.connectionId || origin?.profile !== expectedOwner.profile
    )) {
      throw new Error(t.connectorsPage.add.findLocalMcpUnavailable)
    }
    const nextServers = change(getServers(record))
    // To the machine and profile that served the read, even if the app switched meanwhile.
    await saveMcpServers(nextServers, origin ?? profile ?? undefined)

    if (profileEpoch.current !== epoch) {
      return null
    }

    setConfig({ ...record, mcp_servers: nextServers })
    syncMcpServerConfigLogos(nextServers, peekConfigReadOrigin(record) ?? profile ?? undefined)
    void silentReload()

    return nextServers
  }

  const mirror = (nextServers: McpServers, patch: (doc: McpServers) => McpServers) => {
    if (draft.dirty) {
      draft.patchDraft(patch)
    } else {
      draft.resetDraft(nextServers)
    }
  }

  // A first read still in flight can predate a save, and a refetch joins it instead of starting over.
  const rereadConfig = async () => {
    if (!config) {
      await refetchConfigQuery()
    }

    await refetchConfigQuery()
  }

  // `save` wrote one server on its own: change it here the same way, then read what else changed on disk.
  const saveOne = async (
    serverName: string,
    save: () => Promise<{ ok: boolean }>,
    change: (doc: McpServers) => McpServers
  ) => {
    const epoch = profileEpoch.current

    try {
      await save()
    } catch (err) {
      // After a switch, `persist` would read and write the other gateway.
      if (!lacksRouteFor(serverName, err) || profileEpoch.current !== epoch) {
        throw err
      }

      const saved = await persist(change)

      if (saved) {
        mirror(saved, change)
      }

      return saved !== null
    }

    if (profileEpoch.current !== epoch) {
      return false
    }

    setConfig(current => (current ? { ...current, mcp_servers: change(getServers(current)) } : current))
    syncMcpServerConfigLogos(change(servers), profile ?? undefined)
    mirror(change(servers), change)
    void silentReload()
    const reread = rereadConfig()

    if (!config) {
      await reread
    }

    return true
  }

  const writeEntry = async (
    serverName: string,
    transform: (entry: McpServerEntry) => McpServerEntry,
    save: (entry: McpServerEntry) => Promise<{ ok: boolean }>
  ): Promise<boolean> => {
    const base = servers[serverName]

    if (!base || profilePending) {
      return false
    }

    try {
      return await saveOne(
        serverName,
        () => save(transform(base)),
        doc => (doc[serverName] ? { ...doc, [serverName]: transform(doc[serverName]) } : doc)
      )
    } catch (err) {
      notifyError(err, m.saveFailed)

      return false
    }
  }

  const saveTools = (serverName: string) => (entry: McpServerEntry) =>
    saveMcpServerTools(serverName, readToolsFilter(entry), profile ?? undefined)

  const addServerEntry = async (
    serverName: string,
    entry: McpServerEntry,
    expectedOwner?: ExpectedLocalOwner
  ): Promise<boolean> => {
    if (profilePending || serverName in servers) {
      return false
    }

    setSaving(true)

    try {
      const next = await persist(current => {
        if (serverName in current) {
          throw new Error(m.deepLinkNameConflict(serverName))
        }

        return { ...current, [serverName]: entry }
      }, expectedOwner)

      if (!next) {
        return false
      }

      mirror(next, doc => ({ ...doc, [serverName]: entry }))
      void fleet.runProbe(serverName)

      return true
    } catch (err) {
      notifyError(err, m.saveFailed)

      return false
    } finally {
      setSaving(false)
    }
  }

  const setServerEnabled = async (serverName: string, enabled: boolean) => {
    if (profilePending) {
      return
    }

    const fromPlugin = !(serverName in servers) && pluginServers?.some(server => server.name === serverName)
    const save = () => saveMcpServerEnabled(serverName, enabled, profile ?? undefined)

    setSwitching(current => ({ ...current, [serverName]: enabled }))

    try {
      if (fromPlugin) {
        await save()
        void silentReload()
        await queryClient.invalidateQueries({ queryKey: pluginServersQueryKey(profile ?? null) })
      } else {
        const saved = await saveOne(serverName, save, doc =>
          doc[serverName] ? { ...doc, [serverName]: withEnabled(doc[serverName], enabled) } : doc
        )

        if (!saved) {
          return
        }
      }

      if (enabled) {
        void fleet.runProbe(serverName)
      }
    } catch (err) {
      notifyError(err, m.saveFailed)
    } finally {
      // A later flip of the same switch owns it now.
      setSwitching(({ [serverName]: shown, ...rest }) =>
        shown === undefined || shown === enabled ? rest : { ...rest, [serverName]: shown }
      )
    }
  }

  const toggleTool = async (serverName: string, toolName: string) => {
    await writeEntry(serverName, entry => toggleToolInServer(entry, toolName), saveTools(serverName))
  }

  const setServerTools = async (
    serverName: string,
    disabled: string[],
    discovered: string[],
    baseFilter?: McpToolsFilter
  ): Promise<boolean> => {
    if (serverName in servers) {
      return writeEntry(serverName, entry => setDisabledTools(entry, disabled, discovered), saveTools(serverName))
    }

    // Until the config is read, a server's saved filter is unknown and this would replace it.
    if (profilePending || !config) {
      return false
    }

    const nextEntry = setDisabledTools(baseFilter ? { tools: baseFilter } : {}, disabled, discovered)
    const nextFilter = readToolsFilter(nextEntry)

    try {
      await saveMcpServerTools(serverName, nextFilter, profile ?? undefined)
      void queryClient.invalidateQueries({ queryKey: pluginServersQueryKey(profile ?? null) })
      void silentReload()

      return true
    } catch (err) {
      notifyError(err, m.saveFailed)

      return false
    }
  }

  const removeServer = async (serverName: string): Promise<boolean> => {
    if (profilePending) {
      return false
    }

    setSaving(true)

    try {
      const removed = await saveOne(
        serverName,
        () => deleteMcpServer(serverName, profile ?? undefined),
        ({ [serverName]: _removed, ...rest }) => rest
      )

      if (removed) {
        draft.setCursor(0)
      }

      return removed
    } catch (err) {
      notifyError(err, m.removeFailed)

      return false
    } finally {
      setSaving(false)
    }
  }

  const saveDoc = async () => {
    if (profilePending) {
      return
    }

    let entries: McpServers

    try {
      entries = parseServersDoc(draft.draft)
    } catch (err) {
      notifyError(err, m.invalidJson)

      return
    }

    setSaving(true)

    const prevServers = servers

    try {
      const saved = await persist(current => applyDocEdits(parseServersDoc(draft.baseline), entries, current))

      if (!saved) {
        return
      }

      draft.resetDraft(saved)
      fleet.retainProbes(saved, prevServers)
      notify({ kind: 'success', title: m.savedTitle, message: m.savedMessage('mcp.json') })
    } catch (err) {
      notifyError(err, m.saveFailed)
    } finally {
      setSaving(false)
    }
  }

  return {
    ...draft,
    addServerEntry,
    authenticate,
    authing,
    config: config ?? null,
    configError,
    configFailed,
    configLoading,
    costFor: fleet.costFor,
    names,
    probes: fleet.probes,
    profilePending,
    refetchConfig: () => void refetchConfigQuery(),
    removeServer,
    runProbe: fleet.runProbe,
    saveDoc,
    saving,
    servers,
    setServerEnabled,
    setServerTools,
    statuses,
    switching,
    toggleTool,
    toolCounts: fleet.toolCounts,
    usageByServer: fleet.usageByServer
  }
}
