import { type RefObject, useEffect, useMemo, useRef, useState } from 'react'

import { type McpTestResult, type ProfileScope, testMcpServer } from '@/hermes'
import { freshProbe, PROBE_TTL_MS, probeCache, probeKey, serverFingerprint } from '@/lib/mcp-probe-cache'
import { type McpServerEntry, type McpServers, serverEnabled } from '@/lib/mcp-servers'
import { countEnabledTools } from '@/lib/mcp-tool-filter'

import { loadMcpUsage, okProbe, type Probe, serverCost, type ServerCost } from './mcp-status'

export interface ProbeOptions {
  refresh?: boolean
  useCache?: boolean
}

interface MountedProbe {
  at: number
  epoch: number
  key: string
  value: Probe
}

const NO_PLUGIN_SERVERS: readonly { enabled: boolean; name: string }[] = []

export interface McpProbes {
  costFor: (name: string, entry: McpServerEntry) => ServerCost
  probes: Record<string, Probe>
  resetForProfileSwitch: () => void
  retainProbes: (entries: McpServers, prevServers: McpServers) => void
  runProbe: (name: string, options?: ProbeOptions) => Promise<void>
  setProbe: (name: string, value: Probe) => void
  toolCounts: Record<string, { on: number; total: number }>
  usageByServer: Record<string, number>
}

export interface UseMcpProbesOptions {
  appProfile: ProfileScope
  pluginServers?: readonly { enabled: boolean; name: string }[]
  profile?: ProfileScope
  profileEpoch: RefObject<number>
  scopeProfileKey: string
  servers: McpServers
}

/** The cache key of `name` as configured now, or null when neither the config nor a plugin has it. */
const currentKey = (
  {
    pluginServers,
    scopeProfileKey,
    servers
  }: Required<Pick<UseMcpProbesOptions, 'pluginServers' | 'scopeProfileKey' | 'servers'>>,
  name: string
): null | string =>
  name in servers || pluginServers.some(server => server.name === name)
    ? probeKey(name, servers[name], scopeProfileKey)
    : null

export function useMcpProbes({
  appProfile,
  pluginServers = NO_PLUGIN_SERVERS,
  profile,
  profileEpoch,
  scopeProfileKey,
  servers
}: UseMcpProbesOptions): McpProbes {
  const [mountedProbes, setMountedProbes] = useState<Record<string, MountedProbe>>({})
  const probesRef = useRef(mountedProbes)
  const scope = { pluginServers, profile, scopeProfileKey, servers }
  const scopeRef = useRef(scope)
  scopeRef.current = scope

  const [toolCalls30d, setToolCalls30d] = useState<null | Record<string, number>>(null)

  const replaceProbes = (next: Record<string, MountedProbe>) => {
    // Update synchronously so superseding calls and effect replays see the new owner.
    probesRef.current = next
    setMountedProbes(next)
  }

  const putProbe = (serverName: string, key: string, value: Probe, at = Date.now()): MountedProbe => {
    const mounted = { key, value, at, epoch: profileEpoch.current }
    replaceProbes({ ...probesRef.current, [serverName]: mounted })

    return mounted
  }

  const setProbe = (serverName: string, value: Probe) => {
    // Sign-in supersedes a pending probe, but not a replacement server configured while it ran.
    const key = currentKey(scope, serverName)
    if (key !== null && key === currentKey(scopeRef.current, serverName)) {
      putProbe(serverName, key, value)
    }
  }

  const runProbe = async (serverName: string, options?: ProbeOptions) => {
    // The caller's closure can predate a config edit; the request reads the saved config.
    const current = scopeRef.current
    const key = currentKey(current, serverName)

    // Not in the config this view holds yet (just added): the effect below probes it once it is.
    if (key === null) {
      return
    }

    const epoch = profileEpoch.current

    if (options?.useCache && !options.refresh && freshProbe(key)) {
      const { at, result } = probeCache.get(key)!
      putProbe(serverName, key, result, at)

      return
    }

    const pending = putProbe(serverName, key, 'probing')
    let result: McpTestResult

    try {
      result = await testMcpServer(serverName, current.profile ?? undefined, options)
    } catch (err) {
      result = { ok: false, error: err instanceof Error ? err.message : String(err), tools: [] }
    }

    // A newer probe, a sign-in, a config edit or a profile switch owns the row now.
    if (
      profileEpoch.current !== epoch ||
      probesRef.current[serverName] !== pending ||
      currentKey(scopeRef.current, serverName) !== key
    ) {
      return
    }

    const at = Date.now()
    probeCache.set(key, { at, result })
    putProbe(serverName, key, result, at)
  }

  const probes = useMemo(
    () =>
      Object.fromEntries(
        Object.entries(mountedProbes)
          .filter(([name, mounted]) => mounted.key === currentKey({ pluginServers, scopeProfileKey, servers }, name))
          .map(([name, mounted]) => [name, mounted.value])
      ),
    [mountedProbes, pluginServers, scopeProfileKey, servers]
  )

  useEffect(() => {
    const enabled = new Set([
      ...pluginServers.filter(server => server.enabled).map(server => server.name),
      ...Object.keys(servers).filter(name => serverEnabled(servers[name]))
    ])

    // Retire removed/changed rows and pending requests of a disabled server or an
    // earlier epoch; a late request must not regain ownership when its row is reused.
    const mountedRows = Object.entries(probesRef.current)

    const retained = mountedRows.filter(
      ([name, mounted]) =>
        mounted.key === currentKey(scopeRef.current, name) &&
        (mounted.value !== 'probing' || (enabled.has(name) && mounted.epoch === profileEpoch.current))
    )

    if (retained.length !== mountedRows.length) {
      replaceProbes(Object.fromEntries(retained))
    }

    for (const serverName of enabled) {
      const mounted = probesRef.current[serverName]

      if (!mounted || (mounted.value !== 'probing' && Date.now() - mounted.at >= PROBE_TTL_MS)) {
        void runProbe(serverName, { useCache: true })
      }
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pluginServers, scopeProfileKey, servers])

  useEffect(() => {
    const epoch = profileEpoch.current

    void loadMcpUsage(scopeProfileKey, profile ?? appProfile ?? null).then(value => {
      if (profileEpoch.current === epoch) {
        setToolCalls30d(value)
      }
    })
  }, [scopeProfileKey, profile, appProfile, profileEpoch])

  const costFor = (serverName: string, server: McpServerEntry): ServerCost =>
    serverCost(server, probes[serverName], serverName, toolCalls30d)

  const toolCounts = useMemo(() => {
    const counts: Record<string, { on: number; total: number }> = {}

    for (const [serverName, server] of Object.entries(servers)) {
      const probe = okProbe(probes[serverName])

      if (probe) {
        counts[serverName] = {
          on: countEnabledTools(
            server,
            probe.tools.map(tool => tool.name)
          ),
          total: probe.tools.length
        }
      }
    }

    return counts
  }, [probes, servers])

  const usageByServer = useMemo(() => {
    const uses: Record<string, number> = {}

    if (!toolCalls30d) {
      return uses
    }

    for (const serverName of Object.keys(servers)) {
      uses[serverName] = serverCost(servers[serverName], probes[serverName], serverName, toolCalls30d).uses ?? 0
    }

    return uses
  }, [probes, servers, toolCalls30d])

  const retainProbes = (entries: McpServers, prevServers: McpServers) => {
    replaceProbes(
      Object.fromEntries(
        Object.entries(probesRef.current).filter(
          ([name]) => name in entries && serverFingerprint(entries[name]) === serverFingerprint(prevServers[name] ?? {})
        )
      )
    )
  }

  const resetForProfileSwitch = () => {
    replaceProbes({})
    setToolCalls30d(null)
  }

  return {
    costFor,
    probes,
    resetForProfileSwitch,
    retainProbes,
    runProbe,
    setProbe,
    toolCounts,
    usageByServer
  }
}
