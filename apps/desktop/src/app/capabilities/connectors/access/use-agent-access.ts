import { LOCAL_CONNECTION_ID } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { type QueryClient, skipToken, useMutation, useQuery, useQueryClient } from '@tanstack/react-query'

import { localBootstrapNeeded } from '@/lib/local-backend-probe'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $fleetRoster } from '@/store/fleet-roster'
import { $profilesByConnection } from '@/store/profile'

import type { PortalAccessRead, PortalAgentAccessBridge } from '../../../../../electron/portal-agent-access-types'
import { AGENT_ACCESS_QUERY_KEY as savedKey } from '../data/keys'
import { listConnectors } from '../data/rpc'

import { recordSaved } from './access-metrics'
import { type Agent, changeAccess, covers, type Edit, inForce, listAgents, type Overview } from './model'

const editsKey = ['portal-agent-access-edits']
const gcTime = 60_000
const staleTime = 30_000
const local = { connectionId: LOCAL_CONNECTION_ID, profile: 'default' }
const nobody: Agent[] = []
const nothing: Overview['accounts'] = []

interface Notice {
  edit?: Edit
  kind: 'applying' | 'failed'
  message?: string
}

interface Edits {
  pending: Edit[]
  notices: Notice[]
}
const noEdits: Edits = { pending: [], notices: [] }

const applyPending = (saved: PortalAccessRead | undefined, { pending }: Edits) =>
  saved?.kind === 'access' ? pending.reduce(changeAccess, saved) : null

const rateLimitMessage = (error: unknown): string | undefined => {
  const text = error instanceof Error ? error.message : ''

  return /Try again in \d+ seconds/.test(text) ? text : undefined
}

const openNotices = (saved: PortalAccessRead | undefined, { pending, notices }: Edits) =>
  notices.filter(({ edit, kind }) =>
    !edit
      ? true
      : kind === 'applying'
        ? !pending.some(later => covers(later, edit))
        : // The Portal can save a change and lose the reply.
          !(saved?.kind === 'access' && inForce(saved, edit))
  )

function useCloudConnections(bridge: PortalAgentAccessBridge | undefined, active: boolean) {
  const registry = useStore($connectionsRegistry)
  const urls = (registry?.connections ?? []).flatMap(({ id, url }) => (url ? [{ id, url }] : []))

  return useQuery({
    queryKey: ['portal-cloud-agents', urls],
    queryFn: async () => {
      const found = (await bridge?.agentsAt(urls.map(row => row.url))) ?? []

      return new Map(urls.flatMap(({ id }, index) => (found[index] ? [[found[index], id] as const] : [])))
    },
    enabled: active && urls.length > 0,
    retry: false,
    gcTime: 0
  })
}

function useKnownProfiles() {
  const roster = useStore($fleetRoster)
  const profiles = useStore($profilesByConnection)

  return [
    ...Array.from(profiles, ([connectionId, rows]) => rows.map(row => ({ ...row, connectionId }))).flat(),
    ...(roster?.agents ?? []).map(row => ({
      connectionId: row.connectionId,
      name: row.targetProfile || row.profile,
      display_name: row.profileMetadata?.display_name
    }))
  ]
}

function useSaveAccess(client: QueryClient, bridge: PortalAgentAccessBridge | undefined, surface: 'agent' | 'sheet') {
  const edits = () => client.getQueryData<Edits>(editsKey) ?? noEdits

  return useMutation({
    // A default edit changes the starting point for the next profile customization.
    scope: { id: 'portal-agent-access' },
    mutationFn: async (edit: Edit) => {
      if (!bridge) {
        throw new Error('Missing access bridge')
      }
      return 'permissions' in edit ? bridge.set(edit) : bridge.followDefault(edit.agentId, edit.profile)
    },
    onMutate: edit => {
      const { pending, notices } = edits()
      const before = applyPending(client.getQueryData(savedKey), edits())
      client.setQueryData<Edits>(editsKey, {
        pending: [...pending, edit],
        notices: notices.filter(({ kind }) => kind === 'applying')
      })
      return before
    },
    onSuccess: (_, edit, before) => before && recordSaved(surface, before, edit),
    onSettled: async (applied, error, edit) => {
      // A read from before this change would put the old access back.
      await client.cancelQueries({ queryKey: savedKey })
      const { pending, notices } = edits()
      const kind = error ? 'failed' : applied === 'applying' ? applied : null
      if (!error) {
        client.setQueryData<PortalAccessRead>(savedKey, saved =>
          saved?.kind === 'access' ? changeAccess(saved, edit) : saved
        )
      }
      // Only a change that was saved replaces an earlier one that is not in force yet.
      const rest = error ? notices : notices.filter(notice => !notice.edit || !covers(edit, notice.edit))
      const message = error ? rateLimitMessage(error) : undefined
      client.setQueryData<Edits>(editsKey, {
        pending: pending.slice(1),
        notices: kind ? [...rest, { kind, edit, ...(message ? { message } : {}) }] : rest
      })
      if (pending.length === 1) {
        void client.invalidateQueries({ queryKey: savedKey })
      }
    }
  }).mutate
}

function useRevokeAgent(client: QueryClient, bridge: PortalAgentAccessBridge | undefined) {
  const edits = () => client.getQueryData<Edits>(editsKey) ?? noEdits

  return useMutation({
    scope: { id: 'portal-agent-access' },
    mutationFn: async (agentId: string) => {
      if (!bridge?.revokeAgent) {
        throw new Error('Missing revokeAgent bridge')
      }
      return bridge.revokeAgent(agentId)
    },
    onSettled: async (_applied, error, agentId) => {
      await client.cancelQueries({ queryKey: savedKey })
      if (!error) {
        client.setQueryData<PortalAccessRead>(savedKey, saved =>
          saved?.kind === 'access'
            ? { ...saved, agents: saved.agents.map(agent => (agent.id === agentId ? { ...agent, revoked: true } : agent)) }
            : saved
        )
        void client.invalidateQueries({ queryKey: savedKey })
        return
      }
      const { pending, notices } = edits()
      const message = rateLimitMessage(error)
      client.setQueryData<Edits>(editsKey, {
        pending,
        notices: [...notices.filter(({ kind }) => kind === 'applying'), { kind: 'failed', ...(message ? { message } : {}) }]
      })
    }
  })
}

const readLocalLogins = async () => ((await localBootstrapNeeded()) ? null : listConnectors(local))

const accessStatus = (read: boolean, unread: boolean, deviceError: boolean) => ({
  active: read || unread,
  deviceFailed: read && deviceError,
  failed: unread || (read && deviceError)
})

export function useAgentAccess(surface: 'agent' | 'sheet', enabled = true) {
  const bridge = enabled ? window.hermesDesktop?.portalAgentAccess : undefined
  const client = useQueryClient()
  const query = useQuery<PortalAccessRead>({
    queryKey: savedKey,
    queryFn: bridge ? () => bridge.read() : skipToken,
    retry: false,
    staleTime,
    gcTime
  })
  const { data: edits = noEdits } = useQuery<Edits>({ queryKey: editsKey, queryFn: skipToken, gcTime })
  const save = useSaveAccess(client, bridge, surface)
  const revoke = useRevokeAgent(client, bridge)
  const data = applyPending(query.data, edits)
  const device = useQuery({
    queryKey: ['portal-local-agent'],
    queryFn: readLocalLogins,
    enabled: Boolean(bridge) && (!!data || query.isError),
    retry: false,
    gcTime: 0
  })
  const cloud = useCloudConnections(bridge, !!data)
  const known = useKnownProfiles()
  // Until the local gateway says which agent it is, this device would be listed among the others.
  const loading = Boolean(bridge) && (query.isLoading || (!!data && (device.isLoading || cloud.isLoading)))
  const shown = loading ? null : data
  return {
    ...accessStatus(!!data, query.isError && !!device.data?.agent, device.isError),
    agents: shown
      ? listAgents(shown, device.isError ? null : (device.data?.profile_agents ?? {}), known, cloud.data ?? new Map())
      : nobody,
    accounts: shown?.accounts.filter(account => account.usable) ?? nothing,
    canRevoke: Boolean(bridge?.revokeAgent),
    loading,
    refresh: () => Promise.all([query.refetch(), device.refetch()]),
    revokeAgent: (agentId: string) => revoke.mutateAsync(agentId),
    revoking: revoke.isPending,
    save,
    notices: openNotices(query.data, edits)
  }
}
export type AgentAccess = ReturnType<typeof useAgentAccess>
