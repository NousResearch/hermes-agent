import { LOCAL_CONNECTION_ID } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { type QueryClient, useMutation, useQuery, useQueryClient } from '@tanstack/react-query'

import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $fleetRoster } from '@/store/fleet-roster'
import { $profilesByConnection } from '@/store/profile'

import type { PortalAccessRead, PortalAgentAccessBridge } from '../../../../../electron/portal-agent-access-types'
import { listConnectors } from '../data/rpc'

import { recordSaved } from './access-metrics'
import { type Agent, changeAccess, type Edit, listAgents, type Overview } from './model'

const queryKey = ['portal-agent-access']
const local = { connectionId: LOCAL_CONNECTION_ID, profile: 'default' }
const nobody: Agent[] = []
const nothing: Overview['accounts'] = []
interface Notice {
  edit: Edit
  kind: 'applying' | 'failed'
}
interface State {
  saved: PortalAccessRead
  pending: Edit[]
  notices: Notice[]
}

const target = (edit: Edit) => [edit.agentId, edit.profile, 'accountId' in edit && edit.accountId].join('|')

/** The connection of each Cloud agent, by the agent this app's own Portal login found there. */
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

const notSaving = (query: { state: { data?: State } }) => !query.state.data?.pending.length

function useSavedAccess(client: QueryClient, bridge: PortalAgentAccessBridge | undefined) {
  return useQuery<State>({
    queryKey,
    enabled: !!bridge,
    queryFn: async () => ({
      saved: bridge ? await bridge.read() : { kind: 'off' },
      pending: [],
      notices: client.getQueryData<State>(queryKey)?.notices ?? []
    }),
    retry: false,
    staleTime: 0,
    // Holds a change that is still being saved, and how it ended, while the person looks at another page.
    gcTime: 60_000,
    refetchOnMount: notSaving,
    refetchOnWindowFocus: notSaving
  })
}

/** Saves one change after another; each shows at once and is taken back if it fails. */
function useSaveAccess(client: QueryClient, bridge: PortalAgentAccessBridge | undefined, surface: 'agent' | 'sheet') {
  const update = (next: (current: State) => State) =>
    client.setQueryData<State>(queryKey, current => current && next(current))

  return useMutation({
    // A default edit changes the starting point for the next profile customization.
    scope: { id: 'portal-agent-access' },
    mutationFn: async (edit: Edit) => {
      if (!bridge) {
        throw new Error('Missing access bridge')
      }
      return 'permissions' in edit ? bridge.set(edit) : bridge.followDefault(edit.agentId, edit.profile)
    },
    onMutate: async edit => {
      await client.cancelQueries({ queryKey })
      update(current => ({
        ...current,
        pending: [...current.pending, edit],
        // The person has seen what failed and moved on. What is still applying stays until it is in force.
        notices: current.notices.filter(({ edit: of, kind }) => kind === 'applying' && target(of) !== target(edit))
      }))
    },
    onSuccess: (_, edit) => {
      const saved = client.getQueryData<State>(queryKey)?.saved
      if (saved?.kind === 'access') {
        recordSaved(surface, saved, edit)
      }
    },
    onSettled: (applied, error, edit) => {
      const kind = error ? 'failed' : applied === 'applying' ? applied : null
      update(({ saved, pending, notices }) => ({
        saved: !error && saved.kind === 'access' ? changeAccess(saved, edit) : saved,
        pending: pending.slice(1),
        notices: kind ? [...notices, { kind, edit }] : notices
      }))
    }
  }).mutate
}

export function useAgentAccess(surface: 'agent' | 'sheet') {
  const bridge = window.hermesDesktop?.portalAgentAccess
  const client = useQueryClient()
  const query = useSavedAccess(client, bridge)
  const save = useSaveAccess(client, bridge, surface)
  const state = bridge ? query.data : undefined
  const data = state?.saved.kind === 'access' ? state.pending.reduce(changeAccess, state.saved) : null
  const device = useQuery({
    queryKey: ['portal-local-agent'],
    queryFn: () => listConnectors(local),
    enabled: !!data || query.isError,
    retry: false,
    gcTime: 0
  })
  const cloud = useCloudConnections(bridge, !!data)
  const known = useKnownProfiles()
  // Until the local gateway says which agent it is, this device would be listed among the others.
  const loading = query.isLoading || (!!data && (device.isLoading || cloud.isLoading))
  const shown = loading ? null : data

  return {
    agents: shown ? listAgents(shown, device.data?.agent?.id, known, cloud.data ?? new Map()) : nobody,
    accounts: shown?.accounts.filter(account => account.usable) ?? nothing,
    loading,
    // A Portal that fails for a person without agent access is no news to them.
    failed: query.isError && !!device.data?.agent,
    refresh: query.refetch,
    save,
    notices: state?.notices ?? []
  }
}
export type AgentAccess = ReturnType<typeof useAgentAccess>
