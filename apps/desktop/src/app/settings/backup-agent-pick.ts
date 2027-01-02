import { useCallback, useEffect, useState } from 'react'

import type { DesktopCloudAgent } from '@/global'
import { cloudEndpoint, type TransferEndpoint, transferErrorMessage } from '@/lib/agent-transfer'
import {
  type AgentChoice,
  agentLabel,
  agentNameProblem,
  cloudAgentNames,
  type LocalAgent,
  localAgents,
  planAgentNames
} from '@/lib/agent-transfer-profiles'
import { connectCloudAgent, transferRequest } from '@/lib/hermes-cloud-agents'

import type { AgentPickRow } from './backup-transfer-views'

interface Pick {
  agent: LocalAgent
  chosen: boolean
  name: string
  renamed: boolean
}

/** The pick step for `cloud`: this computer's agents (every one ticked) and the names the cloud
 *  machine already uses, each colliding agent prefilled with a free suggestion. */
export function useAgentPick(
  cloud: DesktopCloudAgent | undefined,
  org: string | undefined,
  owner: TransferEndpoint,
  onError: (message: string) => void
) {
  const [picks, setPicks] = useState<Pick[] | null>(null)
  const [taken, setTaken] = useState<string[]>([])

  useEffect(() => {
    setPicks(null)
    if (!cloud) {
      return
    }
    let live = true
    void (async () => {
      try {
        const target = cloudEndpoint(await connectCloudAgent(cloud, org))
        const [names, local] = await Promise.all([
          cloudAgentNames(transferRequest, target),
          localAgents(transferRequest, owner)
        ])
        if (!live) {
          return
        }
        setTaken(names)
        const planned = planAgentNames(local.agents, names, local.host)
        setPicks(
          local.agents.map((agent, index) => {
            const name = planned[index]
            return { agent, chosen: true, name, renamed: name !== agent.name }
          })
        )
      } catch (error) {
        if (live) {
          onError(transferErrorMessage(error))
        }
      }
    })()
    return () => {
      live = false
    }
  }, [cloud, org, owner, onError])

  const change = useCallback((local: string, update: { chosen?: boolean; name?: string }) => {
    setPicks(current => current?.map(pick => (pick.agent.name === local ? { ...pick, ...update } : pick)) ?? null)
  }, [])

  const choices: AgentChoice[] = (picks ?? []).filter(pick => pick.chosen).map(({ agent, name }) => ({ agent, name }))

  const rows: AgentPickRow[] | null =
    picks?.map(pick => ({
      chosen: pick.chosen,
      label: agentLabel(pick.agent),
      local: pick.agent.name,
      name: pick.name,
      problem: pick.chosen ? agentNameProblem({ agent: pick.agent, name: pick.name }, choices, taken) : null,
      renamed: pick.renamed
    })) ?? null

  return { change, choices, rows }
}
