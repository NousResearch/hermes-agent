import { LOCAL_CONNECTION_ID } from '@hermes/shared'

import { profileLabel } from '@/store/profile'

import type {
  PortalAccessAgent,
  PortalAccessChange,
  PortalAccessRead
} from '../../../../../electron/portal-agent-access-types'

export type Overview = Extract<PortalAccessRead, { kind: 'access' }>
export type Account = Overview['accounts'][number]
export type Permissions = PortalAccessChange['permissions']
export type Edit = PortalAccessChange | Pick<PortalAccessChange, 'agentId' | 'profile'>
export const none: Permissions = { read: false, write: false, delete: false, watch: false }
export const levels = {
  read: { ...none, read: true },
  readWrite: { ...none, read: true, write: true },
  full: { ...none, read: true, write: true, delete: true }
}
export type Level = keyof typeof levels

export const sameAccess = (one: Permissions, two: Permissions) =>
  one.read === two.read && one.write === two.write && one.delete === two.delete && one.watch === two.watch

export function accessLevel(p: Permissions) {
  if (!p.read) {
    return p.write || p.delete || p.watch ? 'custom' : 'none'
  }
  if (p.delete) {
    return p.write ? 'full' : 'custom'
  }
  return p.write ? 'readWrite' : 'read'
}

export function effectiveProfile(data: Overview, agent: PortalAccessAgent, profile: string) {
  const own = agent.profiles.find(entry => entry.profile === profile)
  const source = own?.customized ? own : agent.profiles.find(entry => entry.profile === 'default')
  const accounts: Record<string, Permissions> = source?.customized
    ? source.accounts
    : Object.fromEntries(data.accounts.map(account => [account.id, { ...levels.full, watch: true }]))
  return { profile, accounts, follows: profile !== 'default' && !own?.customized }
}

export function changeAccess(data: Overview, edit: Edit): Overview {
  const agents = data.agents.map(agent => {
    if (agent.id !== edit.agentId) {
      return agent
    }
    const { profile } = edit
    const profiles = agent.profiles.filter(row => row.profile !== profile)
    if ('permissions' in edit) {
      const { accounts } = effectiveProfile(data, agent, profile)
      profiles.push({ profile, customized: true, accounts: { ...accounts, [edit.accountId]: edit.permissions } })
    } else {
      profiles.push({ profile, customized: false, accounts: {} })
    }
    return { ...agent, profiles }
  })
  return { ...data, agents }
}

const ownProfile = (data: Overview, { agentId, profile }: Edit) =>
  data.agents.find(agent => agent.id === agentId)?.profiles.find(row => row.profile === profile)

/** Whether saving `later` leaves nothing of `earlier`: a reset and a change to any account replace each other. */
export const covers = (later: Edit, earlier: Edit) =>
  later.agentId === earlier.agentId &&
  later.profile === earlier.profile &&
  (!('accountId' in later) || !('accountId' in earlier) || later.accountId === earlier.accountId)

/** Whether the Portal already holds what an edit asked for. */
export function inForce(data: Overview, edit: Edit) {
  const own = ownProfile(data, edit)
  return 'permissions' in edit
    ? !!own?.customized && sameAccess(own.accounts[edit.accountId] ?? none, edit.permissions)
    : !own?.customized
}

type Profile = { connectionId: string; name: string; display_name?: string }
export type Agent = ReturnType<typeof listAgents>[number]

const groupOf = (agent: PortalAccessAgent, here: boolean) =>
  here ? ('local' as const) : agent.kind === 'hosted' ? ('cloud' as const) : ('other' as const)

/**
 * Every profile of every agent, this device first. An agent elsewhere goes by the name the Portal has for it, and its
 * profiles by their ids: what its own gateway calls them could be another agent's name.
 *
 * @param logins the agent each profile on this device signs in as; null when this device could not say, and then no
 *   machine is listed, since any of them could be this one.
 * @param connections each Cloud agent's connection in this app, by the agent this app's Portal login found there.
 */
export function listAgents(
  data: Overview,
  logins: Readonly<Record<string, string | null>> | null,
  profiles: Profile[],
  connections: ReadonlyMap<string, string>
) {
  const order = { local: 0, other: 1, cloud: 2 }
  const loginOf = (profile: string) => (logins && profile in logins ? logins[profile] : logins?.default)
  const here = new Set(Object.values(logins ?? {}))
  const agents = data.agents
    .flatMap(agent =>
      agent.revoked || (!logins && agent.kind === 'install')
        ? []
        : [{ agent, group: groupOf(agent, agent.kind === 'install' && here.has(agent.id)) }]
    )
    .sort(
      (one, two) =>
        order[one.group] - order[two.group] ||
        Number(two.agent.id === logins?.default) - Number(one.agent.id === logins?.default)
    )

  return agents.flatMap(({ agent, group }) => {
    const local = group === 'local'
    const connectionId = local ? LOCAL_CONNECTION_ID : connections.get(agent.id)
    const signsIn = (profile: string) => !local || loginOf(profile) === agent.id
    const known = new Map(
      profiles.flatMap(row => (row.connectionId === connectionId ? [[row.name, row] as const] : []))
    )
    const names = new Set([
      'default',
      ...[...known.keys(), ...agent.profiles.map(row => row.profile)].filter(name => signsIn(name))
    ])
    const label = (name: string) =>
      local && signsIn(name) ? profileLabel(known.get(name) ?? { name }) : name === 'default' ? agent.name : name
    const twin = agents.some(row => row.agent !== agent && row.group === group && row.agent.name === agent.name)

    return [...names].map(profile => ({
      ...effectiveProfile(data, agent, profile),
      agentId: agent.id,
      connectionId: signsIn(profile) ? connectionId : undefined,
      name: label(profile),
      defaultName: label('default'),
      group,
      machine: agent.name,
      /** Tells two agents of one name apart. */
      addedAt: twin && !local ? agent.createdAt : null,
      key: JSON.stringify([agent.id, profile])
    }))
  })
}

/** Who an account's card lists: everyone who may use it, and a profile that may not although its agent may. */
export function listedFor(agents: Agent[], accountId: string): Agent[] {
  const may = (agent: Agent) => accessLevel(agent.accounts[accountId] ?? none) !== 'none'
  const using = new Set(agents.flatMap(agent => (agent.profile === 'default' && may(agent) ? [agent.agentId] : [])))
  return agents.filter(agent => may(agent) || using.has(agent.agentId))
}
