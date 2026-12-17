import type { ModelOptionsResult } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { useQuery } from '@tanstack/react-query'
import { useEffect, useMemo, useState } from 'react'

import type { DesktopAgentRoster, DesktopConnectionsRegistry } from '@/global'
import { type CronDeliveryTarget, type CronJob, getGlobalModelOptions, getOwnerCronDeliveryTargets, getSkills, type SkillInfo } from '@/hermes'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $fleetRoster, refreshFleetRoster } from '@/store/fleet-roster'

import { useSimplifiedOwner } from '../chat/sidebar/use-simplified-agents'
import { cronModelChoiceValue, parseCronModelChoiceValue } from '../cron/cron-job-model'

import { MODEL_DEFAULT, type RoutineDraft } from './routine-draft'
import { agentChatTarget, deliveryTargets } from './routine-model'

// "Run on": the machine a routine runs on. The sheet's own machine is `connectionId: null`; another is
// a saved connection the app is already signed in to (the fleet roster lists it reachable and not
// waiting on a sign-in). Choosing another machine never moves anything: a new routine is created
// there, and an existing one is copied there as a separate, paused routine. What the routine relies
// on (its model, skills, channels, folder) is checked against THAT machine, and Save stays blocked
// until each gap is corrected by hand: nothing local-only is carried over or dropped silently.

export interface RunOnChoice {
  /** null: the machine the Routines page is showing. */
  connectionId: null | string
  label: string
  /** That machine's agents, by profile name. */
  profiles: string[]
}

function machineLabel(
  connectionId: null | string,
  roster: DesktopAgentRoster | null,
  registry: DesktopConnectionsRegistry | null
): string {
  return (
    registry?.connections.find(row => row.id === connectionId)?.label ||
    roster?.sources.find(source => source.connectionId === connectionId)?.label ||
    ''
  )
}

/** The window's machine first, then every other machine the app is signed in to that answers and
 *  lists an agent. Nothing to choose (one entry) when there is no other such machine. */
export function runOnChoices(
  roster: DesktopAgentRoster | null,
  registry: DesktopConnectionsRegistry | null,
  windowId: null | string,
  windowLabel: string
): RunOnChoice[] {
  const own: RunOnChoice = {
    connectionId: null,
    label: machineLabel(windowId, roster, registry) || windowLabel,
    profiles: []
  }

  const others = (roster?.sources ?? [])
    .filter(source => source.connectionId !== windowId && source.reachable && !source.needsSignIn)
    .map(source => ({
      connectionId: source.connectionId,
      label: machineLabel(source.connectionId, roster, registry) || source.connectionId,
      profiles: (roster?.agents ?? [])
        .filter(agent => agent.connectionId === source.connectionId && agent.reachable !== false)
        .map(agent => agent.profile)
    }))
    .filter(choice => choice.profiles.length > 0)

  return [own, ...others]
}

export function useRunOnChoices(windowLabel: string): RunOnChoice[] {
  const roster = useStore($fleetRoster)
  const registry = useStore($connectionsRegistry)
  const windowId = useSimplifiedOwner()

  // The roster is read on demand, never on a timer: opening the sheet asks (throttled) for a fresh one.
  useEffect(() => void refreshFleetRoster(), [])

  return useMemo(() => runOnChoices(roster, registry, windowId, windowLabel), [registry, roster, windowId, windowLabel])
}

/** The agent a routine gets on another machine: the same name when that machine has it, else its
 *  default agent, else its first. */
export function agentOnHost(profile: string, profiles: readonly string[]): string {
  return profiles.includes(profile) ? profile : profiles.includes('default') ? 'default' : (profiles[0] ?? profile)
}

/** What a routine relies on that only the sheet's machine has: its working folder, and other routines'
 *  results it reads. A copy cannot take them along. */
export interface LocalOnly {
  workdir: null | string
  chained: string[]
}

export function localOnlyOf(job: CronJob | null): LocalOnly {
  return {
    chained: (job?.context_from ?? []).filter(id => id !== 'self'),
    workdir: job?.workdir?.trim() || null
  }
}

export interface HostGaps {
  /** The pinned model, when the machine's signed-in providers do not offer it. */
  model: null | string
  skills: string[]
  channels: string[]
  localOnly: boolean
}

export interface HostFacts {
  models?: ModelOptionsResult
  skills?: SkillInfo[]
  targets?: CronDeliveryTarget[]
}

/** What the chosen machine lacks for `draft`, from what it answered. Pure: tested as data. */
export function hostGaps(draft: RoutineDraft, facts: HostFacts, localOnly: LocalOnly): HostGaps {
  const offered = (facts.models?.providers ?? []).filter(provider => provider.authenticated !== false)

  const modelOffered =
    draft.model === MODEL_DEFAULT ||
    offered.some(provider => (provider.models ?? []).some(model => cronModelChoiceValue(provider.slug, model) === draft.model))

  const skillNames = new Set((facts.skills ?? []).map(skill => skill.name))
  const ready = new Set((facts.targets ?? []).filter(target => target.home_target_set).map(target => target.id))

  return {
    channels: deliveryTargets(draft.deliver).filter(id => {
      const chat = agentChatTarget(id)

      return chat === null ? !ready.has(id) : chat !== '' && chat !== draft.profile
    }),
    localOnly: Boolean(localOnly.workdir || localOnly.chained.length),
    model: modelOffered ? null : modelName(draft.model),
    skills: draft.skills.filter(skill => !skillNames.has(skill))
  }
}

/** A pinned model as the gap names it: the model and the provider it is set up under here. */
function modelName(value: string): string {
  const choice = parseCronModelChoiceValue(value)

  return choice ? (choice.provider ? `${choice.model} (${choice.provider})` : choice.model) : value
}

export function hasGaps(gaps: HostGaps): boolean {
  return Boolean(gaps.model || gaps.skills.length || gaps.channels.length || gaps.localOnly)
}

export type HostCheck =
  | { state: 'here' }
  | { state: 'checking' }
  | { state: 'failed'; retry: () => void }
  | { state: 'checked'; gaps: HostGaps }

const scopeOf = (draft: RoutineDraft) => ({ connectionId: draft.connectionId, profile: draft.profile })

/** The model catalog of the agent a routine runs as, on the machine it runs on. */
export function hostModelsQuery(connectionId: null | string, profile: string) {
  return {
    queryFn: () => getGlobalModelOptions({ explicitOnly: true }, { connectionId, profile }),
    queryKey: ['routine-host-models', connectionId ?? '', profile]
  }
}

/** Asks the chosen machine what it has, only for what the routine relies on. `here` for the sheet's
 *  own machine: its routines save exactly as before. */
export function useHostCheck(draft: RoutineDraft, localOnly: LocalOnly): HostCheck {
  const remote = draft.connectionId !== null
  const scope = scopeOf(draft)
  const needsModel = remote && draft.model !== MODEL_DEFAULT
  const needsSkills = remote && draft.skills.length > 0
  const needsTargets = remote && deliveryTargets(draft.deliver).length > 0

  const models = useQuery({ ...hostModelsQuery(draft.connectionId, draft.profile), enabled: needsModel })

  const skills = useQuery({
    enabled: needsSkills,
    queryFn: () => getSkills(scope),
    queryKey: ['routine-host-skills', draft.connectionId ?? '', draft.profile]
  })

  // The same key the delivery field reads, so the two share one answer.
  const targets = useQuery({
    enabled: needsTargets,
    queryFn: () => getOwnerCronDeliveryTargets(scope),
    queryKey: ['cron-delivery-targets', draft.connectionId ?? '', draft.profile]
  })

  if (!remote) {
    return { state: 'here' }
  }

  const asked = [needsModel && models, needsSkills && skills, needsTargets && targets].filter(query => query !== false)
  const failed = asked.filter(query => query.isError)

  if (failed.length) {
    return { retry: () => failed.forEach(query => void query.refetch()), state: 'failed' }
  }

  if (asked.some(query => query.isPending)) {
    return { state: 'checking' }
  }

  return {
    gaps: hostGaps(draft, { models: models.data, skills: skills.data, targets: targets.data }, localOnly),
    state: 'checked'
  }
}

/** Save goes ahead only on the sheet's own machine or once the chosen one has answered with no gaps. */
export function hostBlocksSave(check: HostCheck): boolean {
  return check.state === 'checking' || check.state === 'failed' || (check.state === 'checked' && hasGaps(check.gaps))
}

export interface RunOn {
  choices: RunOnChoice[]
  check: HostCheck
  /** The chosen machine (the sheet's own when none is). */
  host: RunOnChoice | undefined
  /** Editing with another machine chosen: saving makes a paused copy there. */
  copying: boolean
  blocked: boolean
  pick: (choice: RunOnChoice) => void
  dropLocalOnly: () => void
}

/** Run on for one sheet: the choices, the chosen machine's check, and picking (which moves the draft's
 *  agent to one that machine has, and back to the sheet's own agent on this machine). */
export function useRunOn(
  job: CronJob | null,
  draft: RoutineDraft,
  set: (patch: Partial<RoutineDraft>) => void,
  windowLabel: string
): RunOn {
  const choices = useRunOnChoices(windowLabel)
  const [homeProfile] = useState(draft.profile)
  const [localOnly, setLocalOnly] = useState(() => localOnlyOf(job))
  const check = useHostCheck(draft, localOnly)

  return {
    blocked: hostBlocksSave(check),
    check,
    choices,
    copying: Boolean(job) && draft.connectionId !== null,
    dropLocalOnly: () => setLocalOnly({ chained: [], workdir: null }),
    host: choices.find(choice => choice.connectionId === draft.connectionId) ?? choices[0],
    pick: choice =>
      set({
        connectionId: choice.connectionId,
        profile: choice.connectionId === null ? homeProfile : agentOnHost(draft.profile, choice.profiles)
      })
  }
}
