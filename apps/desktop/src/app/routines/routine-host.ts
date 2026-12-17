import type { ModelOptionsResult } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { useQuery } from '@tanstack/react-query'
import { useEffect, useMemo, useState } from 'react'

import type { DesktopAgentRoster, DesktopConnectionsRegistry } from '@/global'
import {
  type CronDeliveryTarget,
  type CronJob,
  getGlobalModelOptions,
  getOwnerCronDeliveryTargets,
  getSkills,
  type SkillInfo
} from '@/hermes'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $fleetRoster, refreshFleetRoster } from '@/store/fleet-roster'

import { useSimplifiedOwner } from '../chat/sidebar/use-simplified-agents'
import { cronModelChoiceValue, parseCronModelChoiceValue } from '../cron/cron-job-model'

import { failureOnlyTargets, MODEL_DEFAULT, type RoutineDraft } from './routine-draft'
import { agentChatTarget, deliveryTargets } from './routine-model'

// "Run on": the machine a routine runs on. The sheet's origin machine is `connectionId: null`; another is
// a saved connection the app is already signed in to (the fleet roster lists it reachable and not
// waiting on a sign-in). Choosing another machine never moves anything: a new routine is created
// there, and an existing one is copied there as a separate, paused routine. What the routine relies
// on (its model, skills, channels, folder) is checked against THAT machine, and Save stays blocked
// until each gap is corrected by hand: nothing local-only is carried over or dropped silently.

export interface RunOnChoice {
  /** null: the machine the sheet opened on (its origin), even after the window moves elsewhere. */
  connectionId: null | string
  label: string
  /** That machine's agents, by profile name. */
  profiles: string[]
  /** The chosen machine no longer answers (signed out, unreachable or removed). Kept so the sheet
   *  still names it; Save is blocked while it is chosen. */
  unavailable?: boolean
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

/** Every label the registry and roster know right now, by connection id: remembered so a machine
 *  that disappears keeps its own name instead of borrowing another's. */
export function knownMachineLabels(
  roster: DesktopAgentRoster | null,
  registry: DesktopConnectionsRegistry | null
): Record<string, string> {
  const labels: Record<string, string> = {}

  for (const source of roster?.sources ?? []) {
    if (source.label) {
      labels[source.connectionId] = source.label
    }
  }

  for (const row of registry?.connections ?? []) {
    if (row.label) {
      labels[row.id] = row.label
    }
  }

  return labels
}

const profilesOn = (roster: DesktopAgentRoster | null, connectionId: null | string) =>
  (roster?.agents ?? [])
    .filter(agent => agent.connectionId === connectionId && agent.reachable !== false)
    .map(agent => agent.profile)

/** The origin machine first, then every other machine the app is signed in to that answers and lists
 *  an agent, then the pinned choice when it no longer qualifies (marked unavailable, under its own
 *  name). A label never falls back to the window's: only an unknown origin reads as `windowLabel`. */
export function runOnChoices(
  roster: DesktopAgentRoster | null,
  registry: DesktopConnectionsRegistry | null,
  originId: null | string,
  windowLabel: string,
  pinned: null | string = null,
  remembered: Readonly<Record<string, string>> = {}
): RunOnChoice[] {
  const labelOf = (id: null | string) => machineLabel(id, roster, registry) || (id === null ? '' : remembered[id] || '')

  const own: RunOnChoice = {
    connectionId: null,
    label: labelOf(originId) || (originId === null || originId === 'local' ? windowLabel : originId),
    profiles: originId === null ? [] : profilesOn(roster, originId)
  }

  const others = (roster?.sources ?? [])
    .filter(source => source.connectionId !== originId && source.reachable && !source.needsSignIn)
    .map(source => ({
      connectionId: source.connectionId,
      label: labelOf(source.connectionId) || source.connectionId,
      profiles: profilesOn(roster, source.connectionId)
    }))
    .filter(choice => choice.profiles.length > 0)

  const lost =
    pinned !== null && !others.some(choice => choice.connectionId === pinned)
      ? [{ connectionId: pinned, label: labelOf(pinned) || pinned, profiles: [], unavailable: true }]
      : []

  return [own, ...others, ...lost]
}

/** The machine the window showed when the sheet opened: the first one it resolves to, kept while the
 *  window switches elsewhere, so "this machine" keeps meaning the one the routine came from. */
function usePinnedOrigin(windowId: null | string): null | string {
  const [origin, setOrigin] = useState(windowId)

  if (origin === null && windowId !== null) {
    setOrigin(windowId)
  }

  return origin ?? windowId
}

function useRememberedLabels(roster: DesktopAgentRoster | null, registry: DesktopConnectionsRegistry | null) {
  const [remembered, setRemembered] = useState<Record<string, string>>(() => knownMachineLabels(roster, registry))

  useEffect(() => setRemembered(prev => ({ ...prev, ...knownMachineLabels(roster, registry) })), [registry, roster])

  return remembered
}

export function useRunOnChoices(
  windowLabel: string,
  pinned: null | string = null
): { choices: RunOnChoice[]; origin: null | string; windowId: null | string } {
  const roster = useStore($fleetRoster)
  const registry = useStore($connectionsRegistry)
  const windowId = useSimplifiedOwner()
  const origin = usePinnedOrigin(windowId)
  const remembered = useRememberedLabels(roster, registry)

  // The roster is read on demand, never on a timer: opening the sheet asks (throttled) for a fresh one.
  useEffect(() => void refreshFleetRoster(), [])

  const choices = useMemo(
    () => runOnChoices(roster, registry, origin, windowLabel, pinned, remembered),
    [origin, pinned, registry, remembered, roster, windowLabel]
  )

  return { choices, origin, windowId }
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
  /** The routine's agent, when the machine does not list it. */
  profile: null | string
  /** The agent the machine has instead (agentOnHost), or null when it lists none. */
  profileSwap: null | string
  /** The pinned model, when the machine's signed-in providers do not offer it. */
  model: null | string
  skills: string[]
  channels: string[]
  /** Channels only failures go to (failureOnlyTargets) that the machine cannot send to. The sheet does
   *  not edit failure routing, so this gap has no fix here: it blocks until that machine can send there. */
  failureChannels: string[]
  localOnly: boolean
}

export interface HostFacts {
  /** The machine's agents; absent when not checked. */
  profiles?: readonly string[]
  models?: ModelOptionsResult
  skills?: SkillInfo[]
  targets?: CronDeliveryTarget[]
}

/** What the chosen machine lacks for `draft`, from what it answered. `failureOnly`: channels only
 *  failures go to, checked the same way. Pure: tested as data. */
export function hostGaps(
  draft: RoutineDraft,
  facts: HostFacts,
  localOnly: LocalOnly,
  failureOnly: readonly string[] = []
): HostGaps {
  const offered = (facts.models?.providers ?? []).filter(provider => provider.authenticated !== false)

  const modelOffered =
    draft.model === MODEL_DEFAULT ||
    offered.some(provider =>
      (provider.models ?? []).some(model => cronModelChoiceValue(provider.slug, model) === draft.model)
    )

  // A skill turned off there does not run there.
  const skillNames = new Set((facts.skills ?? []).filter(skill => skill.enabled !== false).map(skill => skill.name))
  const ready = new Set((facts.targets ?? []).filter(target => target.home_target_set).map(target => target.id))

  const missing = (id: string) => {
    const chat = agentChatTarget(id)

    return chat === null ? !ready.has(id) : chat !== '' && chat !== draft.profile
  }

  const profile = facts.profiles && !facts.profiles.includes(draft.profile) ? draft.profile : null
  const swap = profile && facts.profiles?.length ? agentOnHost(profile, facts.profiles) : null

  return {
    channels: deliveryTargets(draft.deliver).filter(missing),
    failureChannels: failureOnly.filter(missing),
    localOnly: Boolean(localOnly.workdir || localOnly.chained.length),
    model: modelOffered ? null : modelName(draft.model),
    profile,
    profileSwap: swap && facts.profiles?.includes(swap) ? swap : null,
    skills: draft.skills.filter(skill => !skillNames.has(skill))
  }
}

/** A pinned model as the gap names it: the model and the provider it is set up under here. */
function modelName(value: string): string {
  const choice = parseCronModelChoiceValue(value)

  return choice ? (choice.provider ? `${choice.model} (${choice.provider})` : choice.model) : value
}

export function hasGaps(gaps: HostGaps): boolean {
  return Boolean(
    gaps.profile ||
    gaps.model ||
    gaps.skills.length ||
    gaps.channels.length ||
    gaps.failureChannels.length ||
    gaps.localOnly
  )
}

export type HostCheck =
  | { state: 'here' }
  | { state: 'checking' }
  /** The chosen machine no longer answers: nothing about it can be checked, its agents included. */
  | { state: 'unreachable' }
  | { state: 'failed'; retry: () => void }
  | { state: 'checked'; gaps: HostGaps }

/** Where a draft actually goes: its chosen machine, else the origin. `here` only while the origin is
 *  still the window's machine; once the window moves, the origin is checked like any other machine. */
export interface HostTarget {
  connectionId: null | string
  here: boolean
  /** The target's agents when known (the profile gap), else null. */
  profiles: null | readonly string[]
  /** The chosen machine no longer answers: not asked anything, and never read as "has no agents". */
  unreachable: boolean
}

export function hostTarget(
  draft: Pick<RoutineDraft, 'connectionId'>,
  origin: null | string,
  windowId: null | string,
  host: RunOnChoice | undefined
): HostTarget {
  if (draft.connectionId !== null) {
    return {
      connectionId: draft.connectionId,
      here: false,
      profiles: host?.profiles ?? [],
      unreachable: Boolean(host?.unavailable)
    }
  }

  const moved = origin !== null && origin !== windowId

  return {
    connectionId: origin,
    here: !moved,
    profiles: moved && host?.profiles.length ? host.profiles : null,
    unreachable: false
  }
}

/** The model catalog of the agent a routine runs as, on the machine it runs on. */
export function hostModelsQuery(connectionId: null | string, profile: string) {
  return {
    queryFn: () => getGlobalModelOptions({ explicitOnly: true }, { connectionId, profile }),
    queryKey: ['routine-host-models', connectionId ?? '', profile]
  }
}

interface Asked {
  isError: boolean
  isFetching: boolean
  isPending: boolean
  refetch: () => unknown
}

/** A check authorizes only from settled answers: a failed one (stale data or not) fails, and one still
 *  loading or refreshing is checking, never its previous answer. */
export function askedState(asked: readonly Asked[]): 'checking' | 'failed' | 'settled' {
  if (asked.some(query => query.isError)) {
    return 'failed'
  }

  return asked.some(query => query.isPending || query.isFetching) ? 'checking' : 'settled'
}

/** Asks the target machine what it has, only for what the routine relies on. `here` for the sheet's
 *  own machine while the window still shows it: its routines save exactly as before. `failureOnly`:
 *  channels only failures go to, checked even once the draft stops sending results there. */
export function useHostCheck(
  draft: RoutineDraft,
  localOnly: LocalOnly,
  target: HostTarget,
  failureOnly: readonly string[] = []
): HostCheck {
  const remote = !target.here && !target.unreachable
  const scope = { connectionId: target.connectionId, profile: draft.profile }
  const needsModel = remote && draft.model !== MODEL_DEFAULT
  const needsSkills = remote && draft.skills.length > 0
  const needsTargets = remote && (deliveryTargets(draft.deliver).length > 0 || failureOnly.length > 0)

  const models = useQuery({ ...hostModelsQuery(target.connectionId, draft.profile), enabled: needsModel })

  const skills = useQuery({
    enabled: needsSkills,
    queryFn: () => getSkills(scope),
    queryKey: ['routine-host-skills', target.connectionId ?? '', draft.profile]
  })

  // The same key the delivery field reads, so the two share one answer.
  const targets = useQuery({
    enabled: needsTargets,
    queryFn: () => getOwnerCronDeliveryTargets(scope),
    queryKey: ['cron-delivery-targets', target.connectionId ?? '', draft.profile]
  })

  if (target.unreachable) {
    return { state: 'unreachable' }
  }

  if (!remote) {
    return { state: 'here' }
  }

  const asked = [needsModel && models, needsSkills && skills, needsTargets && targets].filter(query => query !== false)
  const state = askedState(asked)

  if (state === 'failed') {
    return { retry: () => asked.filter(query => query.isError).forEach(query => void query.refetch()), state: 'failed' }
  }

  if (state === 'checking') {
    return { state: 'checking' }
  }

  const facts = {
    models: models.data,
    profiles: target.profiles ?? undefined,
    skills: skills.data,
    targets: targets.data
  }

  const gaps = hostGaps(draft, facts, draft.connectionId === null ? NO_LOCAL_ONLY : localOnly, failureOnly)

  return { gaps, state: 'checked' }
}

const NO_LOCAL_ONLY: LocalOnly = { chained: [], workdir: null }
const NO_TARGETS: readonly string[] = []

/** Save goes ahead only on the sheet's own machine or once the chosen one has answered with no gaps. */
export function hostBlocksSave(check: HostCheck): boolean {
  return (
    check.state === 'checking' ||
    check.state === 'failed' ||
    check.state === 'unreachable' ||
    (check.state === 'checked' && hasGaps(check.gaps))
  )
}

export interface RunOn {
  choices: RunOnChoice[]
  check: HostCheck
  /** The chosen machine; the origin's choice when none is. Never another machine's: a chosen machine
   *  that disappears stays here, marked unavailable. */
  host: RunOnChoice | undefined
  /** The machine the sheet opened on (what `connectionId: null` means), kept when the window switches.
   *  Send it as the request pin; never resolve null from the window at submit time. */
  origin: null | string
  /** The chosen machine no longer answers. Folded into `blocked`. */
  unavailable: boolean
  /** Editing with another machine chosen: saving makes a paused copy there. */
  copying: boolean
  blocked: boolean
  pick: (choice: RunOnChoice) => void
  dropLocalOnly: () => void
}

/** Run on for one sheet: the choices, the target machine's check, and picking (which moves the draft's
 *  agent to one that machine has, and back to the sheet's own agent on the origin). Dropping what only
 *  the origin has applies to the machine it was dropped for: choosing another machine brings it back. */
export function useRunOn(
  job: CronJob | null,
  draft: RoutineDraft,
  set: (patch: Partial<RoutineDraft>) => void,
  windowLabel: string
): RunOn {
  const { choices, origin, windowId } = useRunOnChoices(windowLabel, draft.connectionId)
  const [homeProfile] = useState(draft.profile)
  const [droppedFor, setDroppedFor] = useState<{ on: null | string } | null>(null)

  if (droppedFor && droppedFor.on !== draft.connectionId) {
    setDroppedFor(null)
  }

  const localOnly = useMemo(() => (droppedFor ? NO_LOCAL_ONLY : localOnlyOf(job)), [droppedFor, job])
  const host = choices.find(choice => choice.connectionId === draft.connectionId) ?? choices[0]
  const unavailable = Boolean(host?.unavailable)
  // A copy keeps the source's failure route (routine-draft.ts::copyPayload): its failure-only channels
  // must work on the chosen machine too. In place, the routine already sends failures from where it is.
  const failureOnly = job && draft.connectionId !== null ? failureOnlyTargets(draft, job) : NO_TARGETS
  const check = useHostCheck(draft, localOnly, hostTarget(draft, origin, windowId, host), failureOnly)

  return {
    blocked: unavailable || hostBlocksSave(check),
    check,
    choices,
    copying: Boolean(job) && draft.connectionId !== null,
    dropLocalOnly: () => setDroppedFor({ on: draft.connectionId }),
    host,
    origin,
    pick: choice =>
      set({
        connectionId: choice.connectionId,
        profile: choice.connectionId === null ? homeProfile : agentOnHost(draft.profile, choice.profiles)
      }),
    unavailable
  }
}
