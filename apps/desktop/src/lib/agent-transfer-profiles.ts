/**
 * Copy this computer's agents (profiles) into a Hermes Cloud machine, beside the agents already
 * there. The source packs the chosen profiles (`POST /api/ops/transfer/pack`: each one's files,
 * chats and API keys, never its sign-ins), the pack streams over like a backup, and the cloud
 * machine adds each as a NEW profile under the name chosen here (`POST /api/ops/transfer/profiles`),
 * re-checking every name when it publishes it. Nothing on this computer changes.
 * Pure async over an injected `request`, so it is tested without Electron.
 */

import { randomUuid } from '@hermes/shared'

import {
  copyArchive,
  type TransferEndpoint,
  type TransferProgress,
  type TransferRequestFn,
  type TransferTiming
} from './agent-transfer'

/** A profile name a new agent can take: what `hermes_cli.profiles` accepts, never `default`. */
const NAME_RE = /^[a-z0-9][a-z0-9_-]{0,63}$/
const RESERVED = new Set(['default', 'hermes', 'root', 'sudo', 'test', 'tmp'])
const POLL_MS = 1_000
const POLL_FAILURES = 10
const NAME_MAX = 64

/** One of this computer's agents. */
export interface LocalAgent {
  displayName: string
  name: string
}

/** A local agent to copy, and the name it gets on the cloud machine. */
export interface AgentChoice {
  agent: LocalAgent
  name: string
}

export interface AgentsResult {
  actionId: string
  created: string[]
  failed: { error: string; name: string }[]
  /** Bots switched off, by new agent name. */
  messagingOff: Record<string, string[]>
  /** Routines that arrived paused, by new agent name. */
  routinesPaused: Record<string, number>
  /** Sign-ins each new agent had here and must redo there (provider names), by new agent name. */
  signIns: Record<string, string[]>
}

export const agentLabel = (agent: LocalAgent) => agent.displayName || agent.name

const slug = (text: string) =>
  text
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9_-]+/g, '-')
    .replace(/^[-_]+|[-_]+$/g, '')
    .slice(0, NAME_MAX)

export const validAgentName = (name: string) => NAME_RE.test(name) && !RESERVED.has(name)

/** A free name for `agent` on a machine that has `taken`: its own when free, else `<name>-<host>`
 *  (the default agent: its display name, else the host), numbered on. Matches the CLI's suggestion. */
export function suggestAgentName(agent: LocalAgent, taken: string[], host: string): string {
  const used = new Set(taken.map(name => name.toLowerCase()))
  if (agent.name !== 'default' && !used.has(agent.name)) {
    return agent.name
  }
  const candidates =
    agent.name === 'default'
      ? [slug(agent.displayName), slug(host), 'agent']
      : [slug(`${agent.name}-${host}`), agent.name]
  const base = candidates.find(validAgentName) ?? 'agent'
  let candidate = base
  for (let number = 2; used.has(candidate) || !validAgentName(candidate); number += 1) {
    const suffix = `-${number}`
    candidate = `${base.slice(0, NAME_MAX - suffix.length)}${suffix}`
  }
  return candidate
}

/** A name for each of `agents` on a machine that has `taken`, as the CLI plans them: a name the batch
 *  already uses counts as taken (the other agents' own free names, then each suggestion made before),
 *  so a default agent shown as "Work" beside an agent `work` is not offered `work` too. */
export function planAgentNames(agents: LocalAgent[], taken: string[], host: string): string[] {
  const used = new Set(taken.map(name => name.toLowerCase()))
  const reserved = agents.map(agent => (agent.name !== 'default' && !used.has(agent.name) ? agent.name : ''))
  const planned: string[] = []
  agents.forEach((agent, index) => {
    const others = reserved.filter((name, owner) => owner !== index && name)
    planned.push(suggestAgentName(agent, [...taken, ...others, ...planned], host))
  })
  return planned
}

export type NameProblem = 'duplicate' | 'invalid' | 'taken' | null

/** Why `choice`'s name cannot be used: the rules a profile name follows, free on the cloud
 *  machine, and not chosen twice in this batch. */
export function agentNameProblem(choice: AgentChoice, choices: AgentChoice[], taken: string[]): NameProblem {
  const name = choice.name.trim()
  if (!validAgentName(name)) {
    return 'invalid'
  }
  if (taken.some(other => other.toLowerCase() === name)) {
    return 'taken'
  }
  return choices.filter(other => other.name.trim() === name).length > 1 ? 'duplicate' : null
}

/** This machine's agents and its host name, read from the source backend. */
export async function localAgents(
  request: TransferRequestFn,
  source: TransferEndpoint
): Promise<{ agents: LocalAgent[]; host: string }> {
  const [listed, machine] = await Promise.all([
    request<{ profiles?: { display_name?: string; name: string }[] }>(source, { path: '/api/profiles' }),
    request<{ host?: string }>(source, { path: '/api/ops/transfer/profiles' })
  ])
  return {
    agents: (listed.profiles ?? []).map(row => ({ displayName: row.display_name ?? '', name: row.name })),
    host: machine.host ?? 'computer'
  }
}

/** The names the cloud machine's agents already use. Refused for a cloud agent too old to receive
 *  agents side by side, which is never replaced instead. */
export async function cloudAgentNames(request: TransferRequestFn, target: TransferEndpoint): Promise<string[]> {
  const status = await request<null | { config_file_tooling?: boolean; profile_import?: number }>(target, {
    path: '/api/status'
  })
  if (!status?.profile_import) {
    throw new Error('This cloud machine needs a Hermes update to receive agents side by side.')
  }
  if (status.config_file_tooling === false) {
    throw new Error('This cloud machine keeps its settings in remote configuration, so it cannot receive agents.')
  }
  return (await request<{ names?: string[] }>(target, { path: '/api/ops/transfer/profiles' })).names ?? []
}

interface RunStatus {
  exit_code: null | number
  interrupted?: boolean
  lines?: string[]
  result?: {
    created?: { name: string; pending?: boolean }[]
    failed?: { error: string; name: string }[]
    messaging_off?: Record<string, string[]>
    routines_paused?: Record<string, number>
  }
  running: boolean
}

/** The run ended (interrupted, or failed as a whole): known for certain, unlike a lost poll. A
 *  retry then starts a new copy; after a lost poll it resumes this one. */
export class RunEnded extends Error {}

/** *status*, when the run has ended: returned when it succeeded, thrown as `RunEnded` otherwise;
 *  undefined while it runs. */
function ended(status: RunStatus, onLine: (line: string) => void): RunStatus | undefined {
  const last = status.lines?.at(-1)
  if (last) {
    onLine(last)
  }
  if (status.interrupted) {
    throw new RunEnded('The cloud machine stopped before it added every agent.')
  }
  if (status.running) {
    return undefined
  }
  if (status.exit_code !== 0) {
    throw new RunEnded(status.lines?.slice(-3).join('\n') || 'The cloud machine could not add the agents.')
  }
  return status
}

async function waitForRun(
  request: TransferRequestFn,
  target: TransferEndpoint,
  actionId: string,
  onLine: (line: string) => void,
  timing: TransferTiming
): Promise<RunStatus> {
  let failures = 0
  for (;;) {
    await timing.sleep(POLL_MS)
    let status: RunStatus
    try {
      status = await request<RunStatus>(target, {
        path: `/api/ops/transfer/profiles/status?action_id=${encodeURIComponent(actionId)}`
      })
      failures = 0
    } catch (error) {
      failures += 1
      if (failures > POLL_FAILURES) {
        throw error
      }
      continue
    }
    const done = ended(status, onLine)
    if (done) {
      return done
    }
  }
}

/** The id a cloud machine gives the copy started with `requestKey` (`import_ops._action_id` for its
 *  default home): a client that minted the key knows the run, and its Undo, with no reply. */
export async function runIdFor(requestKey: string): Promise<string> {
  const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(`default\u0000${requestKey}`))
  return Array.from(new Uint8Array(digest), byte => byte.toString(16).padStart(2, '0'))
    .join('')
    .slice(0, 32)
}

/** One agent of a pack: its name here and the sign-ins that stay behind. */
export interface PackedAgent {
  name: string
  sign_ins?: string[]
}

export interface AgentsTransferOptions {
  /** The run's id once the cloud machine accepted it: what Undo removes. */
  onAccepted?: (actionId: string) => void
  /** Before the start is sent: its request key and the run id it gets, kept so a retry after a
   *  lost reply reuses the key (the cloud machine answers with that run) and Undo finds the run
   *  by it (`runIdFor`). */
  onPending?: (requestKey: string, packed: PackedAgent[]) => void
  /** What the pending start's pack held (each agent's sign-ins left behind), for its resumed run. */
  packed?: PackedAgent[]
  /** A key an earlier attempt sent and never heard back about. */
  requestKey?: string
  /** Honoured until the cloud machine accepts the run. */
  signal?: AbortSignal
  timing?: TransferTiming
}

const realTiming: TransferTiming = { sleep: ms => new Promise(resolve => setTimeout(resolve, ms)) }

/** Pack `choices` on `source`, stream the pack to `target`, and add them there. */
export async function transferAgents(
  request: TransferRequestFn,
  source: TransferEndpoint,
  target: TransferEndpoint,
  choices: AgentChoice[],
  onProgress: (progress: TransferProgress) => void,
  { onAccepted, onPending, packed, requestKey, signal, timing = realTiming }: AgentsTransferOptions = {}
): Promise<AgentsResult> {
  signal?.throwIfAborted()
  await cloudAgentNames(request, target)
  if (requestKey) {
    // A start sent before whose reply never came: if the machine has that run, follow it to its
    // end instead of packing and uploading everything again.
    const resumed = await resumeRun(request, target, requestKey, { choices, onAccepted, onProgress, packed, timing })
    if (resumed) {
      return resumed
    }
  }
  requestKey ??= randomUuid()
  onProgress({ phase: 'backup' })
  const pack = await request<{ archive: string; profiles: { name: string; sign_ins?: string[] }[] }>(source, {
    body: { profiles: choices.map(choice => choice.agent.name) },
    method: 'POST',
    path: '/api/ops/transfer/pack',
    timeoutMs: 600_000
  })
  let uploaded: { size: number; uploadId: string }
  try {
    onProgress({ fraction: 0, phase: 'upload' })
    uploaded = await copyArchive(
      request,
      source,
      target,
      pack.archive,
      fraction => onProgress({ fraction, phase: 'upload' }),
      {
        signal,
        timing
      }
    )
  } finally {
    // It holds the agents' API keys; the cloud machine has it now.
    void request(source, {
      body: { archive: pack.archive },
      method: 'POST',
      path: '/api/ops/transfer/pack/discard'
    }).catch(() => undefined)
  }
  signal?.throwIfAborted()
  onProgress({ phase: 'restore' })
  const body = {
    profiles: choices.map(choice => ({ archive_root: choice.agent.name, name: choice.name.trim() })),
    request_key: requestKey,
    size: uploaded.size,
    upload_id: uploaded.uploadId
  }
  // A request key: a retry after a lost reply answers with the run it already started.
  onPending?.(requestKey, pack.profiles)
  let started: { action_id: string } | undefined
  for (let attempt = 0; !started; attempt += 1) {
    try {
      started = await request<{ action_id: string }>(target, {
        body,
        method: 'POST',
        path: '/api/ops/transfer/profiles'
      })
    } catch (error) {
      if (attempt >= 4 || /^4\d\d:/.test(String(error instanceof Error ? error.message : error))) {
        throw error
      }
      await timing.sleep(Math.min(8000, 500 * 2 ** attempt))
    }
  }
  onAccepted?.(started.action_id)
  const done = await waitForRun(
    request,
    target,
    started.action_id,
    line => onProgress({ line, phase: 'restore' }),
    timing
  )
  return agentsResult(started.action_id, done, choices, pack.profiles)
}

function agentsResult(actionId: string, done: RunStatus, choices: AgentChoice[], packed: PackedAgent[]): AgentsResult {
  const created = (done.result?.created ?? []).filter(row => !row.pending).map(row => row.name)
  const signIns: Record<string, string[]> = {}
  for (const choice of choices) {
    const providers = packed.find(row => row.name === choice.agent.name)?.sign_ins ?? []
    if (created.includes(choice.name.trim()) && providers.length) {
      signIns[choice.name.trim()] = providers
    }
  }
  return {
    actionId,
    created,
    failed: done.result?.failed ?? [],
    messagingOff: done.result?.messaging_off ?? {},
    routinesPaused: done.result?.routines_paused ?? {},
    signIns
  }
}

/** The run a start with `requestKey` began on `target`, followed to its end; undefined when the
 *  machine has no such run (the start never arrived), so the caller copies as usual. */
async function resumeRun(
  request: TransferRequestFn,
  target: TransferEndpoint,
  requestKey: string,
  {
    choices,
    onAccepted,
    onProgress,
    packed = [],
    timing
  }: {
    choices: AgentChoice[]
    onAccepted?: (actionId: string) => void
    onProgress: (progress: TransferProgress) => void
    packed?: PackedAgent[]
    timing: TransferTiming
  }
): Promise<AgentsResult | undefined> {
  const actionId = await runIdFor(requestKey)
  let first: RunStatus
  try {
    first = await request<RunStatus>(target, {
      path: `/api/ops/transfer/profiles/status?action_id=${encodeURIComponent(actionId)}`
    })
  } catch (error) {
    if (/^404:.*unknown_action/s.test(String(error instanceof Error ? error.message : error))) {
      return undefined
    }
    throw error
  }
  onAccepted?.(actionId)
  onProgress({ phase: 'restore' })
  const onLine = (line: string) => onProgress({ line, phase: 'restore' })
  // The first answer may already be the end: use it, never poll past a run that has finished.
  const done = ended(first, onLine) ?? (await waitForRun(request, target, actionId, onLine, timing))
  // The sign-ins left behind come from the pending start's own pack, kept with its key.
  return agentsResult(actionId, done, choices, packed)
}

/** Remove exactly the agents the run `actionId` created on the cloud machine. A run the machine has
 *  no record of (a start that never arrived) added nothing: there is nothing to undo. */
export async function undoAgentsTransfer(request: TransferRequestFn, target: TransferEndpoint, actionId: string) {
  let done: { failed?: { error: string; name: string }[]; ok: boolean }
  try {
    done = await request(target, {
      body: { action_id: actionId },
      method: 'POST',
      path: '/api/ops/transfer/profiles/undo'
    })
  } catch (error) {
    if (/^404:.*unknown_action/s.test(String(error instanceof Error ? error.message : error))) {
      return
    }
    throw error
  }
  if (!done.ok) {
    throw new Error((done.failed ?? []).map(row => `${row.name}: ${row.error}`).join('\n') || 'Undo did not finish.')
  }
}
