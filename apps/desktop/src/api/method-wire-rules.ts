// Per-method rules for the gateway wire: which calls need an attached socket, and which params a legacy peer refuses.

import {
  type GatewayCapabilitiesResult,
  jsonRpcErrorReason,
  JsonRpcGatewayError,
  type ProfilesListResult
} from '@hermes/shared'

import type { HermesConnection } from '@/global'

/** The gateway refused the request's shape before running it: 4000 on the legacy door, `invalid_params` on the owner's. */
export const refusesParams = (error: unknown): boolean =>
  (error instanceof JsonRpcGatewayError && error.code === 4000) || jsonRpcErrorReason(error) === 'invalid_params'

// Methods the owner admits only on a socket subscribed to the session (it refuses the rest with
// permission_denied): resume the session on THIS socket first. The attach verbs, /btw, /bg and
// preview.restart gate on the same subscription as prompt.submit (gateway/session_ancillary.py,
// session_images.py, session_tui_side.py).
export const ATTACH_REQUIRED = new Set([
  'prompt.submit',
  'approval.respond',
  'clarify.respond',
  'clarify.lock',
  'session.interrupt',
  'session.redirect',
  'session.steer',
  'prompt.cancel',
  'session.rewind',
  'prompt.steer_queued',
  'prompt.replace_queued',
  'prompt.send_queued_next',
  'prompt.resume_queue',
  'file.attach',
  'image.attach_bytes',
  'prompt.btw',
  'prompt.background',
  'preview.restart'
])

// A branch is a CAS mutation on the PARENT: an un-attached parent (right-click on a sidebar row
// that was never opened) has no cached revision, so attach it first to learn one. Move to project
// (`session_key`) is the same CAS mutation on a sidebar row.
export const PARENT_ATTACH_REQUIRED = new Set([
  'session.branch',
  'session.branch_stored',
  'session.branch_whole',
  'session.workspace.move'
])

// About the socket or the whole machine, never one agent: sent as the caller wrote them.
const UNSCOPED = new Set(['gateway.capabilities', 'machine.facts', 'ping', 'runtime.describe'])

/** Whether a request naming no chat may name the agent its socket was dialed for. */
export const mayNameDialedProfile = (method: string): boolean =>
  !method.startsWith('client.') && !UNSCOPED.has(method) && !NAMES_ITS_AGENT.has(method)

// Hands one agent's own files to someone else: unnamed on a shared gateway, it would send the launch profile's.
const NAMES_ITS_AGENT = new Set(['diagnostics.share_nous'])

/** Whether the method must be sent through `nameItsAgent`. */
export const mustNameItsAgent = (method: string): boolean => NAMES_ITS_AGENT.has(method)

type AgentTarget = Pick<
  HermesConnection,
  'launcher' | 'profile' | 'remoteKind' | 'remoteProfile' | 'sharedPrimary' | 'sharedRemote' | 'source'
>

type Ask = <R>(method: string, params: Record<string, unknown>) => Promise<R>

/** The agent a socket was dialed for, by the name its gateway knows; undefined when the socket has only one. */
async function agentOfSocket(target: AgentTarget, ask: Ask): Promise<string | undefined> {
  const label = target.profile?.trim()

  // One profile's own URL or cloud gateway (`isUrlOverrideBackend` in electron/connection-config.ts). It may serve
  // several agents, and its socket selects none of them.
  if (target.source === 'profile' && target.remoteKind !== 'ssh' && !target.launcher) {
    if (target.remoteProfile) {
      return target.remoteProfile
    }

    const { profiles = [] } = await ask<ProfilesListResult>('profiles.list', { include_sessions: false })

    if (profiles.length === 1) {
      return undefined
    }

    if (!profiles.some(row => row.name === label)) {
      throw new Error(`That machine has several agents and none is named "${label ?? ''}", so nothing was sent.`)
    }

    return label
  }

  return target.sharedPrimary || target.sharedRemote ? label : undefined
}

/** The params of a method that must name its agent (see NAMES_ITS_AGENT). A gateway from before
 *  `diagnostics_profile` may ignore the name and answer for its launch profile, so it is asked first: a named agent's
 *  request fails there, while `default` goes out unnamed, as it always did. */
export async function nameItsAgent(
  params: Record<string, unknown>,
  target: AgentTarget | null,
  ask: Ask
): Promise<Record<string, unknown>> {
  const { profile: asked, ...unnamed } = params
  const profile = asked ?? (target && (await agentOfSocket(target, ask)))

  if (!profile) {
    return unnamed
  }

  const can = await ask<GatewayCapabilitiesResult>('gateway.capabilities', {}).catch((error: unknown) => {
    if (error instanceof JsonRpcGatewayError && error.code === -32601) {
      return null
    }

    throw error
  })

  if (can?.diagnostics_profile === true) {
    return { ...unnamed, profile }
  }

  if (profile !== 'default') {
    throw new Error('Hermes on that machine is too old to send the logs of one agent. Update it, then try again.')
  }

  return unnamed
}

// Canonical-only keys. The legacy `hermes serve` contract refuses an unknown key as version skew
// (4000), so they are stripped on a non-canonical dial. `prompt.submit` keeps its `submission_id`
// on purpose: the submit path retries identityless on that exact refusal and records the send as
// legacy-attempted, which a silent strip here would hide. `attachments` is stripped on legacy
// `prompt.submit`: legacy `image.attach_bytes` queues images onto the session directly, while
// legacy `PromptSubmitParams` rejects `attachments` with 4000. A message-level `session.branch`
// keeps its legacy `count` prefix; only the canonical row boundary is dropped.
const LEGACY_STRIP: Record<string, string[]> = {
  'session.create': ['request_id'],
  'session.branch_stored': ['request_id'],
  'session.branch': ['through_message_id'],
  'prompt.submit': ['attachments'],
  // A Stop's queue hold and execution fence are canonical-only params; a legacy peer rejects them.
  'session.interrupt': ['hold_queue', 'execution_generation']
}

export function legacyParams(method: string, params: Record<string, unknown>): Record<string, unknown> {
  const strip = LEGACY_STRIP[method]

  if (!strip || !strip.some(key => key in params)) {
    return params
  }

  return Object.fromEntries(Object.entries(params).filter(([key]) => !strip.includes(key)))
}
