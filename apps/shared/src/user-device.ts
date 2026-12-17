// The Desktop's "Execution on this computer" bridge: what Electron main and the
// renderer exchange over IPC. The wire to the backend is the generated
// `device.*` server requests; this file only adds the in-app shapes around them.
import type {
  DeviceAuthorizeRequestParams,
  DeviceAuthorizeResult,
  DeviceCancelRequestParams,
  DeviceCancelResult,
  DeviceExecRequestParams,
  DeviceExecResult,
  DeviceReleaseRequestParams,
  DeviceReleaseResult,
  UserDeviceDescriptor,
  UserDeviceOff
} from './gateway-contract.generated.js'

export type {
  DeviceAuthorizeRequestParams,
  DeviceAuthorizeResult,
  DeviceCancelRequestParams,
  DeviceCancelResult,
  DeviceExecRequestParams,
  DeviceExecResult,
  DeviceReleaseRequestParams,
  DeviceReleaseResult,
  UserDeviceDescriptor,
  UserDeviceOff
}

/** On still goes through the agent's own command approvals. */
export type UserDeviceMode = 'off' | 'on'

/** Off identifies the device and connection without disclosing host facts. */
export type UserDeviceDeclaration = UserDeviceDescriptor | UserDeviceOff

export const USER_DEVICE_MODES: readonly UserDeviceMode[] = ['on', 'off']

/**
 * The agent a setting is for: its machine (connection registry id, `local` for this one) and profile.
 * `profile: null` is a request whose backend did not say which agent's chat it is (a backend older than
 * per-agent settings): it is judged by that machine's strictest setting, never by the agent on screen.
 */
export interface UserDeviceAgent {
  connectionId?: null | string
  profile?: null | string
}

const agentMachine = (agent: UserDeviceAgent) => agent.connectionId || 'local'
const agentProfile = (agent: UserDeviceAgent) => (agent.profile === null ? null : agent.profile || 'default')

/** The key an agent's setting is saved under (one spelling for `null`/`local`, `''`/`default`). */
export const userDeviceAgentKey = (agent: UserDeviceAgent): string =>
  JSON.stringify([agentMachine(agent), agentProfile(agent)])

/** The agent a `device.*` request is from: the connection it arrived on, the profile its backend named. */
export const requestUserDeviceAgent = (connectionId: null | string | undefined, params: unknown): UserDeviceAgent => {
  const profile = params && typeof params === 'object' ? (params as { profile?: unknown }).profile : undefined

  return {
    connectionId: connectionId ?? null,
    profile: typeof profile === 'string' && profile ? profile : null
  }
}

export const isUserDeviceMode = (value: unknown): value is UserDeviceMode =>
  typeof value === 'string' && (USER_DEVICE_MODES as readonly string[]).includes(value)

/** JSON-RPC error codes the device.* requests answer with (tui_gateway/contracts/server_requests.py). */
export const DEVICE_REFUSED = 4403
export const DEVICE_NOT_THIS = 4404
export const DEVICE_CANNOT_RUN = 4500

export type DeviceGrantScope = 'once' | 'session'

/** A main-process answer: the result, or the JSON-RPC error the renderer relays. */
export type UserDeviceAnswer<T> = { ok: false; code: number; message: string } | { ok: true; result: T }

export type UserDeviceAuthorizeAnswer = UserDeviceAnswer<DeviceAuthorizeResult>

export interface UserDevicePolicy {
  /** Agents whose setting is not the default, by `userDeviceAgentKey`. */
  agents: Record<string, UserDeviceMode>
  defaultMode: UserDeviceMode
}

export interface UserDeviceState extends UserDevicePolicy {
  descriptor: Omit<UserDeviceDescriptor, 'mode' | 'off_profiles' | 'on_profiles' | 'connection_id'>
}

export function agentUserDeviceMode(state: UserDevicePolicy, agent: UserDeviceAgent): UserDeviceMode {
  if (state.defaultMode !== 'on') {
    return agent.profile && agentMachine(agent) !== 'local' && state.agents[userDeviceAgentKey(agent)] === 'on'
      ? 'on'
      : 'off'
  }

  if (agentProfile(agent) !== null) {
    return state.agents[userDeviceAgentKey(agent)] ?? 'on'
  }

  // Owner unknown: Off when any agent on that machine is Off (its strictest setting), else On.
  const machine = agentMachine(agent)

  const anyOff = Object.entries(state.agents).some(
    ([key, mode]) => mode === 'off' && (JSON.parse(key) as [string, string])[0] === machine
  )

  return anyOff ? 'off' : 'on'
}

/** The agent saved under *key* (a `userDeviceAgentKey`) is on the machine *connectionId*. */
export const isUserDeviceMachineKey = (key: string, connectionId: string): boolean =>
  (JSON.parse(key) as [string])[0] === agentMachine({ connectionId })

/** *agents* without every agent of the machine *connectionId* (a removed or re-pointed connection). */
export function withoutUserDeviceMachine(
  agents: Record<string, UserDeviceMode>,
  connectionId: string
): Record<string, UserDeviceMode> {
  return Object.fromEntries(Object.entries(agents).filter(([key]) => !isUserDeviceMachineKey(key, connectionId)))
}

/** *agents* with *agent* set to *mode* (an agent back on the default is dropped). */
export function withAgentUserDeviceMode(
  agents: Record<string, UserDeviceMode>,
  agent: UserDeviceAgent,
  mode: UserDeviceMode,
  defaultMode: UserDeviceMode
): Record<string, UserDeviceMode> {
  const key = userDeviceAgentKey(agent)
  const { [key]: _previous, ...others } = agents

  return mode === defaultMode ? others : { ...others, [key]: mode }
}

/** A shared socket can serve profiles we have never seen. Only an explicit allowlist works for Lite. */
export function userDeviceDeclaration(state: UserDeviceState, connectionId: null | string): UserDeviceDeclaration {
  const machine = agentMachine({ connectionId })

  const override = state.defaultMode === 'on' ? 'off' : 'on'
  const profiles = Object.entries(state.agents)
    .flatMap(([key, mode]) => {
      const [owner, profile] = JSON.parse(key) as [string, string]

      return owner === machine && mode === override ? [profile] : []
    })
    .sort()

  if (state.defaultMode === 'on') {
    return { ...state.descriptor, connection_id: machine, mode: 'always', off_profiles: profiles }
  }

  return profiles.length && machine !== 'local'
    ? { ...state.descriptor, connection_id: machine, mode: 'always', on_profiles: profiles }
    : { connection_id: machine, device_id: state.descriptor.device_id, mode: 'off' }
}
