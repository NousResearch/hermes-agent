// window.hermesDesktop.userDevice: the preload surface over hermes:user-device:*.
import type {
  DeviceAuthorizeRequestParams,
  DeviceCancelRequestParams,
  DeviceCancelResult,
  DeviceExecRequestParams,
  DeviceExecResult,
  DeviceReleaseRequestParams,
  DeviceReleaseResult,
  UserDeviceAgent,
  UserDeviceAnswer,
  UserDeviceAuthorizeAnswer,
  UserDeviceMode,
  UserDeviceState
} from '../../../shared/src/user-device'

export type LightRipgrepAction = 'state' | 'install' | 'cancel' | 'remove'

export interface LightRipgrepState {
  version: string
  status:
    | 'missing'
    | 'installing'
    | 'cancelled'
    | 'installed'
    | 'failed'
    | 'invalid'
    | 'removeFailed'
    | 'removing'
    | 'unavailable'
}

export type LightToolName = 'git' | 'cua-driver'

export type LightToolsAction = LightRipgrepAction

export interface LightToolsState {
  /** `none`: this computer already has them, or Light has none for it. */
  status: 'none' | 'missing' | 'installing' | 'cancelled' | 'failed' | 'installed' | 'removing' | 'removeFailed'
  /** What is being installed or an install would add, else what is installed. */
  tools: LightToolName[]
  /** What Light put on this computer and can remove. */
  installed: LightToolName[]
  /** Still to download for `tools`. */
  megabytes: number
  percent?: number
}

export interface UserDeviceBridge {
  tools?: (action: LightToolsAction) => Promise<LightToolsState>
  ripgrep?: (action: LightRipgrepAction) => Promise<LightRipgrepState>
  state: () => Promise<UserDeviceState>
  /** Light opt-in requires the digest of the gateway shown alongside the switch. */
  setMode: (agent: UserDeviceAgent, mode: UserDeviceMode, displayedTarget?: string) => Promise<UserDeviceState>
  /** Desktop: whether remote agents the user has not answered for may ask to use this computer. */
  setMayAsk: (mayAsk: boolean) => Promise<UserDeviceState>
  /** The agent was deleted (its setting goes) or renamed to *renamedTo* (its setting follows it). */
  forgetAgent: (agent: UserDeviceAgent, renamedTo?: string) => Promise<UserDeviceState>
  /**
   * Judged for the agent the backend named on the request (`params.profile`), on *agent*'s connection.
   * *consented*: the user just allowed it on the first-use card (an agent not asked yet is denied without).
   */
  authorize: (
    params: DeviceAuthorizeRequestParams,
    agent: UserDeviceAgent,
    consented?: boolean
  ) => Promise<UserDeviceAuthorizeAnswer>
  exec: (params: DeviceExecRequestParams, agent: UserDeviceAgent) => Promise<UserDeviceAnswer<DeviceExecResult>>
  cancel: (params: DeviceCancelRequestParams, agent: UserDeviceAgent) => Promise<UserDeviceAnswer<DeviceCancelResult>>
  release: (
    params: DeviceReleaseRequestParams,
    agent: UserDeviceAgent
  ) => Promise<UserDeviceAnswer<DeviceReleaseResult>>
  onChanged: (callback: (state: UserDeviceState) => void) => () => void
}
