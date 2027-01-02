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

/** `toolkit`: Python, Node, uv, ripgrep, and where the app carries them so, Git and cua-driver. */
export type LightToolName = 'git' | 'toolkit'

export type LightToolsAction = 'state' | 'install' | 'cancel' | 'remove'

export interface LightToolsState {
  /** `none`: this computer already has them, or this build carries none. */
  status: 'none' | 'missing' | 'installing' | 'cancelled' | 'failed' | 'installed' | 'removing' | 'removeFailed'
  /** What is being installed or an install would add, else what is installed. */
  tools: LightToolName[]
  /** What the toolkit holds, by name. */
  programs: string[]
  /** What the app put on this computer and can remove. */
  installed: LightToolName[]
}

export interface UserDeviceBridge {
  tools?: (action: LightToolsAction) => Promise<LightToolsState>
  state: () => Promise<UserDeviceState>
  /** Light saves On only with the digest of the gateway the switch or card was shown for. */
  setMode: (agent: UserDeviceAgent, mode: UserDeviceMode, displayedTarget?: string) => Promise<UserDeviceState>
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
