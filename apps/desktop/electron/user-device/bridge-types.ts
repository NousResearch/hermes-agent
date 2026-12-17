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

export interface UserDeviceBridge {
  state: () => Promise<UserDeviceState>
  /** One agent's setting (each agent has its own; one nobody set is On). */
  setMode: (agent: UserDeviceAgent, mode: UserDeviceMode) => Promise<UserDeviceState>
  /** The agent was deleted (its setting goes) or renamed to *renamedTo* (its setting follows it). */
  forgetAgent: (agent: UserDeviceAgent, renamedTo?: string) => Promise<UserDeviceState>
  /** Judged for the agent the backend named on the request (`params.profile`), on *agent*'s connection. */
  authorize: (params: DeviceAuthorizeRequestParams, agent: UserDeviceAgent) => Promise<UserDeviceAuthorizeAnswer>
  exec: (params: DeviceExecRequestParams, agent: UserDeviceAgent) => Promise<UserDeviceAnswer<DeviceExecResult>>
  cancel: (params: DeviceCancelRequestParams, agent: UserDeviceAgent) => Promise<UserDeviceAnswer<DeviceCancelResult>>
  release: (
    params: DeviceReleaseRequestParams,
    agent: UserDeviceAgent
  ) => Promise<UserDeviceAnswer<DeviceReleaseResult>>
  onChanged: (callback: (state: UserDeviceState) => void) => () => void
}
