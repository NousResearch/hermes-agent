// window.hermesDesktop.userDevice: the preload surface over hermes:user-device:*.
import type {
  DeviceAuthorizeRequestParams,
  DeviceAuthorizeResult,
  DeviceCancelRequestParams,
  DeviceCancelResult,
  DeviceExecRequestParams,
  DeviceExecResult,
  DeviceGrantScope,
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
  /** One agent's setting (each agent has its own; one nobody set is Ask every time). */
  setMode: (agent: UserDeviceAgent, mode: UserDeviceMode) => Promise<UserDeviceState>
  /** Judged for the agent the request came from. */
  authorize: (params: DeviceAuthorizeRequestParams, agent: UserDeviceAgent) => Promise<UserDeviceAuthorizeAnswer>
  /** After the consent card's Allow: main mints the grant. */
  grant: (
    agent: UserDeviceAgent,
    sessionId: string,
    scope: DeviceGrantScope
  ) => Promise<UserDeviceAnswer<DeviceAuthorizeResult>>
  exec: (params: DeviceExecRequestParams, agent: UserDeviceAgent) => Promise<UserDeviceAnswer<DeviceExecResult>>
  cancel: (params: DeviceCancelRequestParams) => Promise<UserDeviceAnswer<DeviceCancelResult>>
  release: (params: DeviceReleaseRequestParams) => Promise<UserDeviceAnswer<DeviceReleaseResult>>
  onChanged: (callback: (state: UserDeviceState) => void) => () => void
}
