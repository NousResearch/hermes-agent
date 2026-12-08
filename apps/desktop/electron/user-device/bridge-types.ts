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
  UserDeviceAnswer,
  UserDeviceAuthorizeAnswer,
  UserDeviceMode,
  UserDeviceState
} from '../../../shared/src/user-device'

export interface UserDeviceBridge {
  state: () => Promise<UserDeviceState>
  setMode: (mode: UserDeviceMode) => Promise<UserDeviceState>
  authorize: (params: DeviceAuthorizeRequestParams) => Promise<UserDeviceAuthorizeAnswer>
  /** After the consent card's Allow: main mints the grant. */
  grant: (sessionId: string, scope: DeviceGrantScope) => Promise<UserDeviceAnswer<DeviceAuthorizeResult>>
  exec: (params: DeviceExecRequestParams) => Promise<UserDeviceAnswer<DeviceExecResult>>
  cancel: (params: DeviceCancelRequestParams) => Promise<UserDeviceAnswer<DeviceCancelResult>>
  release: (params: DeviceReleaseRequestParams) => Promise<UserDeviceAnswer<DeviceReleaseResult>>
  onChanged: (callback: (state: UserDeviceState) => void) => () => void
}
