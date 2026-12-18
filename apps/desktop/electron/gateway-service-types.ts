/** `hermes gateway service-status --json`: whether this machine starts its gateway at login.
 *  The one contract shared by the main process, the preload bridge and the renderer. */
export interface GatewayServiceStatus {
  available: boolean
  backend: 'launchd' | 'systemd' | 'windows' | null
  /** A login unit, plist or launcher exists (it may be disabled). */
  installed: boolean
  /** Login auto-start is actually on. Older CLIs omit it; Desktop then falls back to `installed`. */
  enabled: boolean
  choice: 'decline' | 'install' | null
  managed: boolean
  /** Why `available` is false: container, managed, termux, unsupported or alias_unavailable. */
  reason: string | null
}

/** `window.hermesDesktop.gatewayService`. Local only: the main process refuses remote, SSH and cloud windows. */
export interface GatewayServiceBridge {
  get: () => Promise<GatewayServiceStatus>
  set: (enabled: boolean) => Promise<GatewayServiceStatus>
  onChanged: (callback: (status: GatewayServiceStatus) => void) => () => void
}
