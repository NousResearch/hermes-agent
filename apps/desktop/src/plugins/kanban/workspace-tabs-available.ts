import { host } from '@hermes/plugin-sdk'

/** True when this desktop can open a closeable main-strip tab (same door as a
 *  chat). Older desktops keep the in-page chip strip. */
export function workspaceTabsAvailable(): boolean {
  return typeof host.openWorkspace === 'function'
}
