import { cloudMachineLink } from '../cloud-machines-types'
import { type ConnectionTargetFields, connectionTargetKey } from '../connection-target'

export const DEVICE_TARGET_CHANGED = 'The gateway connection changed. Refresh settings and try again.'
export const DEVICE_PORTAL_AGENT_CHANGED =
  'The Portal agent changed. Pick the agent again in Settings → Gateway before enabling device access.'

/**
 * Light: the saved gateway a connection was dialled for. One value, kept with the connection while it is reused:
 * its id alone may name another gateway by then, and the id may be missing where the route had none.
 */
export interface DialedGateway {
  connectionId: string
  /** `userDeviceTargetKey` hashed, as it was when dialled. */
  target: string
}

interface DeviceTargetFields extends ConnectionTargetFields {
  cloudAccountId?: string
  cloudMachineId?: string
  portalAgentId?: string
}

/** The same dial target and Cloud owner in the displayed row and main's private registry. */
export function userDeviceTargetKey(row: DeviceTargetFields): string {
  return JSON.stringify([connectionTargetKey(row), cloudMachineLink(row) ?? row.portalAgentId ?? null])
}
