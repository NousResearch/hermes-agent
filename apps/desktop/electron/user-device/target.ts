import { cloudMachineLink } from '../cloud-machines-types'
import { type ConnectionTargetFields, connectionTargetKey } from '../connection-target'

export const DEVICE_TARGET_CHANGED = 'The gateway connection changed. Refresh settings and try again.'

interface DeviceTargetFields extends ConnectionTargetFields {
  cloudAccountId?: string
  cloudMachineId?: string
  portalAgentId?: string
}

/** The same dial target and Cloud owner in the displayed row and main's private registry. */
export function userDeviceTargetKey(row: DeviceTargetFields): string {
  return JSON.stringify([connectionTargetKey(row), cloudMachineLink(row) ?? row.portalAgentId ?? null])
}
