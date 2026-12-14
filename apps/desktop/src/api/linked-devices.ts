import { hermesApiAs } from './client'

export interface DeviceScope {
  connectionId: string | null
  profile: string
}

export interface DeviceOffer {
  name: string
  peer: string
  project: string
  root: string
  url: string
  terminal: boolean
}

export interface DeviceGrant extends DeviceOffer {
  code: string
  expires: number
  linked: boolean
}

export interface DeviceState {
  devices: DeviceGrant[]
  blocked: boolean
  suggestion?: Pick<DeviceOffer, 'root' | 'project'> | null
}

export interface DeviceProject {
  project: string
  root: string
  revision: string
}

export interface DeviceRequest extends DeviceProject {
  id: string
  direction: 'incoming' | 'outgoing'
  status: 'pending' | 'linked' | 'denied' | 'expired'
  peer: string
  terminal: boolean
  connectionId: string
  expires: number
}

export interface MachineState extends DeviceState {
  machine: string
  balance: boolean
  connections: { id: string; name: string }[]
  projects: DeviceProject[]
  requests: DeviceRequest[]
}

export type RequestAction =
  | { action: 'request'; body: { connectionId: string; root: string; terminal: boolean } }
  | { action: 'approve'; body: { id: string; root: string; terminal: boolean } }
  | { action: 'dismiss'; body: { id: string } }
  | { action: 'balance'; body: { enabled: boolean } }

export type LinkStatus = 'offline' | 'incompatible' | 'busy' | 'ready'
export type DeviceAction =
  | { action: 'offer'; body: DeviceOffer & { invitation?: string } }
  | { action: 'link'; body: { code: string; other: string } }
  | { action: 'remove' | 'check'; body: { code: string } }

const path = '/api/delegation/devices'

// Public labels only, from the recipient's perspective. The owner endpoint validates the key and transcript.
export function readInvitation(code: string) {
  const [version, peer, name, project, access, expires, key, extra] = code.split('.')

  if (
    version !== 'H1' ||
    extra !== undefined ||
    ![peer, name, project].every(label => label && /^[a-z][a-z0-9-]{0,47}$/.test(label)) ||
    name === peer ||
    !/^[01]$/.test(access) ||
    !/^\d{10}$/.test(expires) ||
    !/^[a-zA-Z0-9_-]{43}$/.test(key)
  ) {
    return null
  }

  return { name, peer, project, terminal: access === '1', expires: Number(expires) }
}

export function listDevices(scope: DeviceScope) {
  return hermesApiAs<MachineState>(scope, { path })
}

export async function deviceHostname(scope: DeviceScope) {
  const stats = await hermesApiAs<{ hostname: string }>(scope, { path: '/api/system/stats' })

  return stats.hostname.split('.')[0]
}

interface DeviceReplies {
  offer: { code: string }
  link: { linked: true }
  remove: { removed: true }
  check: { status: LinkStatus }
  request: { id: string }
  approve: { status: 'linked' }
  refresh: { status: LinkStatus | 'pending' | 'denied' | 'expired' }
  dismiss: { removed: true; offline?: boolean }
  balance: { balance: boolean }
}

export function updateDevice<T extends DeviceAction | RequestAction | { action: 'refresh'; body: { id: string } }>(
  scope: DeviceScope,
  { action, body }: T
) {
  return hermesApiAs<DeviceReplies[T['action']]>(scope, { path: `${path}/${action}`, method: 'POST', body })
}
