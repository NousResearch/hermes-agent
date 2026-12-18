import { desktopFsGatewayApi, type DesktopFsSessionScope } from '@/lib/desktop-fs'

/** Audiences a publish host may enforce, in menu order (`agent/publish_host.py` AUDIENCES). */
export const PUBLICATION_AUDIENCES = ['only_me', 'named_people', 'organization', 'public'] as const

export type PublicationAudience = (typeof PUBLICATION_AUDIENCES)[number]

export interface PublishHostInfo {
  name: string
  display_name: string
  /** Only the audiences this host itself enforces. */
  audiences: PublicationAudience[]
  /** Where uploads go and what is uploaded, as the host declares it. */
  host: string
  uploads: string
}

export interface PublicationRecord {
  host: string
  host_display: string
  target_id: string
  url: string
  audience: PublicationAudience
  viewers: string[]
  revision: string
  deployed_hash: string
  state: 'absent' | 'live'
  last_error?: string
}

export interface PublicationView {
  hosts: PublishHostInfo[]
  upload: { path: string; files: number; bytes: number }
  record: PublicationRecord | null
  draft_hash: string
  /** The source changed since the live release: the link still serves the older version. */
  changed: boolean
}

export function loadPublication(filePath: string, scope?: DesktopFsSessionScope): Promise<PublicationView> {
  return desktopFsGatewayApi<PublicationView>('publication', filePath, scope)
}

export async function releasePublication(
  filePath: string,
  release: { audience: PublicationAudience; host: string; viewers: string[] },
  scope?: DesktopFsSessionScope
): Promise<PublicationRecord> {
  const result = await desktopFsGatewayApi<{ record: PublicationRecord }>(
    'publication/publish',
    filePath,
    scope,
    release,
    {
      timeoutMs: 660_000
    }
  )

  return result.record
}

export async function refreshPublication(filePath: string, scope?: DesktopFsSessionScope): Promise<PublicationRecord> {
  return (await desktopFsGatewayApi<{ record: PublicationRecord }>('publication/refresh', filePath, scope, {})).record
}

export async function withdrawPublication(filePath: string, scope?: DesktopFsSessionScope): Promise<PublicationRecord> {
  return (await desktopFsGatewayApi<{ record: PublicationRecord }>('publication/withdraw', filePath, scope, {})).record
}

/** Hosts that can serve `audience`; a host never appears for an audience it does not enforce. */
export function hostsFor(hosts: PublishHostInfo[], audience: PublicationAudience): PublishHostInfo[] {
  return hosts.filter(host => host.audiences.includes(audience))
}

/** Split a typed viewer list on commas, semicolons and whitespace. */
export function parseViewers(text: string): string[] {
  return text
    .split(/[\s,;]+/)
    .map(v => v.trim())
    .filter(Boolean)
}
