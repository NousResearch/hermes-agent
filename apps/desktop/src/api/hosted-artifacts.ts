import { hermesApi } from './client'

/** How far an artifact is shared, as the Artifacts service names it. */
export type HostedAudience = 'emails' | 'link' | 'private' | 'public' | 'team'

/** One hosted artifact the signed-in person can open: their own, or one shared with them. */
export interface HostedArtifact {
  id: string
  title: string
  head_version: number
  created_at: number
  updated_at: number
  audience: HostedAudience
  relation: 'owner' | 'reader'
  /** How many people an owner invited by email. */
  email_count?: number
  suspended?: boolean
  shared_by?: { display_name: string }
}

export interface HostedArtifactsAnswer {
  items: HostedArtifact[]
  /** When the Artifacts service last answered (ms). */
  checked_at: null | number
  portal_url: string
  /** The sign-in can open artifacts but not share or delete them: those happen in the Portal. */
  view_only: boolean
  /** Why asking the service failed: `offline` keeps the list, `refused` means access is gone. */
  problem: 'offline' | 'refused' | null
}

export interface HostedArtifactPass {
  token: string
  api_origin: string
  view_only: boolean
  expires_in: number
}

/** The gateway's kept list. `check` also asks the service when the last ask is a minute old; `force` asks now. */
export function getHostedArtifacts(
  connectionId: string,
  ask: 'check' | 'force' | 'kept'
): Promise<HostedArtifactsAnswer> {
  return hermesApi<HostedArtifactsAnswer>({
    connectionId,
    path: `/api/hosted-artifacts${ask === 'kept' ? '' : `?${ask}=true`}`
  })
}

/** The artifact's picture at this version as a data URL; null while it has none. */
export async function getHostedArtifactThumbnail(
  connectionId: string,
  id: string,
  version: number
): Promise<null | string> {
  const answer = await hermesApi<null | { data_url?: string }>({
    connectionId,
    path: `/api/hosted-artifacts/${encodeURIComponent(id)}/thumbnail?v=${version}`
  })

  return answer?.data_url ?? null
}

/** The five-minute pass the embedded viewer's requests are signed with. */
export function getHostedArtifactPass(connectionId: string): Promise<HostedArtifactPass> {
  return hermesApi<HostedArtifactPass>({ connectionId, method: 'POST', path: '/api/hosted-artifacts/pass' })
}

/** What the Portal has switched on for the account signed in on this gateway. */
export async function getAccountFeatures(connectionId: string): Promise<string[]> {
  const portal = await hermesApi<{ flags?: unknown }>({ connectionId, path: '/api/portal' })

  return Array.isArray(portal.flags) ? portal.flags.filter((flag): flag is string => typeof flag === 'string') : []
}
