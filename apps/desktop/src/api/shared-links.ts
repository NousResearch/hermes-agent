import { hermesApi, profileScoped } from './client'

// Shared links: chats this agent published with a sharing plugin (Session Share's secret gists).
// The backend owns every record and every provider call; these helpers only name the items.

export interface SharedLink {
  provider: string
  provider_title: string
  remote_id: string
  url: string
  /** Who can open it: `anyone_with_link` for a secret gist. */
  audience: string
  created: null | string
  status: 'revoked' | 'shared'
  revoked: null | string
  sessions: number
  files: number
  shared_from: string
  /** Last check with the provider: `live` opens, `gone` no longer opens; null when never checked. */
  verified_status: 'gone' | 'live' | null
  verified_at: null | string
  /** Why the last revoke or check failed; cleared by the next success. */
  last_error: null | string
}

export interface SharedLinksInventory {
  links: SharedLink[]
  providers: { id: string; installed: boolean; title: string }[]
  recipient_copies_note: string
}

export interface SharedLinkRef {
  provider: string
  remote_id: string
}

export interface SharedLinkResult extends SharedLinkRef {
  error?: string
  ok: boolean
}

export function sharedLinkKey(link: SharedLinkRef): string {
  return `${link.provider}\u0000${link.remote_id}`
}

export function listSharedLinks(): Promise<SharedLinksInventory> {
  return hermesApi<SharedLinksInventory>({ ...profileScoped(), path: '/api/shared-links' })
}

function act(action: 'forget' | 'revoke' | 'verify', items: SharedLinkRef[]) {
  return hermesApi<{ results: SharedLinkResult[] }>({
    ...profileScoped(),
    body: { items: items.map(({ provider, remote_id }) => ({ provider, remote_id })) },
    method: 'POST',
    path: `/api/shared-links/${action}`
  })
}

export const revokeSharedLinks = (items: SharedLinkRef[]) => act('revoke', items)
export const verifySharedLinks = (items: SharedLinkRef[]) => act('verify', items)
export const forgetSharedLinks = (items: SharedLinkRef[]) => act('forget', items)
