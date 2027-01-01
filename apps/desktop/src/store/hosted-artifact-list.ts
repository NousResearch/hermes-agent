/**
 * The hosted artifacts each signed-in account can open, as this window holds them, and what an address
 * means against that list. store/hosted-artifacts.ts fills it, and only for an account that has the
 * feature: a list that is held is the proof that its account may open artifacts.
 *
 * It imports no store above the preview tabs, which ask it whether an address is an artifact's.
 */
import { atom } from 'nanostores'

import type { HostedArtifact } from '@/api/hosted-artifacts'
import { hostHas } from '@/lib/host-capabilities'

import type { PreviewTarget } from './preview'
import { $connection } from './session'

export interface HostedArtifacts {
  items: HostedArtifact[]
  portalUrl: string
  viewOnly: boolean
  /** The gateway has answered in this window. */
  loaded: boolean
  refreshing: boolean
  /** The service could not be reached: what is listed is what was kept. */
  offline: boolean
  /** A newer list that adds artifacts, held back so nothing moves under the reader. */
  waiting: null | { added: number; items: HostedArtifact[] }
}

export const NO_HOSTED_ARTIFACTS: HostedArtifacts = {
  items: [],
  loaded: false,
  offline: false,
  portalUrl: '',
  refreshing: false,
  viewOnly: true,
  waiting: null
}

export const $hostedArtifacts = atom<Record<string, HostedArtifacts>>({})

const activeOwner = () => $connection.get()?.connectionId?.trim() || 'local'

/** The artifact's address in the Portal, where it is shared and deleted. */
export const artifactPortalUrl = (portalUrl: string, id: string) => `${portalUrl}/a/${id}?view=account`

/** Whether this host draws an artifact inside the app. A browser has no guest view: there an artifact
 *  opens in a tab of its own. */
export const drawsArtifactsInline = () =>
  hostHas('webviewPreview') && typeof window !== 'undefined' && Boolean(window.hermesDesktop?.signHostedArtifactViewer)

/** The hosted artifact `url` is the address of, for an account whose list is held: its id, the Portal
 *  it lives in and its title when the list names it. Null for any other address, and until the gateway
 *  has named the Portal. */
export function hostedArtifactAt(
  url: string,
  owner = activeOwner(),
  /** The lists to look in. A component passes the value it subscribed to, so it draws again as that changes. */
  lists = $hostedArtifacts.get()
): null | { id: string; portalUrl: string; title: string } {
  const { items, portalUrl, waiting } = lists[owner] ?? NO_HOSTED_ARTIFACTS
  const address = URL.parse(url)
  const id = /^\/a\/(art_[a-z0-9]+)$/.exec(address?.pathname ?? '')?.[1]

  if (!id || !portalUrl || address?.origin !== URL.parse(portalUrl)?.origin) {
    return null
  }

  return { id, portalUrl, title: [...(waiting?.items ?? []), ...items].find(item => item.id === id)?.title ?? '' }
}

/** The tab a hosted artifact opens in beside a chat, when `target` is the address of one and this host
 *  draws artifacts: whoever asked, it is not a page of the Browser but a `hosted` target, drawn in a
 *  view of its own that no page tool reaches. Never kept across a restart, so an account that lost the
 *  feature finds no tab of it. */
export function hostedArtifactTarget(target: PreviewTarget, owner = activeOwner()): null | PreviewTarget {
  const hosted = target.kind === 'url' && drawsArtifactsInline() ? hostedArtifactAt(target.url, owner) : null

  return (
    hosted && {
      kind: 'hosted',
      label: hosted.title,
      source: target.source,
      transient: true,
      url: `${hosted.portalUrl}/a/${hosted.id}`
    }
  )
}
