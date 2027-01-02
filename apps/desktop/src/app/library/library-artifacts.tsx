import { useStore } from '@nanostores/react'
import { memo, useEffect, useMemo, useRef, useState } from 'react'

import { getHostedArtifactThumbnail, type HostedArtifact, type HostedAudience } from '@/api/hosted-artifacts'
import { ActionsMenu, type MenuKit, renderActionItem } from '@/components/ui/actions-menu'
import { Button } from '@/components/ui/button'
import { EmptyState } from '@/components/ui/empty-state'
import { PixelIcon } from '@/components/ui/pixel-icon'
import { useSeenOnce } from '@/hooks/use-seen-once'
import { openExternalLink } from '@/lib/external-link'
import { normalize } from '@/lib/text'
import { refreshAccountFeatures, useAccountFeature } from '@/store/account-features'
import { $activeConnectionId } from '@/store/connections'
import {
  $hostedArtifacts,
  artifactPortalUrl,
  type HostedArtifacts,
  NO_HOSTED_ARTIFACTS
} from '@/store/hosted-artifact-list'
import { askHostedArtifacts, HOSTED_ARTIFACTS_FEATURE, showWaitingHostedArtifacts } from '@/store/hosted-artifacts'
import { ownerKeyOf } from '@/store/library-items'

import {
  type ArtifactScope,
  type ArtifactSort,
  type LibraryArtifactsCopy,
  useLibraryArtifactsCopy
} from './library-artifacts-copy'
import { Choice } from './library-browse'
import { CardByline } from './library-collections'

export interface HostedArtifactsView extends HostedArtifacts {
  /** The account has hosted artifacts: without it nothing is asked, kept or shown. */
  enabled: boolean
  owner: string
  refresh: () => Promise<void>
  showWaiting: () => void
}

/** The signed-in person's hosted artifacts for the Library: what the gateway kept, at once, then the
 *  Artifacts service's answer when the page opens or the window comes back. */
export function useHostedArtifacts(): HostedArtifactsView {
  const owner = ownerKeyOf(useStore($activeConnectionId))
  const enabled = useAccountFeature(HOSTED_ARTIFACTS_FEATURE)
  const list = useStore($hostedArtifacts)[owner] ?? NO_HOSTED_ARTIFACTS

  // The account may have signed out, or lost or gained the feature, in another window: what it may see
  // is asked again whenever this window comes back.
  useEffect(() => {
    const ask = () => void refreshAccountFeatures(owner)

    ask()
    window.addEventListener('focus', ask)

    return () => window.removeEventListener('focus', ask)
  }, [owner])

  useEffect(() => {
    if (!enabled) {
      return
    }

    void askHostedArtifacts('open', owner)

    const onFocus = () => void askHostedArtifacts('back', owner)

    window.addEventListener('focus', onFocus)

    return () => window.removeEventListener('focus', onFocus)
  }, [enabled, owner])

  return useMemo(
    () => ({
      ...(enabled ? list : NO_HOSTED_ARTIFACTS),
      enabled,
      owner,
      refresh: () => refreshAccountFeatures(owner).then(() => askHostedArtifacts('refresh', owner)),
      showWaiting: () => showWaitingHostedArtifacts(owner)
    }),
    [enabled, list, owner]
  )
}

// ── Pictures ───────────────────────────────────────────────────────────────

/** One read per artifact version while that version is listed: a version's picture never changes. */
const pictures = new Map<string, Promise<null | string>>()

const pictureKey = (owner: string, id: string, version: number) => `${owner}\n${id}\n${version}`

// A picture is kept only for a version that is still listed and not suspended: nothing of an artifact
// the account lost, or of a page taken down, stays in this window.
$hostedArtifacts.listen(lists => {
  const listed = new Set(
    Object.entries(lists).flatMap(([owner, list]) =>
      [...list.items, ...(list.waiting?.items ?? [])]
        .filter(item => !item.suspended)
        .map(item => pictureKey(owner, item.id, item.head_version))
    )
  )

  for (const key of pictures.keys()) {
    if (!listed.has(key)) {
      pictures.delete(key)
    }
  }
})

function pictureOf(owner: string, id: string, version: number): Promise<null | string> {
  const key = pictureKey(owner, id, version)
  let picture = pictures.get(key)

  if (!picture) {
    picture = getHostedArtifactThumbnail(owner, id, version).catch(() => null)
    pictures.set(key, picture)
    // None yet, or the gateway could not be asked: the next visit asks again.
    void picture.then(found => found ?? pictures.delete(key))
  }

  return picture
}

const SEEN = { rootMargin: '160px', rootSelector: '.library-stage' }

/** A string hash (FNV-1a), so the same artifact always draws the same cover. */
function hashOf(text: string): number {
  let hash = 2166136261

  for (const char of text) {
    hash = Math.imul(hash ^ char.charCodeAt(0), 16777619)
  }

  return hash >>> 0
}

/** The artifact's cover: a drawn page, its lines set by the artifact's id and its title's first letters
 *  across the foot, with the picture of the real page over it once there is one. */
function ArtifactCover({ item, owner }: { item: HostedArtifact; owner: string }) {
  const ref = useRef<HTMLSpanElement>(null)
  const near = useSeenOnce(ref, true, SEEN)
  const [drawn, setDrawn] = useState<null | { of: string; url: string }>(null)
  const { head_version: version, id, suspended } = item
  // Only this version's picture, and none of a suspended artifact: an earlier read stays in state.
  const picture = !suspended && drawn?.of === pictureKey(owner, id, version) ? drawn.url : null

  useEffect(() => {
    if (!near || suspended) {
      return
    }

    let live = true

    void pictureOf(owner, id, version).then(
      found => live && setDrawn(found ? { of: pictureKey(owner, id, version), url: found } : null)
    )

    return () => {
      live = false
    }
  }, [id, near, owner, suspended, version])

  return (
    <span className="library-card-thumb library-artifact-cover" data-slot="library-thumb" ref={ref}>
      <span aria-hidden className="library-artifact-drawn" data-draw={hashOf(id) % 4}>
        <span className="library-artifact-lines">
          <i />
          <i />
          <i />
        </span>
        <span className="library-artifact-letters">
          {(item.title.match(/[\p{L}\p{N}]/gu) ?? ['?']).slice(0, 2).join('')}
        </span>
      </span>
      {picture && <img alt="" decoding="async" draggable={false} src={picture} />}
    </span>
  )
}

// ── Cards ──────────────────────────────────────────────────────────────────

const ACCESS_ICON: Record<HostedAudience, 'globe' | 'link' | 'lock' | 'mail' | 'users'> = {
  emails: 'mail',
  link: 'link',
  private: 'lock',
  public: 'globe',
  team: 'users'
}

/** Whose it is, in the few words a card has room for: the person who shared it with this one, else how
 *  far its owner shared it. `said` is the whole sentence, for a screen reader and the pointer. */
function artifactAccess(
  item: HostedArtifact,
  copy: LibraryArtifactsCopy
): { icon: (typeof ACCESS_ICON)[HostedAudience] | 'user'; said?: string; shown: string } {
  const sharer = item.shared_by?.display_name

  if (item.relation === 'reader' && sharer) {
    return { icon: 'user', said: copy.sharedBy(sharer), shown: sharer }
  }

  if (item.suspended) {
    return { icon: ACCESS_ICON[item.audience], shown: copy.suspended }
  }

  if (item.audience === 'link') {
    return { icon: 'link', said: copy.access.link, shown: copy.linkShort }
  }

  return {
    icon: ACCESS_ICON[item.audience],
    shown: item.audience === 'emails' ? copy.invited(item.email_count ?? 0) : copy.access[item.audience]
  }
}

interface ArtifactCardProps {
  item: HostedArtifact
  owner: string
  portalUrl: string
  onOpen: (item: HostedArtifact) => void
}

const ArtifactCard = memo(function ArtifactCard({ item, onOpen, owner, portalUrl }: ArtifactCardProps) {
  const copy = useLibraryArtifactsCopy()
  const inPortal = () => openExternalLink(artifactPortalUrl(portalUrl, item.id))
  const mine = item.relation === 'owner' && !item.suspended

  // Sharing and deleting belong to the person, in the Portal: the pass Hermes holds only views.
  const actions = (kit: MenuKit) => (
    <>
      {mine && renderActionItem(kit, { iconNode: <PixelIcon name="share" />, label: copy.share, onSelect: inPortal })}
      {renderActionItem(kit, {
        iconNode: <PixelIcon name="external-link" />,
        label: copy.openInPortal,
        onSelect: inPortal
      })}
      {mine &&
        renderActionItem(kit, {
          iconNode: <PixelIcon name="trash" />,
          label: copy.delete,
          onSelect: inPortal,
          variant: 'destructive'
        })}
    </>
  )

  const access = artifactAccess(item, copy)

  return (
    <div className="library-card-frame">
      <button className="library-card" data-library-id={item.id} onClick={() => onOpen(item)} type="button">
        <ArtifactCover item={item} owner={owner} />
        <span className="library-card-meta">
          <span className="library-card-name">{item.title}</span>
          <CardByline timestamp={item.updated_at}>
            <PixelIcon className="library-artifact-access" name={access.icon} />
            <span title={access.said}>
              {access.said && <span className="sr-only">{access.said}</span>}
              <span aria-hidden={access.said ? true : undefined}>{access.shown}</span>
            </span>
          </CardByline>
        </span>
      </button>
      <span className="library-keep-item">
        <ActionsMenu ariaLabel={copy.actions(item.title)} items={actions}>
          <Button aria-label={copy.actions(item.title)} size="icon-xs" type="button" variant="ghost">
            <PixelIcon name="more-horizontal" />
          </Button>
        </ActionsMenu>
      </span>
    </div>
  )
})

interface ArtifactCardsProps {
  items: readonly HostedArtifact[]
  owner: string
  portalUrl: string
  onOpen: (item: HostedArtifact) => void
}

export function ArtifactCards({ items, onOpen, owner, portalUrl }: ArtifactCardsProps) {
  return (
    <div className="library-grid">
      {items.map(item => (
        <ArtifactCard item={item} key={item.id} onOpen={onOpen} owner={owner} portalUrl={portalUrl} />
      ))}
    </div>
  )
}

/** The artifacts whose title, or whose sharer's name, holds the search. */
export function matchingArtifacts(items: readonly HostedArtifact[], query: string): HostedArtifact[] {
  return items.filter(
    item =>
      !query || normalize(item.title).includes(query) || normalize(item.shared_by?.display_name ?? '').includes(query)
  )
}

// ── The tab ────────────────────────────────────────────────────────────────

export interface ArtifactBrowse {
  access: '' | HostedAudience
  scope: ArtifactScope
  sort: ArtifactSort
}

export const initialArtifactBrowse: ArtifactBrowse = { access: '', scope: 'all', sort: 'updated' }

/** The choices a saved search kept, read back: a value this build does not know is its default. */
export function artifactBrowseOf(saved?: { access: string; scope: string; sort: string }): ArtifactBrowse {
  const known = <T extends string>(value: string | undefined, values: object, fallback: T) =>
    value !== undefined && Object.hasOwn(values, value) ? (value as T) : fallback

  return {
    access: known<ArtifactBrowse['access']>(saved?.access, ACCESS_ICON, ''),
    scope: known<ArtifactScope>(saved?.scope, IN_SCOPE, 'all'),
    sort: known<ArtifactSort>(saved?.sort, { created: 0, title: 0, updated: 0 }, 'updated')
  }
}

const IN_SCOPE: Record<ArtifactScope, (item: HostedArtifact) => boolean> = {
  all: () => true,
  mine: item => item.relation === 'owner',
  shared: item => item.relation === 'reader'
}

/** What whose, how widely shared and the order leave of `items`: the tab's cards, and its count. */
export function browseArtifacts(items: readonly HostedArtifact[], { access, scope, sort }: ArtifactBrowse): HostedArtifact[] {
  const shown = items.filter(item => IN_SCOPE[scope](item) && (!access || item.audience === access))

  if (sort === 'title') {
    const collator = new Intl.Collator(undefined, { numeric: true, sensitivity: 'base' })

    return shown.sort((left, right) => collator.compare(left.title, right.title))
  }

  return shown.sort((left, right) =>
    sort === 'created' ? right.created_at - left.created_at : right.updated_at - left.updated_at
  )
}

interface ArtifactsTabProps extends ArtifactCardsProps {
  browse: ArtifactBrowse
  onBrowse: (next: ArtifactBrowse) => void
}

/** The Artifacts tab: whose, how widely shared and in what order, then every card. `items` already
 *  holds only what the page's search and these choices leave (`browseArtifacts`). */
export function ArtifactsTab({ browse, items: shown, onBrowse, ...cards }: ArtifactsTabProps) {
  const copy = useLibraryArtifactsCopy()
  const access = new Map<string, string>([['', copy.anyAccess], ...Object.entries(copy.access)])

  return (
    <>
      <div className="flex shrink-0 flex-wrap items-center gap-2" data-slot="library-browse">
        <Choice
          label={copy.scopeLabel}
          onChange={scope => onBrowse({ ...browse, scope: scope as ArtifactScope })}
          options={new Map(Object.entries(copy.scope))}
          value={browse.scope}
        />
        <Choice
          label={copy.accessLabel}
          onChange={next => onBrowse({ ...browse, access: next as ArtifactBrowse['access'] })}
          options={access}
          value={browse.access}
        />
        <Choice
          label={copy.sort.updated}
          onChange={sort => onBrowse({ ...browse, sort: sort as ArtifactSort })}
          options={new Map(Object.entries(copy.sort))}
          value={browse.sort}
        />
      </div>
      {shown.length > 0 ? <ArtifactCards items={shown} {...cards} /> : <EmptyState title={copy.noMatches} />}
    </>
  )
}
