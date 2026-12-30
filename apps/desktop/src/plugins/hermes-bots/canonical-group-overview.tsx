import * as sdk from '@hermes/plugin-sdk'
import {
  $artifactRegistry,
  AgentOrb,
  artifactPreviewTarget,
  type ArtifactRecord,
  atom,
  host,
  openExternalLink,
  openPreview,
  OVERVIEW_STATUS_LABELS,
  type OverviewStatus,
  PixelIcon,
  type PixelIconName,
  Tip,
  useChatItemsCopy,
  useValue
} from '@hermes/plugin-sdk'
import { useMemo, useState } from 'react'

import { downloadCanonicalAttachment } from './canonical-attachment-download'
import { type CanonicalDriverStatus, canonicalMemberName } from './canonical-group-activity'
import { canonicalApprovalPreview } from './canonical-group-approval'
import { fetchCanonicalGroupAttachment } from './canonical-group-attachments'
import { type GroupMethods, offersGroupMethod } from './canonical-group-capabilities'
import type { CanonicalGroupEvent } from './canonical-group-history'
import { type CanonicalGroupLabels, useCanonicalGroupLabels } from './canonical-group-labels'
import { isWholeLog } from './canonical-group-log'
import { peerMemberStates } from './canonical-group-peers'
import type {
  CanonicalGroupBinding,
  CanonicalPendingAction,
  CanonicalRoom,
  CanonicalRoomContext,
  CanonicalRoomMember
} from './canonical-groups'
import { $lastRoster } from './data'
import { peerMemberRow } from './group-room-avatar'
import type { MemberStatus } from './group-room-status'
import { fill } from './group-room-ui'
import { resolveBotConnectionRoute } from './routing'

export interface ActiveGroupOverview {
  /** Stable room identity key (`canonical:<connection>:<profile>:<roomId>`). */
  key: string
  /** Main-tab workspace pane id when mounted as a main tab, omitted for in-panel fallback. */
  paneId?: string
  workspace?: sdk.OverviewContribution['workspace']
  binding: CanonicalGroupBinding
  room: CanonicalRoom
  context?: CanonicalRoomContext | null
  driver?: CanonicalDriverStatus<CanonicalPendingAction> & { routing_modes?: string[] }
  events: CanonicalGroupEvent[]
  statuses: Map<string, MemberStatus>
  working: boolean
  busy: boolean
  methods: GroupMethods
  /** Opens the Manage members dialog (undefined when the runtime does not support editing members). */
  onManageMembers?: (trigger: HTMLElement) => void
  /** Opens Group chat settings (purpose, shared notes, lead routing). */
  onOpenSettings?: () => void
  /** Refreshes room state after a mutation. */
  onSaved: () => Promise<void>
  /** Scrolls to and focuses a pending approval/retry/discard card in the group transcript. */
  onReviewAction?: (action: CanonicalPendingAction) => void
}

/** Live group chats currently visible in this window, keyed by `ActiveGroupOverview.key`. */
export const $groupOverviews = atom<Record<string, ActiveGroupOverview>>({})

export function publishGroupOverview(entry: ActiveGroupOverview): void {
  $groupOverviews.set({ ...$groupOverviews.get(), [entry.key]: entry })

  if ('publishOverviewContribution' in sdk && typeof sdk.publishOverviewContribution === 'function') {
    sdk.publishOverviewContribution({
      key: entry.key,
      paneId: entry.paneId,
      workspace: entry.workspace,
      render: () => <CanonicalGroupOverview group={entry} />
    })
  }
}

export function unpublishGroupOverview(key: string): void {
  const current = $groupOverviews.get()

  if (key in current) {
    const next = { ...current }
    delete next[key]
    $groupOverviews.set(next)
  }

  if ('unpublishOverviewContribution' in sdk && typeof sdk.unpublishOverviewContribution === 'function') {
    sdk.unpublishOverviewContribution(key)
  }
}

const ARTIFACT_ICONS: Record<ArtifactRecord['kind'], PixelIconName> = {
  code: 'code',
  html: 'app-windows',
  svg: 'image'
}

const URL_PATTERN = /https?:\/\/[^\s<>()[\]"']+/g
const EMPTY_MEMBERS: CanonicalRoomMember[] = []

function capitalize(text: string): string {
  return text ? `${text.charAt(0).toUpperCase()}${text.slice(1)}` : text
}

interface MemberOrbProps {
  className: string
  connectionId: string
  member: CanonicalRoomMember
  size: number
}

/** A member's orb. A member on another machine reads only that machine's appearance record: without a
 *  connection the lookup falls back to the local agent of the same name, usually both `default`. */
function MemberOrb({ className, connectionId, member, size }: MemberOrbProps) {
  const roster = useValue($lastRoster)
  const target = member.target

  if (target?.kind !== 'peer') {
    return (
      <AgentOrb
        className={className}
        connectionId={connectionId}
        profile={member.profile || member.handle || member.member_id}
        size={size}
      />
    )
  }

  const route = resolveBotConnectionRoute(peerMemberRow(member, roster)).route
  const targetProfile = typeof target.profile === 'string' ? target.profile : ''

  return (
    <AgentOrb
      className={className}
      // An unlisted machine has no stored record, so its installation id resolves to the generated artwork.
      connectionId={route?.connectionId ?? String(target.installation_id || 'peer')}
      profile={route?.profile ?? (targetProfile || member.profile || member.handle || member.member_id)}
      size={size}
    />
  )
}

function fileMeta(kind: string, name: string): string {
  const extension = /\.([a-z0-9]{1,5})$/i.exec(name)?.[1]

  return (extension ?? kind).toUpperCase()
}

function linkLabel(href: string): string {
  try {
    const url = new URL(href)
    const path = url.pathname && url.pathname !== '/' ? url.pathname.replace(/\/$/, '') : ''

    return path ? `${url.hostname}${path}` : url.hostname
  } catch {
    return href
  }
}

export interface GroupOverviewStatusLine {
  dot: OverviewStatus
  text: string
}

/** The Overview hero status line for a group chat: names who's working or offline/waiting when
 *  non-idle, and reads `Ready` when everyone is idle. */
export function resolveGroupOverviewStatus(
  group: ActiveGroupOverview,
  labels: CanonicalGroupLabels
): GroupOverviewStatusLine {
  if (!group.driver) {
    return { dot: 'offline', text: OVERVIEW_STATUS_LABELS.offline }
  }

  if (group.driver.pending_actions?.length) {
    return { dot: 'needs-you', text: OVERVIEW_STATUS_LABELS['needs-you'] }
  }

  const members = group.room.members ?? EMPTY_MEMBERS
  const workingMembers = members.filter(member => group.statuses.get(member.member_id)?.kind === 'working')

  if (workingMembers.length === 1) {
    return { dot: 'working', text: `${canonicalMemberName(workingMembers[0])} ${labels.statusWorking}` }
  }

  if (workingMembers.length > 1) {
    return {
      dot: 'working',
      text: `${canonicalMemberName(workingMembers[0])} +${workingMembers.length - 1} ${labels.statusWorking}`
    }
  }

  if (group.working) {
    return { dot: 'working', text: OVERVIEW_STATUS_LABELS.working }
  }

  const queued = members.find(member => group.statuses.get(member.member_id)?.kind === 'queued')

  if (queued) {
    return { dot: 'working', text: `${canonicalMemberName(queued)} ${labels.memberQueued}` }
  }

  const peerStates = peerMemberStates(members, group.driver.peer_routes)
  const rejoin = peerStates.find(entry => entry.status === 'needs_reauthorization')

  if (rejoin) {
    return { dot: 'needs-you', text: `${canonicalMemberName(rejoin.member)} ${labels.peerRejoinBadge}` }
  }

  const attention = peerStates.find(entry => entry.status === 'needs_attention')

  if (attention) {
    return { dot: 'needs-you', text: `${canonicalMemberName(attention.member)} ${labels.peerAttentionBadge}` }
  }

  const missing = peerStates.find(entry => entry.status === 'missing')

  if (missing) {
    return { dot: 'needs-you', text: `${canonicalMemberName(missing.member)} ${labels.peerNotJoinedBadge}` }
  }

  const offlinePeer = peerStates.find(entry => entry.status === 'unavailable' || entry.status === 'offline')

  if (offlinePeer) {
    return { dot: 'offline', text: `${canonicalMemberName(offlinePeer.member)} ${labels.peerOfflineBadge}` }
  }

  const unavailable = members.find(member => group.statuses.get(member.member_id)?.kind === 'unavailable')

  if (unavailable) {
    return { dot: 'offline', text: `${canonicalMemberName(unavailable)} ${labels.peerOfflineBadge}` }
  }

  // How the last turns ended is still loading: one of them may have found its agent offline.
  if (members.some(member => group.statuses.get(member.member_id)?.kind === 'unknown')) {
    return { dot: 'offline', text: '…' }
  }

  return { dot: 'ready', text: OVERVIEW_STATUS_LABELS.ready }
}

type MemberMetaTone = 'attention' | 'error' | 'idle' | 'offline' | 'working'

function resolveMemberRowMeta(
  status: MemberStatus,
  peerStatus: string | undefined,
  labels: CanonicalGroupLabels
): { label: string; tone: MemberMetaTone } {
  if (peerStatus === 'needs_reauthorization') {
    return { label: capitalize(labels.peerRejoinBadge), tone: 'attention' }
  }

  if (peerStatus === 'needs_attention') {
    return { label: capitalize(labels.peerAttentionBadge), tone: 'attention' }
  }

  if (peerStatus === 'missing') {
    return { label: capitalize(labels.peerNotJoinedBadge), tone: 'attention' }
  }

  if (peerStatus === 'unavailable' || peerStatus === 'offline' || status.kind === 'unavailable') {
    return { label: capitalize(labels.peerOfflineBadge), tone: 'offline' }
  }

  if (status.kind === 'working') {
    return { label: labels.rowWorking, tone: 'working' }
  }

  if (status.kind === 'queued') {
    return { label: capitalize(labels.memberQueued), tone: 'working' }
  }

  if (status.kind === 'failed') {
    return { label: capitalize(labels.statusFailed), tone: 'error' }
  }

  return { label: status.kind === 'unknown' ? '…' : capitalize(labels.statusIdle), tone: 'idle' }
}

function pendingActionLabel(
  action: CanonicalPendingAction,
  memberById: ReadonlyMap<string, CanonicalRoomMember>,
  labels: CanonicalGroupLabels
): string {
  const member = memberById.get(action.member_id)
  const name = member ? canonicalMemberName(member) : action.member_id

  if (action.kind === 'approval') {
    const preview = canonicalApprovalPreview(action)

    return preview.description || preview.actualCommand || fill(labels.pendingApproval, { name })
  }

  if (action.kind === 'retry') {
    return fill(labels.pendingRetry, { name })
  }

  if (action.kind === 'discard') {
    return fill(labels.pendingDiscard, { name })
  }

  return name
}

interface GroupItemRow {
  icon: PixelIconName
  key: string
  kind: 'artifacts' | 'files' | 'links'
  meta: string
  onOpen: () => void
  title: string
}

function useGroupItemRows(group: ActiveGroupOverview, labels: CanonicalGroupLabels): GroupItemRow[] {
  const registry = useValue($artifactRegistry)
  const canDownload = offersGroupMethod(group.methods, 'groups.attachment.download')

  return useMemo(() => {
    const rows: GroupItemRow[] = []
    const seenArtifacts = new Set<string>()
    const artifactBuckets = [registry[group.binding.roomId] ?? [], registry[group.key] ?? []]
    const artifacts = artifactBuckets
      .flat()
      .filter(artifact => {
        if (seenArtifacts.has(artifact.id)) {
          return false
        }

        seenArtifacts.add(artifact.id)

        return true
      })
      .sort((left, right) => right.updatedAt - left.updatedAt)

    for (const artifact of artifacts) {
      rows.push({
        icon: ARTIFACT_ICONS[artifact.kind],
        key: `artifact:${artifact.id}`,
        kind: 'artifacts',
        meta: `${artifact.kind} · v${artifact.versions.length}`,
        onOpen: () => openPreview(artifactPreviewTarget(artifact)),
        title: artifact.title
      })
    }

    const seenAttachments = new Set<string>()
    const seenLinks = new Set<string>()

    for (let index = group.events.length - 1; index >= 0; index--) {
      const event = group.events[index]

      if (event.kind !== 'message.user' && event.kind !== 'message.member') {
        continue
      }

      for (const attachment of event.payload.attachments ?? []) {
        const attachmentKey = attachment.attachment_id ?? `${event.seq}:${attachment.name}`

        if (seenAttachments.has(attachmentKey)) {
          continue
        }

        seenAttachments.add(attachmentKey)
        const eventId = attachment.event_id ?? event.event_id
        const attachmentId = attachment.attachment_id

        rows.push({
          icon: attachment.kind === 'image' ? 'image' : 'file',
          key: `attachment:${attachmentKey}`,
          kind: 'files',
          meta: fileMeta(attachment.kind, attachment.name),
          onOpen: () => {
            if (!canDownload || !eventId || !attachmentId) {
              return
            }

            void fetchCanonicalGroupAttachment(group.binding, eventId, attachmentId).then(
              result => downloadCanonicalAttachment(result.bytes, result.name, result.mime),
              error => host.notifyError(error, labels.download)
            )
          },
          title: attachment.name
        })
      }

      const text = event.payload.text || event.payload.content || ''

      for (const match of text.matchAll(URL_PATTERN)) {
        const href = match[0].replace(/[.,;:!?)]+$/, '')

        if (!href || seenLinks.has(href)) {
          continue
        }

        seenLinks.add(href)
        rows.push({
          icon: 'globe',
          key: `link:${href}`,
          kind: 'links',
          meta: 'LINK',
          onOpen: () => openExternalLink(href),
          title: linkLabel(href)
        })
      }
    }

    return rows
  }, [canDownload, group.binding, group.events, group.key, labels.download, registry])
}

function GroupOverviewAvatarStack({
  connectionId,
  fallbackProfile,
  members
}: {
  connectionId: string
  fallbackProfile: string
  members: readonly CanonicalRoomMember[]
}) {
  const shownAvatars = members.slice(0, 4)
  const overflowCount = Math.max(0, members.length - 4)

  if (shownAvatars.length <= 1) {
    const first = shownAvatars[0]

    return (
      <span className="portal-overview-orb">
        {first ? (
          <MemberOrb className="portal-overview-orb-tile" connectionId={connectionId} member={first} size={88} />
        ) : (
          <AgentOrb
            className="portal-overview-orb-tile"
            connectionId={connectionId}
            profile={fallbackProfile}
            size={88}
          />
        )}
      </span>
    )
  }

  return (
    <div className="portal-overview-orb-stack" data-overview-orb-stack="">
      <div className="portal-overview-orb-group">
        {[...shownAvatars].reverse().map(member => (
          <span className="portal-overview-orb" data-member-orb={member.member_id} key={member.member_id}>
            <MemberOrb className="portal-overview-orb-tile" connectionId={connectionId} member={member} size={88} />
          </span>
        ))}
      </div>
      {overflowCount > 0 && (
        <span aria-hidden className="portal-overview-orb-more" data-overview-orb-more="">
          +{overflowCount}
        </span>
      )}
    </div>
  )
}

/** `loading`: the older part of the chat is on its way, so neither the list nor its count is complete. */
function GroupOverviewItemsSection({ itemRows, loading }: { itemRows: readonly GroupItemRow[]; loading: boolean }) {
  const { t } = sdk.useI18n()
  const copy = useChatItemsCopy()
  const [itemFilter, setItemFilter] = useState<'all' | 'artifacts' | 'files' | 'links'>('all')
  const artifactCount = itemRows.filter(row => row.kind === 'artifacts').length
  const fileCount = itemRows.filter(row => row.kind === 'files').length
  const linkCount = itemRows.filter(row => row.kind === 'links').length

  const itemKinds = [
    artifactCount > 0 && { count: artifactCount, id: 'artifacts' as const, label: copy.tabs.artifacts },
    fileCount > 0 && { count: fileCount, id: 'files' as const, label: copy.tabs.files },
    linkCount > 0 && { count: linkCount, id: 'links' as const, label: copy.tabs.web }
  ].filter((entry): entry is { count: number; id: 'artifacts' | 'files' | 'links'; label: string } => Boolean(entry))

  const activeFilter = itemFilter !== 'all' && itemKinds.some(kind => kind.id === itemFilter) ? itemFilter : 'all'
  const visibleItems = activeFilter === 'all' ? itemRows : itemRows.filter(row => row.kind === activeFilter)

  return (
    <section className="portal-overview-section" data-section="items">
      <h3 className="portal-overview-section-label">
        <span className="portal-overview-section-title">{copy.pane}</span>
        {!loading && itemRows.length > 0 && <span className="portal-overview-count">{itemRows.length}</span>}
      </h3>
      {!loading && itemKinds.length > 1 && (
        <div aria-label={copy.tabsLabel} className="portal-overview-item-filters" role="group">
          <button
            aria-pressed={activeFilter === 'all'}
            className="portal-overview-filter-chip"
            onClick={() => setItemFilter('all')}
            type="button"
          >
            {copy.tabs.all}
          </button>
          {itemKinds.map(kind => (
            <button
              aria-pressed={activeFilter === kind.id}
              className="portal-overview-filter-chip"
              key={kind.id}
              onClick={() => setItemFilter(kind.id)}
              type="button"
            >
              {kind.label} <span>{kind.count}</span>
            </button>
          ))}
        </div>
      )}
      <div className="portal-overview-card">
        {loading ? (
          <p className="portal-overview-empty" role="status">{t.common.loading}</p>
        ) : visibleItems.length === 0 ? (
          <p className="portal-overview-empty">Files from this chat show up here</p>
        ) : (
          visibleItems.map(row => (
            <button className="portal-overview-row" key={row.key} onClick={row.onOpen} type="button">
              <PixelIcon className="portal-overview-row-icon" name={row.icon} />
              <span className="portal-overview-row-title">{row.title}</span>
              <span className="portal-overview-row-meta">{row.meta}</span>
            </button>
          ))
        )}
      </div>
    </section>
  )
}

/** Group chat Overview (Figma 3175:11109): renders inside the shared Overview side panel using the
 *  exact same `overview-pane.css` primitives, geometry, and tokens as the single-agent Overview. */
export function CanonicalGroupOverview({ group }: { group: ActiveGroupOverview }) {
  const labels = useCanonicalGroupLabels()
  const members = group.room.members ?? EMPTY_MEMBERS
  const statusLine = resolveGroupOverviewStatus(group, labels)
  const memberById = useMemo(() => new Map(members.map(member => [member.member_id, member])), [members])
  const peerStatusById = useMemo(
    () => new Map(peerMemberStates(members, group.driver?.peer_routes).map(({ member, status }) => [member.member_id, status])),
    [group.driver?.peer_routes, members]
  )
  const pendingActions = group.driver?.pending_actions ?? []
  const itemRows = useGroupItemRows(group, labels)
  const purpose = group.context?.purpose?.trim() ?? ''
  const Plus = sdk.icons?.Plus

  return (
    <section aria-label="Overview" className="portal-overview" data-overview-kind="group">
      <div className="portal-overview-inner">
        <header className="portal-overview-agent" data-section="agent">
          <GroupOverviewAvatarStack
            connectionId={group.binding.connectionId}
            fallbackProfile={group.binding.profile}
            members={members}
          />
          <h2 className="portal-overview-name">{group.room.name}</h2>
          <p aria-live="polite" className="portal-overview-status">
            <span aria-hidden className="portal-overview-status-dot" data-status={statusLine.dot} />
            <span className="portal-overview-status-word" data-status={statusLine.dot}>
              {statusLine.text}
            </span>
          </p>
        </header>

        {pendingActions.length > 0 && (
          <section className="portal-overview-section" data-section="needs">
            <h3 className="portal-overview-section-label">Needs you</h3>
            <div className="portal-overview-needs">
              {pendingActions.map(action => (
                <div
                  className="portal-overview-need"
                  key={`${action.kind}:${action.task_id}:${action.execution_generation}`}
                >
                  <PixelIcon className="portal-overview-need-icon" name="warning-diamond" />
                  <span className="portal-overview-need-label">{pendingActionLabel(action, memberById, labels)}</span>
                  <button
                    className="portal-overview-review"
                    onClick={() => group.onReviewAction?.(action)}
                    type="button"
                  >
                    Review
                  </button>
                </div>
              ))}
            </div>
          </section>
        )}

        <section className="portal-overview-section" data-section="members">
          <h3 className="portal-overview-section-label portal-overview-routines-label">
            <span className="portal-overview-section-lead">
              <span className="portal-overview-section-title">{labels.members}</span>
              <span className="portal-overview-count">{members.length}</span>
            </span>
            {group.onManageMembers && (
              <Tip label={labels.manageMembers}>
                <button
                  aria-label={labels.manageMembers}
                  className="portal-overview-add"
                  onClick={event => group.onManageMembers?.(event.currentTarget)}
                  type="button"
                >
                  {Plus ? <Plus aria-hidden /> : '+'}
                </button>
              </Tip>
            )}
          </h3>
          <div className="portal-overview-card">
            {members.map(member => {
              const status = group.statuses.get(member.member_id) ?? { kind: 'idle' }
              const meta = resolveMemberRowMeta(status, peerStatusById.get(member.member_id), labels)

              return (
                <div
                  className="portal-overview-row portal-overview-member-row"
                  data-member-id={member.member_id}
                  data-member-status={meta.tone}
                  key={member.member_id}
                >
                  <MemberOrb
                    className="portal-overview-member-orb"
                    connectionId={group.binding.connectionId}
                    member={member}
                    size={20}
                  />
                  <span className="portal-overview-row-title">{canonicalMemberName(member)}</span>
                  <span className="portal-overview-row-meta" data-status-tone={meta.tone}>
                    {meta.label}
                  </span>
                </div>
              )
            })}
          </div>
        </section>

        <section className="portal-overview-section" data-section="purpose">
          <h3 className="portal-overview-section-label">
            {group.onOpenSettings ? (
              <button
                className="portal-overview-heading-link"
                disabled={group.busy}
                onClick={group.onOpenSettings}
                type="button"
              >
                {labels.purposeLabel}
                <span aria-hidden className="portal-overview-chevron">
                  ›
                </span>
              </button>
            ) : (
              <span className="portal-overview-section-title">{labels.purposeLabel}</span>
            )}
          </h3>
          <div className="portal-overview-card portal-overview-purpose-card">
            {purpose ? (
              <p className="portal-overview-purpose-text">{purpose}</p>
            ) : (
              <p className="portal-overview-empty">{labels.noPurpose}</p>
            )}
          </div>
        </section>

        <GroupOverviewItemsSection itemRows={itemRows} loading={!isWholeLog(group.events)} />
      </div>
    </section>
  )
}
