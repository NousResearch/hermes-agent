import { useStore } from '@nanostores/react'
import { useMemo, useState } from 'react'

import { useChatItemsCopy } from '@/app/chat/items/chat-items-copy'
import { AgentOrb } from '@/components/ui/agent-orb'
import { PixelIcon } from '@/components/ui/pixel-icon'
import { Tip } from '@/components/ui/tooltip'
import { openExternalLink } from '@/lib/external-link'
import { Plus } from '@/lib/icons'
import type { PixelIconName } from '@/lib/pixel-icon-registry'
import { downloadCanonicalAttachment } from '@/plugins/hermes-bots/canonical-attachment-download'
import { canonicalMemberName } from '@/plugins/hermes-bots/canonical-group-activity'
import { canonicalApprovalPreview } from '@/plugins/hermes-bots/canonical-group-approval'
import { fetchCanonicalGroupAttachment } from '@/plugins/hermes-bots/canonical-group-attachments'
import { offersGroupMethod } from '@/plugins/hermes-bots/canonical-group-capabilities'
import { type CanonicalGroupLabels, useCanonicalGroupLabels } from '@/plugins/hermes-bots/canonical-group-labels'
import type { ActiveGroupOverview } from '@/plugins/hermes-bots/canonical-group-overview-store'
import { peerMemberStates } from '@/plugins/hermes-bots/canonical-group-peers'
import type { CanonicalPendingAction, CanonicalRoomMember } from '@/plugins/hermes-bots/canonical-groups'
import type { MemberStatus } from '@/plugins/hermes-bots/group-room-status'
import { fill } from '@/plugins/hermes-bots/group-room-ui'
import { $artifactRegistry, artifactPreviewTarget, type ArtifactRecord } from '@/store/artifacts'
import { notifyError } from '@/store/notifications'
import { openPreview } from '@/store/preview'

import { OVERVIEW_STATUS_LABELS, type OverviewStatus } from './overview-status'

const ARTIFACT_ICONS: Record<ArtifactRecord['kind'], PixelIconName> = {
  code: 'code',
  html: 'app-windows',
  svg: 'image'
}
const URL_PATTERN = /https?:\/\/[^\s<>()[\]"']+/g
const EMPTY_MEMBERS: CanonicalRoomMember[] = []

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
        <AgentOrb
          className="portal-overview-orb-tile"
          connectionId={first ? memberOrbConnection(first, connectionId) : connectionId}
          profile={first ? memberOrbProfile(first) : fallbackProfile}
          size={88}
        />
      </span>
    )
  }

  return (
    <div className="portal-overview-orb-stack" data-overview-orb-stack="">
      <div className="portal-overview-orb-group">
        {[...shownAvatars].reverse().map(member => (
          <span className="portal-overview-orb" data-member-orb={member.member_id} key={member.member_id}>
            <AgentOrb
              className="portal-overview-orb-tile"
              connectionId={memberOrbConnection(member, connectionId)}
              profile={memberOrbProfile(member)}
              size={88}
            />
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

function GroupOverviewItemsSection({ itemRows }: { itemRows: readonly GroupItemRow[] }) {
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
        {itemRows.length > 0 && <span className="portal-overview-count">{itemRows.length}</span>}
      </h3>
      {itemKinds.length > 1 && (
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
        {visibleItems.length === 0 ? (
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

function capitalize(text: string): string {
  return text ? `${text.charAt(0).toUpperCase()}${text.slice(1)}` : text
}

function memberOrbProfile(member: CanonicalRoomMember): string {
  if (member.target?.kind === 'peer' && typeof member.target.profile === 'string' && member.target.profile) {
    return member.target.profile
  }

  return member.profile || member.handle || member.member_id
}

function memberOrbConnection(member: CanonicalRoomMember, bindingConnectionId: string): string | undefined {
  return member.target?.kind === 'peer' ? undefined : bindingConnectionId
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

  const members = group.room.members ?? []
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

  const missing = peerStates.find(entry => entry.status === 'missing')

  if (missing) {
    return { dot: 'needs-you', text: `${canonicalMemberName(missing.member)} ${labels.peerNotJoinedBadge}` }
  }

  const offlinePeer = peerStates.find(entry => entry.status === 'unavailable')

  if (offlinePeer) {
    return { dot: 'offline', text: `${canonicalMemberName(offlinePeer.member)} ${labels.peerOfflineBadge}` }
  }

  const unavailable = members.find(member => group.statuses.get(member.member_id)?.kind === 'unavailable')

  if (unavailable) {
    return { dot: 'offline', text: `${canonicalMemberName(unavailable)} ${labels.peerOfflineBadge}` }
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

  if (peerStatus === 'missing') {
    return { label: capitalize(labels.peerNotJoinedBadge), tone: 'attention' }
  }

  if (peerStatus === 'unavailable' || status.kind === 'unavailable') {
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

  return { label: capitalize(labels.statusIdle), tone: 'idle' }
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
  const registry = useStore($artifactRegistry)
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
              error => notifyError(error, labels.download)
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

/** Group chat Overview (Figma 3175:11109): renders inside the shared Overview side panel using the
 *  exact same primitives, geometry, and tokens as the single-agent Overview. */
export function GroupOverviewContent({ group }: { group: ActiveGroupOverview }) {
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
                  <Plus aria-hidden />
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
                  <AgentOrb
                    className="portal-overview-member-orb"
                    connectionId={memberOrbConnection(member, group.binding.connectionId)}
                    profile={memberOrbProfile(member)}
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

        <GroupOverviewItemsSection itemRows={itemRows} />
      </div>
    </section>
  )
}
