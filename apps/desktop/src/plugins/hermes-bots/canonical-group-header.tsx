import * as sdk from '@hermes/plugin-sdk'
import {
  Button,
  Codicon,
  ConfirmDialog,
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
  Input,
  Tip
} from '@hermes/plugin-sdk'
import { type Ref, useImperativeHandle, useRef, useState } from 'react'

import {
  type CanonicalDriverStatus,
  CanonicalGroupAttention,
  CanonicalGroupRoster,
  canonicalMemberName
} from './canonical-group-activity'
import { type GroupMethods, offersGroupSafetyMethod } from './canonical-group-capabilities'
import { type CanonicalGroupLabels, useCanonicalGroupLabels } from './canonical-group-labels'
import { useShownMembers } from './canonical-group-names'
import { CanonicalPeerJoinRows } from './canonical-group-peer-join'
import { type PeerMemberState, peerMemberStates } from './canonical-group-peers'
import type { CanonicalGroupBinding, CanonicalRoom, CanonicalRoomMember } from './canonical-groups'
import { RoomBotAvatar } from './group-room-avatar'
import type { MemberStatus } from './group-room-status'
import { RoomHeader } from './group-room-ui'

const usePortalShell = 'usePortalShell' in sdk ? sdk.usePortalShell : undefined

export type GroupHeaderStatusTone = 'attention' | 'offline' | 'queued' | 'working'

export interface GroupHeaderStatusSummary {
  tone: GroupHeaderStatusTone
  text: string
}

interface HeaderStatusLabels {
  memberQueued: string
  peerAttentionBadge: string
  peerNotJoinedBadge: string
  peerOfflineBadge: string
  peerRejoinBadge: string
  rowWorking: string
  statusWorking: string
}

/** Single-pill status for the Portal one-row header: names active work, queued turns, offline peers,
 *  or peers needing re-join; returns null when every member is idle so the pill is omitted. */
export function groupHeaderStatusSummary(
  members: readonly CanonicalRoomMember[],
  statuses: ReadonlyMap<string, MemberStatus>,
  peerStates: readonly PeerMemberState[],
  working: boolean,
  labels: HeaderStatusLabels
): GroupHeaderStatusSummary | null {
  const activeWorking = members.filter(member => statuses.get(member.member_id)?.kind === 'working')

  if (activeWorking.length === 1) {
    return { tone: 'working', text: `${canonicalMemberName(activeWorking[0])} ${labels.statusWorking}` }
  }

  if (activeWorking.length > 1) {
    return {
      tone: 'working',
      text: `${canonicalMemberName(activeWorking[0])} +${activeWorking.length - 1} ${labels.statusWorking}`
    }
  }

  if (working) {
    return { tone: 'working', text: labels.rowWorking }
  }

  const queued = members.find(member => statuses.get(member.member_id)?.kind === 'queued')

  if (queued) {
    return { tone: 'queued', text: `${canonicalMemberName(queued)} ${labels.memberQueued}` }
  }

  const rejoinPeer = peerStates.find(entry => entry.status === 'needs_reauthorization')

  if (rejoinPeer) {
    return { tone: 'attention', text: `${canonicalMemberName(rejoinPeer.member)} ${labels.peerRejoinBadge}` }
  }

  const attentionPeer = peerStates.find(entry => entry.status === 'needs_attention')

  if (attentionPeer) {
    return { tone: 'attention', text: `${canonicalMemberName(attentionPeer.member)} ${labels.peerAttentionBadge}` }
  }

  const missingPeer = peerStates.find(entry => entry.status === 'missing')

  if (missingPeer) {
    return { tone: 'attention', text: `${canonicalMemberName(missingPeer.member)} ${labels.peerNotJoinedBadge}` }
  }

  // An `offline` member has its own line under the header, which says more than a pill can.
  const offlinePeer = peerStates.find(entry => entry.status === 'unavailable')

  if (offlinePeer) {
    return { tone: 'offline', text: `${canonicalMemberName(offlinePeer.member)} ${labels.peerOfflineBadge}` }
  }

  const unavailable = members.find(member => statuses.get(member.member_id)?.kind === 'unavailable')

  if (unavailable) {
    return { tone: 'offline', text: `${canonicalMemberName(unavailable)} ${labels.peerOfflineBadge}` }
  }

  return null
}

const NO_MEMBERS: CanonicalRoomMember[] = []

interface CanonicalGroupHeaderProps {
  binding: CanonicalGroupBinding
  methods: GroupMethods
  onChanged: () => void
  onReplaced?: (key: string) => void
  busy: boolean
  canDisband: boolean
  canRename: boolean
  canStop: boolean
  detailsOpen: boolean
  driver?: CanonicalDriverStatus
  onBack?: () => void
  onDetails: () => void
  onDisband: () => Promise<void>
  onManageMembers?: (trigger: HTMLElement) => void
  onRename: (name: string) => void
  startRenameRef?: Ref<() => void>
  onStop: () => void
  room?: CanonicalRoom
  stopping: boolean
  statuses: Map<string, MemberStatus>
  working: boolean
}

/** Title (opens the Overview / details panel), live status, and quiet header controls. */
export function CanonicalGroupHeader({
  binding,
  methods,
  onChanged,
  onReplaced,
  busy,
  canDisband,
  canRename,
  canStop,
  detailsOpen,
  driver,
  onBack,
  onDetails,
  onDisband,
  onManageMembers,
  onRename,
  startRenameRef,
  onStop,
  room,
  statuses,
  stopping,
  working
}: CanonicalGroupHeaderProps) {
  const portal = usePortalShell?.() ?? false
  const labels = useCanonicalGroupLabels()
  const members = useShownMembers(binding.connectionId, room?.members ?? NO_MEMBERS)
  const peerStates = peerMemberStates(members, driver?.peer_routes)
  const badges: Record<string, string> = {
    missing: labels.peerNotJoinedBadge,
    unavailable: labels.peerOfflineBadge,
    needs_attention: labels.peerAttentionBadge,
    needs_reauthorization: labels.peerRejoinBadge
  }
  const peerBadges = new Map(peerStates.map(({ member, status }) => [member.member_id, badges[status]]))
  const [renaming, setRenaming] = useState<null | string>(null)
  useImperativeHandle(startRenameRef, () => () => setRenaming(room?.name ?? ''), [room?.name])
  const [ending, setEnding] = useState(false)
  const moreTriggerRef = useRef<HTMLButtonElement>(null)
  // A capability read that failed or has not answered yet is not a denial: keep the owner's
  // Disband action rather than hiding it silently. A successful answer without `groups.disband`
  // still hides it.
  const disbandable = canDisband || offersGroupSafetyMethod(methods, 'groups.disband')

  const rename = (name: string) => {
    setRenaming(null)

    if (name) {
      onRename(name)
    }
  }

  const action = (label: string, icon: string, onClick: () => void, disabled: boolean) => (
    <Tip label={label}>
      <Button
        aria-label={label}
        className="text-(--ui-text-tertiary)"
        disabled={disabled}
        onClick={onClick}
        size="icon-sm"
        variant="ghost"
      >
        <Codicon name={icon} />
      </Button>
    </Tip>
  )

  const headerContent = portal ? (
    <PortalGroupHeaderBar
      busy={busy}
      canRename={canRename}
      canStop={canStop}
      connectionId={binding.connectionId}
      detailsOpen={detailsOpen}
      disbandable={disbandable}
      driver={driver}
      labels={labels}
      moreTriggerRef={moreTriggerRef}
      onBack={onBack}
      onDetails={onDetails}
      onManageMembers={onManageMembers}
      onStartDisband={() => setEnding(true)}
      onStartRename={() => setRenaming(room?.name ?? '')}
      onStop={onStop}
      peerStates={peerStates}
      room={room && { ...room, members }}
      statuses={statuses}
      stopping={stopping}
      working={working}
    />
  ) : (
    <RoomHeader
      backLabel={labels.back}
      onBack={onBack}
      onStop={canStop ? onStop : undefined}
      onTitle={onDetails}
      stopDisabled={stopping}
      stopLabel={labels.stopGroup}
      title={room?.name || labels.loadingGroup}
      titleExpanded={detailsOpen}
      titleLabel={labels.groupDetails}
      trailing={
        <>
          {onManageMembers && (
            <Button onClick={event => onManageMembers(event.currentTarget)} size="xs" variant="ghost">
              <Codicon name="organization" />
              {labels.manageMembers}
            </Button>
          )}
          {canRename && action(labels.rename, 'edit', () => setRenaming(room?.name ?? ''), busy || !room)}
          {disbandable && action(labels.disband, 'trash', () => setEnding(true), busy || !room)}
        </>
      }
      working={working}
    >
      <CanonicalGroupRoster
        connectionId={binding.connectionId}
        label={labels.members}
        labels={labels}
        members={members}
        peerBadges={peerBadges}
        statuses={statuses}
      />
      <CanonicalGroupAttention driver={driver} labels={labels} />
    </RoomHeader>
  )

  return (
    <>
      {headerContent}
      <CanonicalPeerJoinRows
        binding={binding}
        methods={methods}
        onChanged={onChanged}
        onReplaced={onReplaced}
        state={room ? { room, driver_status: driver } : null}
      />
      {renaming !== null && (
        <form
          className="flex items-center gap-2 px-3 py-2"
          onSubmit={event => {
            event.preventDefault()
            rename(renaming.trim())
          }}
        >
          <div className="mx-auto flex w-full max-w-[var(--portal-conversation-column,48rem)] items-center gap-2 px-1">
            <Input
              aria-label={labels.renameLabel}
              autoFocus
              className="min-w-0 flex-1"
              onChange={event => setRenaming(event.target.value)}
              value={renaming}
            />
            <Button onClick={() => setRenaming(null)} size="sm" type="button" variant="text">
              {labels.cancel}
            </Button>
            <Button disabled={busy || !renaming.trim()} size="sm" type="submit">
              {labels.save}
            </Button>
          </div>
        </form>
      )}
      {ending && (
        <ConfirmDialog
          busyLabel={labels.disbanding}
          confirmLabel={labels.disband}
          description={
            <span>
              {labels.disbandDescPrefix}
              <span className="font-medium text-foreground">{room?.name}</span>
              {labels.disbandDescSuffix(room?.members?.length ?? 0)}
            </span>
          }
          destructive
          doneLabel={labels.disbandDone}
          onClose={() => setEnding(false)}
          onConfirm={onDisband}
          open
          title={labels.disbandTitle}
        />
      )}
    </>
  )
}

interface PortalGroupHeaderBarProps {
  busy: boolean
  canRename: boolean
  canStop: boolean
  connectionId: string
  detailsOpen: boolean
  disbandable: boolean
  driver?: CanonicalDriverStatus
  labels: CanonicalGroupLabels
  moreTriggerRef: React.RefObject<HTMLButtonElement | null>
  onBack?: () => void
  onDetails: () => void
  onManageMembers?: (trigger: HTMLElement) => void
  onStartDisband: () => void
  onStartRename: () => void
  onStop: () => void
  peerStates: PeerMemberState[]
  room?: CanonicalRoom
  statuses: Map<string, MemberStatus>
  stopping: boolean
  working: boolean
}

function PortalGroupHeaderTitle({
  connectionId,
  detailsOpen,
  labels,
  members,
  onDetails,
  roomName
}: {
  connectionId: string
  detailsOpen: boolean
  labels: CanonicalGroupLabels
  members: readonly CanonicalRoomMember[]
  onDetails: () => void
  roomName?: string
}) {
  // Reversed in DOM with `flex-direction: row-reverse` so the first orb renders leftmost AND on top.
  const shownAvatars = [...members.slice(0, 4)].reverse()
  const titleText = roomName || labels.loadingGroup
  const titleAriaLabel = roomName ? `${roomName} — ${labels.groupDetails}` : labels.groupDetails
  const ChevronDown = sdk.icons?.ChevronDown
  const ChevronUp = sdk.icons?.ChevronUp
  const chevron = detailsOpen ? (
    ChevronUp ? (
      <ChevronUp aria-hidden />
    ) : (
      <Codicon name="chevron-up" />
    )
  ) : ChevronDown ? (
    <ChevronDown aria-hidden />
  ) : (
    <Codicon name="chevron-down" />
  )

  return (
    <Tip label={labels.groupDetails}>
      <button
        aria-expanded={detailsOpen}
        aria-label={titleAriaLabel}
        className="portal-group-header-title"
        data-active={detailsOpen ? 'true' : undefined}
        data-group-header-title=""
        onClick={onDetails}
        type="button"
      >
        {shownAvatars.length > 0 && (
          <span aria-hidden className="portal-group-header-avatars" data-group-header-avatars="">
            {shownAvatars.map(member => (
              <span className="portal-group-header-orb" key={member.member_id}>
                <RoomBotAvatar
                  connectionId={connectionId}
                  member={member}
                  name={member.profile || member.handle || member.member_id}
                  size={18}
                />
              </span>
            ))}
          </span>
        )}
        <span className="portal-group-header-name">{titleText}</span>
        <span aria-hidden className="portal-group-header-chevron">
          {chevron}
        </span>
      </button>
    </Tip>
  )
}

function PortalGroupHeaderMoreMenu({
  canRename,
  disabled,
  disbandable,
  labels,
  moreTriggerRef,
  onManageMembers,
  onStartDisband,
  onStartRename
}: {
  canRename: boolean
  disabled: boolean
  disbandable: boolean
  labels: CanonicalGroupLabels
  moreTriggerRef: React.RefObject<HTMLButtonElement | null>
  onManageMembers?: (trigger: HTMLElement) => void
  onStartDisband: () => void
  onStartRename: () => void
}) {
  if (!onManageMembers && !canRename && !disbandable) {
    return null
  }

  const MoreHorizontal = sdk.icons?.MoreHorizontal
  const hasNonDestructive = Boolean(onManageMembers || canRename)

  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <button
          aria-label={labels.moreActions}
          className="portal-group-header-more"
          data-group-header-more=""
          disabled={disabled}
          ref={moreTriggerRef}
          type="button"
        >
          <span aria-hidden className="portal-group-header-icon">
            {MoreHorizontal ? <MoreHorizontal aria-hidden /> : <Codicon name="ellipsis" />}
          </span>
        </button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end" sideOffset={6}>
        {onManageMembers && (
          <DropdownMenuItem
            disabled={disabled}
            onSelect={() => {
              if (moreTriggerRef.current) {
                onManageMembers(moreTriggerRef.current)
              }
            }}
          >
            {labels.manageMembers}
          </DropdownMenuItem>
        )}
        {canRename && (
          <DropdownMenuItem disabled={disabled} onSelect={onStartRename}>
            {labels.rename}
          </DropdownMenuItem>
        )}
        {hasNonDestructive && disbandable && <DropdownMenuSeparator />}
        {disbandable && (
          <DropdownMenuItem disabled={disabled} onSelect={onStartDisband} variant="destructive">
            {labels.deleteGroupChat}
          </DropdownMenuItem>
        )}
      </DropdownMenuContent>
    </DropdownMenu>
  )
}

/** Figma 3170:10891 one-row 41px Portal group chat header. */
function PortalGroupHeaderBar({
  busy,
  canRename,
  canStop,
  connectionId,
  detailsOpen,
  disbandable,
  driver,
  labels,
  moreTriggerRef,
  onBack,
  onDetails,
  onManageMembers,
  onStartDisband,
  onStartRename,
  onStop,
  peerStates,
  room,
  statuses,
  stopping,
  working
}: PortalGroupHeaderBarProps) {
  const members = room?.members ?? []
  const statusSummary = groupHeaderStatusSummary(members, statuses, peerStates, working, labels)
  const disabled = busy || !room
  const StopFilled = sdk.icons?.StopFilled
  const Users = sdk.icons?.Users

  return (
    <header data-portal-group-header="" data-room-header="">
      <div className="portal-group-header-row" data-group-header-row="">
        {onBack && (
          <Tip label={labels.back}>
            <button
              aria-label={labels.back}
              className="portal-group-header-icon-btn"
              data-group-header-back=""
              onClick={onBack}
              type="button"
            >
              <Codicon name="arrow-left" />
            </button>
          </Tip>
        )}

        <PortalGroupHeaderTitle
          connectionId={connectionId}
          detailsOpen={detailsOpen}
          labels={labels}
          members={members}
          onDetails={onDetails}
          roomName={room?.name}
        />

        {statusSummary && (
          <span aria-live="polite" className="portal-group-header-status" data-group-header-status={statusSummary.tone}>
            {statusSummary.text}
          </span>
        )}

        {working && canStop && (
          <Tip label={labels.stopGroup}>
            <button
              aria-label={labels.stopGroup}
              className="portal-group-header-stop"
              data-group-header-stop=""
              disabled={stopping}
              onClick={onStop}
              type="button"
            >
              {StopFilled ? <StopFilled aria-hidden /> : <Codicon name="debug-stop" />}
              <span>{labels.stopShort}</span>
            </button>
          </Tip>
        )}

        <Tip label={labels.manageMembers}>
          <button
            aria-label={`${labels.manageMembers} (${members.length})`}
            className="portal-group-header-people"
            data-group-header-people=""
            disabled={!onManageMembers || disabled}
            onClick={event => onManageMembers?.(event.currentTarget)}
            type="button"
          >
            <span aria-hidden className="portal-group-header-icon">
              {Users ? <Users aria-hidden /> : <Codicon name="organization" />}
            </span>
            <span className="portal-group-header-people-count">{members.length}</span>
          </button>
        </Tip>

        <PortalGroupHeaderMoreMenu
          canRename={canRename}
          disabled={disabled}
          disbandable={disbandable}
          labels={labels}
          moreTriggerRef={moreTriggerRef}
          onManageMembers={onManageMembers}
          onStartDisband={onStartDisband}
          onStartRename={onStartRename}
        />
      </div>
      <div className="portal-group-header-subrow">
        <CanonicalGroupAttention driver={driver} labels={labels} />
      </div>
    </header>
  )
}
