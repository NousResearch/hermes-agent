/**
 * The group-chat room surface: the merged room view, its settings dialog, the
 * MAIN-window tab it opens into, and the two room-lifecycle mutations that
 * surface drives — disband and rename.
 *
 * Disband and rename live here rather than beside the pane registry because a
 * rename re-opens the room's main tab, and that tab renders this file's
 * workspace: settings dialog → rename → open → main view → workspace is one
 * cycle, so it is one module. The tab registry and the composer drafts they
 * touch stay below, in `group-panes.ts`.
 */

import * as sdk from '@hermes/plugin-sdk'
import {
  atom,
  Button,
  cn,
  Codicon,
  ConfirmDialog,
  CopyButton,
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
  host,
  Input,
  queryClient,
  relativeTime,
  RowButton,
  Tip,
  ToggleRow,
  useGatewayActivationEpoch,
  useI18n,
  useValue
} from '@hermes/plugin-sdk'
import type { ClipboardEvent, DragEvent, ReactNode } from 'react'
import { useEffect, useMemo, useRef, useState } from 'react'

import { avatarColor, botAppearance, BotBadge } from './avatar'
import { isBackfilledFacePng } from './avatar-image'
import {
  groupCreationSource,
  groupDrivenByDesktop,
  groupExecutionMode,
  groupRoomRecorded
} from './canonical-group-capabilities'
import type { GroupExecutionMode } from './canonical-group-capabilities'
import type { CanonicalGroupMessages } from './canonical-group-locales'
import type { CanonicalGroupOrigin } from './canonical-group-registry'
import {
  $canonicalGroupBindings,
  canonicalGroupBindingFor,
  canonicalGroupKeyRoute,
  publishCanonicalGroup,
  refreshGatewayGroupRooms,
  resolveCanonicalGroup
} from './canonical-group-registry'
import { CanonicalGroupWorkspace } from './canonical-group-workspace'
import type { GroupCreationIntent } from './canonical-groups'
import {
  canonicalGroupCreateError,
  canonicalGroupRequest,
  canonicalGroupRoster,
  createCanonicalGroup,
  onCanonicalConnection
} from './canonical-groups'
import {
  $botMeta,
  $lastRoster,
  botHandle,
  botMetaV2Active,
  botSourceStatus,
  noteBotMetaWrite,
  persistBotMetaSnapshot,
  ROSTER_KEY,
  saveBotMeta
} from './data'
import {
  $groupActivity,
  currentGroupActivity,
  GROUP_ACTIVITY_GLYPHS,
  groupActivityLabel,
  groupActivityTone
} from './group-activity'
import type { GroupActivityEntry } from './group-activity'
import { filesToGroupAttachments, pickGroupAttachments } from './group-attachments'
import {
  $groupChats,
  $groupChatWorkspace,
  $groupClarify,
  $groupNeedsYou,
  groupChatEdited,
  groupChatRoomKey,
  groupThreadOf,
  persistGroupChatRooms,
  rememberGroupChatTombstone,
  scheduleGroupChatServerSync,
  setGroupChatHoldDetection,
  setGroupChatImage,
  updateGroupChat
} from './group-chat'
import type { GroupChatRoom } from './group-chat'
import { oldCopyOf, renamedInGroups, sharedGroupName } from './group-chat-identity'
import { LegacyRoomTitle, LegacyWorkingRow } from './group-chat-legacy-parts'
import { focusComposerEnd, GroupClarifyCard, GroupImageControls, GroupMentionInput } from './group-chat-parts'
import type { GroupRoomPrompt } from './group-chat-parts'
import { GroupMemberPicker } from './group-chat-view-members'
import { compressGroupMemberHistory } from './group-compress'
import { gatewayGroupEngine, type GatewayGroupEngine } from './group-engine'
import { sweepExternalGroupWrites } from './group-external-writes'
import { GroupHoldStatus } from './group-hold-status'
import {
  botGroups,
  groupChatMemberBots,
  groupDisbandMetadataPlan,
  groupMemberKey,
  groupWorkspaceOwnerKey,
  liveGroupChatNames,
  seatedInNamesake
} from './group-membership'
import { groupMentionComponents, groupMentionText } from './group-mention-text'
import {
  clearGroupComposerDraft,
  closeGroupChatMainTab,
  dropGroupMainTab,
  groupChatMainTabs,
  groupComposerDraftKey,
  groupComposerDraftSnapshot,
  migrateGroupComposerDraft,
  recordGroupMainTab,
  recordGroupOpenOrigin,
  restoreGroupComposerDraft,
  updateGroupComposerDraft
} from './group-panes'
import type { GroupComposerDraft, GroupDraftSetter } from './group-panes'
import {
  ROOM_AVATAR_SIZE,
  ROOM_COMPOSER_AREAS,
  ROOM_COMPOSER_INPUT_CLASS,
  RoomComposer,
  RoomHeader,
  RoomMessage
} from './group-room-ui'
import { groupReplyMentionTag, sendToGroupChat, stopGroupThread } from './group-rounds'
import { useSeatQuestion } from './group-seat-question'
import { clearGroupClarify, renameGroupClarify } from './group-turns'
import { botsText, useBots } from './i18n'
import { displayName, slugifyProfileName } from './labels'
import {
  botRosterMeta,
  groupMessageOwner,
  groupTranscriptSpeaker,
  groupTranscriptSpeakerMeta,
  setBotsWorkspaceOwner
} from './routing'
import { bumpBotOpenGeneration, ID } from './shared'
import type { Attachment, BotMeta, GroupChat, GroupMember, GroupMessage, RosterRow } from './types'

const Streamdown = typeof sdk === 'undefined' ? undefined : sdk.Streamdown
// The 1:1 chat's message renderer: `MEDIA:` lines become inline players and
// images instead of a raw path (#93728), and a fenced block gets the app's own
// code card — stock Streamdown lays a code block's header and body out as
// inline siblings, so the body sat shifted right and its tail was clipped with
// no scrollbar (#91878). Feature-detected: an older shell without the export
// keeps the raw Streamdown path.
const MessageTextContent = typeof sdk === 'undefined' ? undefined : sdk.MessageTextContent

/** Soft-disband a group chat: remove only this group from every local member's
 *  membership list (the metadata syncs cross-machine via ui_meta), drop the
 *  room log from the atom + plugin storage, and close the room view if it's
 *  open. Other group memberships and the members' per-group gateway sessions
 *  ("Group: <roomId>", or legacy "Group: <name>") are intentionally KEPT. */
export async function disbandGroupChat(group: string, members: RosterRow[]) {
  // Invalidate any in-flight round-robin FIRST: bump the epoch so a running
  // drive bails at its next member boundary instead of appending to a room
  // the user just discarded.
  const all = {
    ...$groupChats.get()
  }

  const prior = all[group] || {}
  const metaBefore = $botMeta.get()
  const cleanup = groupDisbandMetadataPlan(group, members, prior, $lastRoster.get(), metaBefore)
  let metadataPersistence: Promise<unknown> = Promise.resolve()

  if (cleanup.patches.size) {
    const nextMeta = {
      ...metaBefore
    }

    for (const [key, patch] of cleanup.patches) {
      nextMeta[key] = {
        ...(nextMeta[key] || {}),
        ...patch
      }
      noteBotMetaWrite(key)
    }

    // Paint the deletion before any remote write can stall. This also removes
    // orphaned legacy metadata that cannot safely be routed to a source.
    $botMeta.set(nextMeta)
    metadataPersistence = persistBotMetaSnapshot(
      nextMeta,
      botMetaV2Active || Object.keys(nextMeta).some(key => key.includes('::'))
    )
  }

  delete all[group]

  // Remember the disband durably BEFORE any remote write can stall: the
  // pending sync job alone forgets it once the retry ladder gives up or the
  // window closes, and a gateway mirror that missed the tombstone push would
  // resurrect the room on every later pull (#105275).
  await rememberGroupChatTombstone(sharedGroupName(group, prior), prior.roomId, prior.syncRevision)

  // Keep a runtime-only tombstone while a drive may still be mid-turn; it
  // carries no log and is flagged so persistence and name-dedup skip it —
  // updateGroupChat writes the WHOLE atom map, so an unflagged tombstone
  // would be persisted by the next unrelated room write and its name would
  // count as taken, suffixing a same-name recreate to "<name> 2" forever.
  if (prior.running) {
    all[group] = {
      log: [],
      watermarks: {},
      sessions: {},
      epoch: (prior.epoch || 0) + 1,
      roomId: prior.roomId,
      sharedName: prior.sharedName,
      running: false,
      tombstone: true
    }
  }

  $groupChats.set(all)

  if ($groupChatWorkspace.get() === group) {
    $groupChatWorkspace.set(null)
  }

  // Retire the room's MAIN-window tab too (host.openWorkspace path).
  closeGroupChatMainTab(group)

  const needs = {
    ...$groupNeedsYou.get()
  }

  delete needs[group]
  $groupNeedsYou.set(needs)
  clearGroupClarify(group)

  // Persist the room map WITHOUT the disbanded room so it can't come back
  // on the next window load.
  await persistGroupChatRooms($groupChats.get())

  scheduleGroupChatServerSync($groupChats.get(), {
    allowEmpty: true,
    deletedRooms: [groupChatRoomKey(group, prior), oldCopyOf(group, prior)]
  })
  await metadataPersistence

  // Persist the cleanup to every exact owner we can prove. saveBotMeta
  // throws only for a member stored without a connection; neither that nor a
  // flaky gateway may strand the local disband halfway.
  for (const [key, owner] of cleanup.owners) {
    const patch = cleanup.patches.get(key)

    if (patch) {
      await saveBotMeta(owner, patch).catch(() => undefined)
    }
  }

  // Converge on server truth: the cached roster still carries the pre-disband
  // ui_meta (the write-fence in mergeServerMeta keeps it from resurrecting
  // the membership, but a fresh snapshot is what makes every surface agree).
  if (typeof queryClient !== 'undefined' && queryClient?.invalidateQueries) {
    void queryClient.invalidateQueries({
      queryKey: ROSTER_KEY
    })
  }
}

/** Old names of the renames running here: `renameGroupChat` moves their tab itself, once memberships moved. */
const renamingHere = new Set<string>()

/** Rename a group chat. The group's NAME is its identity everywhere — the
 *  room-map key, each local member's ui_meta membership list, and derived
 *  state — so a rename re-keys all of them. Member gateway sessions are kept
 *  as-is: stored sids keep resuming, so no history is lost. The room's
 *  immutable roomId (the member-session title) is preserved across the
 *  rename, so even a member whose sid is later lost falls back to the same
 *  "Group: <roomId>" title lookup instead of a fresh "Group: <new name>".
 *  Returns the new name, or null when the target name is taken. */
export async function renameGroupChat(oldName: string, newName: string, members: GroupMember[] | null | undefined) {
  const next = String(newName || '')
    .trim()
    .slice(0, 64)

  if (!next || next === oldName) {
    return oldName
  }

  // Renames are explicit user intent: reject a collision honestly instead of
  // silently suffixing like creation does. Disband tombstones don't hold
  // their name — the room is gone, only its epoch survives briefly.
  const taken = new Set(liveGroupChatNames())

  for (const meta of Object.values($botMeta.get() || {})) {
    for (const existing of botGroups(meta)) {
      taken.add(existing)
    }
  }

  taken.delete(oldName)

  if (taken.has(next)) {
    host.notify({
      kind: 'error',
      message: botsText().group.nameTaken(next)
    })

    return null
  }

  // Move the room record wholesale — log, watermarks, sessions, members,
  // picture, and runtime flags all belong to the same room under its new name.
  const all: Record<string, GroupChat> = {
    ...$groupChats.get()
  }

  const room = all[oldName]
  const oldShared = sharedGroupName(oldName, room)
  const oldCopy = oldCopyOf(oldName, room)
  const seats = members || []
  const inNamesake = new Set(seats.filter(member => seatedInNamesake(oldName, member)))

  if (room) {
    const draftKey = groupComposerDraftKey(oldName, room)
    // On the record itself: a running reply follows a room without an id by its record.
    room.sharedName = undefined
    migrateGroupComposerDraft(draftKey, groupComposerDraftKey(next, room))
  }

  delete all[oldName]

  if (room) {
    all[next] = room
  }

  renamingHere.add(oldName)

  $groupChats.set(all)

  const needs: Record<string, boolean> = {
    ...$groupNeedsYou.get()
  }

  if (oldName in needs) {
    needs[next] = needs[oldName]
    delete needs[oldName]
    $groupNeedsYou.set(needs)
  }

  // Mirrored clarify cards key by group name; a pending prompt's attention
  // must follow the room to its new name, not disappear.
  renameGroupClarify(oldName, next)

  // Local memberships: swap the name inside each member's canonical groups
  // list (syncs cross-machine via ui_meta). Remote members' seating lives in
  // the room record we just moved.
  // One that is not certain stays by its stored descriptor: the agent there may be in another group chat of that name.
  for (const member of seats.filter(seat => !seat?.unproven?.seat)) {
    if (!member?.name) {
      continue
    }

    const meta = botRosterMeta(member, $botMeta.get()) || {}
    const groups = renamedInGroups(botGroups(meta), oldShared, next, inNamesake.has(member))
    // A member stored without a connection throws here; the rename still finishes for the others.
    await saveBotMeta(member, {
      groups,
      group: groups[0] || null
    }).catch(() => undefined)
  }

  // Persist the re-keyed map (updateGroupChat writes the whole durable map).
  updateGroupChat(next, (r: GroupChatRoom) => ({ ...r, syncRevision: groupChatEdited(r) }), {
    sync: false
  })
  // A rename is one revisioned state transition: the new identity is updated
  // and the old identity is tombstoned together, so cold hydration cannot
  // merge the pre-rename room back into the roster.
  scheduleGroupChatServerSync($groupChats.get(), {
    changedRooms: [next],
    deletedRooms: [oldCopy]
  })

  // Follow the open views to the new identity.
  if ($groupChatWorkspace.get() === oldName) {
    $groupChatWorkspace.set(next)
  }

  if (groupChatMainTabs.has(oldName)) {
    closeGroupChatMainTab(oldName)
    openGroupChat(next, 'name')
  }

  renamingHere.delete(oldName)

  // Same convergence as disband: drop the pre-rename roster snapshot so the
  // old name can't linger anywhere the fence doesn't cover.
  if (typeof queryClient !== 'undefined' && queryClient?.invalidateQueries) {
    void queryClient.invalidateQueries({
      queryKey: ROSTER_KEY
    })
  }

  return next
}

interface GroupChatSettingsDialogProps {
  group: string
  members?: GroupMember[]
  onClose: () => void
  onManageMembers?: () => void
  onRenamed?: (group: string) => void
  open: boolean
}

/** Edit an existing group chat's name and picture. Renames re-key the room
 *  and every local member's membership (renameGroupChat); the picture rides
 *  the room record. Both apply on Save so a cancelled dialog changes nothing. */
function GroupChatSettingsDialog({
  group,
  members,
  open,
  onClose,
  onManageMembers,
  onRenamed
}: GroupChatSettingsDialogProps) {
  const { t } = useI18n()
  const b = useBots()
  const rooms: Record<string, GroupChatRoom> = useValue($groupChats)
  const current = (rooms[group] || {}).image || null
  const currentHoldDetection = (rooms[group] || {}).holdDetection !== false
  const [name, setName] = useState(group)
  const [image, setImage] = useState(current)
  const [holdDetection, setHoldDetection] = useState(currentHoldDetection)
  const [compressing, setCompressing] = useState<null | string>(null)
  useEffect(() => {
    if (open) {
      setName(group)
      setImage(current)
      setHoldDetection(currentHoldDetection)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open, group])

  // Per-member "Compress history" (#102291): the member's hidden plumbing
  // session is reachable from nowhere else, so the room that shows the
  // symptom (empty replies) owns the repair. One member at a time — the
  // gateway refuses a second compress while one holds the lock.
  const compressMember = async (member: GroupMember) => {
    const memberName = displayName(member, botRosterMeta(member, $botMeta.get()))
    setCompressing(groupMemberKey(member))
    host.notify({ kind: 'info', message: b.group.compressing(memberName) })

    try {
      const outcome = await compressGroupMemberHistory(group, member)

      if (outcome.compressed === 0 && outcome.pending === 0) {
        host.notify({ kind: 'info', message: b.group.compressNothing(memberName) })
      } else {
        host.notify({
          kind: 'success',
          message: b.group.compressDone(memberName, outcome.compressed + outcome.pending, outcome.lines.join('; '))
        })
      }
    } catch (error) {
      host.notify({
        kind: 'error',
        message: b.group.compressFailed(memberName, error instanceof Error ? error.message : String(error))
      })
    } finally {
      setCompressing(null)
    }
  }

  const save = async () => {
    const finalName = await renameGroupChat(group, name, members)

    if (finalName === null) {
      return // collision — dialog stays open for a different name
    }

    if (image !== current) {
      setGroupChatImage(finalName, image)
    }

    if (holdDetection !== currentHoldDetection) {
      setGroupChatHoldDetection(finalName, holdDetection)
    }

    onClose()

    if (finalName !== group) {
      onRenamed?.(finalName)
    }
  }

  return (
    <Dialog
      onOpenChange={value => {
        if (!value) {
          onClose()
        }
      }}
      open={open}
    >
      <DialogContent className="max-w-sm">
        <DialogHeader>
          <DialogTitle>{b.group.settingsTitle}</DialogTitle>
          <DialogDescription>{b.group.settingsDesc}</DialogDescription>
        </DialogHeader>
        <GroupImageControls
          image={image}
          onImage={setImage}
          seedMembers={(members || []).map(member => member.name)}
          seedName={name.trim() || group}
        />
        <form
          onSubmit={event => {
            event.preventDefault()
            void save()
          }}
        >
          <Input
            aria-label={b.group.nameLabel}
            autoFocus
            maxLength={64}
            onChange={event => setName(event.target.value)}
            value={name}
          />
        </form>
        <ToggleRow
          checked={holdDetection}
          description={b.group.holdDetectionHint}
          label={b.group.holdDetection}
          onChange={setHoldDetection}
        />
        {(members || []).length > 0 ? (
          <ul className="flex flex-col gap-1" data-testid="group-settings-members">
            {(members || []).map(member => {
              const key = groupMemberKey(member)

              return (
                <li className="flex items-center justify-between gap-2 text-sm" key={key}>
                  <span className="truncate">{displayName(member, botRosterMeta(member, $botMeta.get()))}</span>
                  <Tip label={b.group.compressHistoryHint(member.name)}>
                    <Button
                      aria-label={`${b.group.compressHistory}: ${member.name}`}
                      disabled={compressing !== null}
                      onClick={() => void compressMember(member)}
                      size="sm"
                      variant="secondary"
                    >
                      <Codicon name={compressing === key ? 'loading' : 'fold'} spinning={compressing === key} />
                      {b.group.compressHistory}
                    </Button>
                  </Tip>
                </li>
              )
            })}
          </ul>
        ) : null}
        {onManageMembers ? (
          <Button
            className="w-fit"
            onClick={() => {
              onClose()
              onManageMembers()
            }}
            size="sm"
            variant="secondary"
          >
            <Codicon name="organization" />
            {`${b.group.manageMembers} (${(members || []).length})…`}
          </Button>
        ) : null}
        <DialogFooter>
          <Button onClick={onClose} variant="secondary">
            {t.common.cancel}
          </Button>
          <Button disabled={!name.trim()} onClick={() => void save()}>
            {t.common.save}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}

// ── threads: the Slack/Discord shape ─────────────────────────────────────────
// Every room entry belongs to a THREAD. Messaging the room composer starts a
// new thread with the whole group; replying inside a thread continues that
// work. Member turns are scoped to the thread that triggered them — deltas,
// watermarks, and responder resolution all key on the thread id.

interface GroupChatWorkspaceProps {
  group: string
  /** Where `group` came from (see CanonicalGroupOrigin). Defaults to 'name',
   *  which fails closed: a name never parses as a `canonical:` key. */
  origin?: CanonicalGroupOrigin
  members: GroupMember[]
  onBack?: () => void
  /** Mounted inside a closeable main-window tab: omit the redundant Back button. */
  inMainTab?: boolean
  /** Workspace pane id when mounted as a main tab, so Overview matches this exact tab. */
  paneId?: string
  visible?: boolean
  owner?: Omit<GatewayGroupEngine, 'kind'>
}

/** While the room is on screen, New chat starts on the machine hosting it (its `binding`, or its known
 *  `owner` until that is there): the window's agent there, or that machine's default agent while the
 *  window works on another machine. */
function usePublishedRoomAgent(
  { paneId, visible = true }: GroupChatWorkspaceProps,
  binding?: { connectionId: string },
  owner?: { connectionId: string }
) {
  const machine = (binding ?? owner)?.connectionId
  const windowMachine = useValue(host.state.connectionId) ?? 'local'
  const windowProfile = useValue(host.state.gatewayProfile)
  const profile = machine === windowMachine ? windowProfile : 'default'

  useEffect(() => {
    if (paneId && visible && machine && typeof host.publishWorkspaceAgent === 'function') {
      return host.publishWorkspaceAgent(paneId, { connectionId: machine, profile })
    }
  }, [machine, paneId, profile, visible])
}

export function GroupChatWorkspace(props: GroupChatWorkspaceProps) {
  const b = useBots()
  const bindings = useValue($canonicalGroupBindings)
  const connectionId = useValue(host.state.connectionId)
  const profile = useValue(host.state.gatewayProfile)
  const record: GroupChatRoom | undefined = useValue($groupChats)[props.group]
  const owner = canonicalGroupKeyRoute(props.group, props.origin ?? 'name') ?? gatewayGroupEngine(record).engine
  const binding = canonicalGroupBindingFor(
    bindings,
    owner ?? { connectionId: connectionId ?? '', profile },
    props.group,
    props.origin ?? 'name'
  )
  usePublishedRoomAgent(props, binding, owner)

  // The in-panel fallback has no tab to close, so leaving deselects the room, as in the legacy view.
  if (
    binding &&
    (!owner ||
      (binding.connectionId === owner.connectionId &&
        binding.profile === owner.profile &&
        binding.roomId === owner.roomId))
  ) {
    return (
      <div className="flex h-full min-h-0 flex-col">
        {canonicalGroupKeyRoute(props.group, props.origin ?? 'name') === null && !!record?.log?.length && (
          <details className="max-h-64 shrink-0 overflow-y-auto p-3">
            <summary className="cursor-pointer text-xs">{b.canonical.earlierMessages}</summary>
            <GateEarlierMessages labels={b.canonical} room={record} />
          </details>
        )}
        <div className="min-h-0 flex-1">
          <CanonicalGroupWorkspace
            binding={binding}
            onBack={props.inMainTab ? undefined : (props.onBack ?? (() => $groupChatWorkspace.set(null)))}
            onReplaced={key => openGroupChat(key, 'key')}
            paneId={props.paneId}
            visible={props.visible}
          />
        </div>
      </div>
    )
  }

  // A recorded gateway owner takes precedence over membership inference.
  if (owner) {
    return <GroupExecutionGate {...props} owner={owner} />
  }

  // Desktop ownership survives subsequent membership edits.
  if (
    canonicalGroupKeyRoute(props.group, props.origin ?? 'name') === null &&
    groupDrivenByDesktop(record, props.members, connectionId)
  ) {
    return <DesktopGroupChatWorkspace {...props} />
  }

  return <GroupExecutionGate {...props} />
}

type GateLookup = 'pending' | 'missing' | 'failed'
interface GateOpenCopy {
  opening: string
  lookupFailed: string
  missing: string
}
/** Why a gateway connection cannot open group chats right now; each reason has its own words. */
type GateUnavailable = 'unsupported' | 'stopped' | 'unreachable'

/** A server without the group surface (JSON-RPC method-not-found), or an answer this Desktop can't
 *  read, is too old; an answer whose room driver isn't running is stopped; anything else, a socket
 *  that isn't open included, did not reach the gateway. */
function gateUnavailable(value: unknown, error?: unknown): GateUnavailable {
  if (error !== undefined) {
    return (error as { code?: unknown } | null)?.code === -32601 ? 'unsupported' : 'unreachable'
  }

  return (value as { driver?: unknown } | null)?.driver === false ? 'stopped' : 'unsupported'
}

const UNAVAILABLE_COPY = {
  unsupported: 'groupsUnsupported',
  stopped: 'groupDriverStopped',
  unreachable: 'groupsUnreachable'
} as const

interface GatePlan {
  classic: boolean
  message: string
  problem: string
  canCreate: boolean
  retry: 'capability' | 'lookup' | null
}

/** What a room with no gateway binding shows: on a classic connection its classic workspace, as on
 *  main; on a gateway connection (or while that is unknown) what happened, why, what to do, and what
 *  happens to its earlier messages. Only a classic room whose Bots can form a gateway group here is
 *  offered Start new group. Workspace routing decides which rooms reach this gate. */
function groupGatePlan({
  mode,
  unavailable,
  lookup,
  props,
  route,
  canonical,
  open,
  recorded,
  updateRequired
}: {
  mode: GroupExecutionMode | 'checking'
  unavailable: GateUnavailable
  lookup: GateLookup
  props: GroupChatWorkspaceProps
  route: { connectionId: string; profile: string }
  canonical: CanonicalGroupMessages
  open: GateOpenCopy
  /** This Desktop has a room record for the name (`groupRoomRecorded`). */
  recorded: boolean
  /** What New group chat says when this gateway is too old to run group chats. */
  updateRequired: string
}): GatePlan {
  const plan = { classic: false, problem: '', canCreate: false, retry: null }

  // An outdated gateway keeps running the rooms it already ran; a new name is a new group chat,
  // which it cannot run, so the gate says so as New group chat does.
  if (mode === 'legacy' && !props.owner) {
    return recorded
      ? { ...plan, classic: true, message: '' }
      : { ...plan, message: updateRequired, retry: 'capability' }
  }

  if (mode !== 'canonical') {
    return mode === 'checking'
      ? { ...plan, message: canonical.checkingDriver }
      : { ...plan, message: canonical[UNAVAILABLE_COPY[unavailable]], retry: 'capability' }
  }

  // A `canonical:` key names an existing gateway room; it never seeds a new one.
  const classicRoom = !props.owner && canonicalGroupKeyRoute(props.group, props.origin ?? 'name') === null

  if (lookup !== 'missing') {
    const message = lookup === 'pending' ? open.opening : classicRoom ? canonical.groupsUnreachable : open.lookupFailed

    return { ...plan, message, retry: lookup === 'pending' ? null : 'lookup' }
  }

  if (!classicRoom) {
    return { ...plan, message: open.missing, retry: 'lookup' }
  }
  const checked = canonicalGroupRoster(route, props.members)

  if (!('problem' in checked)) {
    return { ...plan, message: canonical.legacyRoom, canCreate: true }
  }

  if (checked.problem !== 'otherConnection') {
    return {
      ...plan,
      message: canonical.legacyRoomBlocked,
      problem: canonicalGroupCreateError({ canonicalGroupProblem: checked.problem }, canonical)
    }
  }

  const elsewhere = [
    ...new Set(
      props.members
        .filter(member => !onCanonicalConnection(route, member))
        .map(member => member.connectionLabel || member.connectionId)
        .filter((label): label is string => Boolean(label))
    )
  ]

  return {
    ...plan,
    message: canonical.legacyRoomElsewhere,
    problem: elsewhere.length ? canonical.otherConnections.replace('{connections}', elsewhere.join(', ')) : ''
  }
}

/** A classic room's earlier messages under the gate: read only and fully inert (no MEDIA:, file or
 *  session resolution, no directive cards; only a public web link opens, on a click). */
function GateEarlierMessages({ room, labels }: { room: GroupChatRoom | undefined; labels: CanonicalGroupMessages }) {
  if (!room?.log?.length) {
    return null
  }

  return (
    <section aria-label={labels.earlierMessages} className="grid gap-2 border-t border-(--ui-stroke-secondary) pt-3">
      <p className="text-xs text-(--ui-text-tertiary)">{labels.earlierMessages}</p>
      {room.log.map((entry, index) => (
        <div className="grid gap-0.5 text-xs" data-selectable-text="true" key={entry.id ?? `${entry.at}:${index}`}>
          <strong className="text-[0.7rem] font-semibold">
            {entry.from.kind === 'user' ? labels.you : entry.from.name}
          </strong>
          {MessageTextContent ? <MessageTextContent media={false} previewOnly text={entry.text} /> : entry.text}
        </div>
      ))}
    </section>
  )
}

function GroupExecutionGate(props: GroupChatWorkspaceProps) {
  const intent = useRef<GroupCreationIntent>({})
  const b = useBots()
  const { t } = useI18n()
  const foreground = useValue(host.state.connectionId)
  const foregroundProfile = useValue(host.state.gatewayProfile)
  const foregroundGateway = useValue(host.state.gateway)
  const connectionId = props.owner?.connectionId ?? foreground
  const profile = props.owner?.profile ?? foregroundProfile
  const gateway = connectionId === foreground ? foregroundGateway : 'open'
  const activationEpoch = useGatewayActivationEpoch()
  const source = JSON.stringify([connectionId, profile, gateway, activationEpoch])
  const [capability, setCapability] = useState<{
    source: string
    mode: GroupExecutionMode
    unavailable: GateUnavailable
  } | null>(null)
  const current = capability?.source === source ? capability : null
  const mode = current ? current.mode : 'checking'
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  // #140805: 'found' means the binding was adopted and the workspace re-renders
  // onto it; only 'missing' (the authority answered, no such room) may offer creation.
  const [lookup, setLookup] = useState<{ source: string; status: GateLookup } | null>(null)
  const [lookupAttempt, setLookupAttempt] = useState(0)
  const [capabilityAttempt, setCapabilityAttempt] = useState(0)
  const classicRoom = useValue($groupChats)[props.group]
  const lookupStatus = lookup?.source === source ? lookup.status : 'pending'
  useEffect(() => {
    if (mode !== 'canonical') {
      return
    }
    let cancelled = false
    setLookup({ source, status: 'pending' })
    setError('')
    const route = { connectionId: connectionId ?? '', profile }
    const origin = props.origin ?? 'name'
    const lookupKey = props.owner
      ? `canonical:${encodeURIComponent(connectionId ?? '')}:${encodeURIComponent(profile)}:${props.owner.roomId}`
      : props.group
    void resolveCanonicalGroup(route, lookupKey, props.owner ? 'key' : origin)
      .then(resolved => {
        if (cancelled) {
          return
        }

        if (resolved) {
          publishCanonicalGroup(route, props.group, resolved, origin)
        } else {
          setLookup({ source, status: 'missing' })
        }
      })
      .catch(e => {
        if (!cancelled) {
          setLookup({ source, status: 'failed' })
          setError(e instanceof Error ? e.message : String(e))
        }
      })

    return () => {
      cancelled = true
    }
  }, [mode, source, props.group, props.origin, lookupAttempt, connectionId, profile, props.owner])
  useEffect(() => {
    let cancelled = false
    setCapability(null)
    setError('')

    if (gateway !== 'open') {
      setCapability({ source, mode: 'unavailable', unavailable: 'unreachable' })

      return
    }

    void canonicalGroupRequest<unknown>({ connectionId: connectionId ?? '', profile }, 'groups.capabilities')
      .then(result => {
        if (!cancelled) {
          setCapability({ source, mode: groupExecutionMode(result), unavailable: gateUnavailable(result) })
        }
      })
      .catch(e => {
        if (!cancelled) {
          setCapability({ source, mode: 'unavailable', unavailable: gateUnavailable(undefined, e) })
          setError(String(e))
        }
      })

    return () => {
      cancelled = true
    }
  }, [connectionId, profile, gateway, source, capabilityAttempt])

  const route = { connectionId: connectionId ?? '', profile }

  const place =
    connectionId === 'local'
      ? b.bot.thisDevice
      : props.members.find(member => member.connectionId === connectionId)?.connectionLabel ||
        connectionId ||
        b.bot.thisDevice

  const plan = groupGatePlan({
    mode,
    unavailable: current?.unavailable ?? 'unreachable',
    lookup: lookupStatus,
    props,
    route,
    canonical: b.canonical,
    open: t.gatewayGroupOpen,
    recorded: groupRoomRecorded(classicRoom),
    updateRequired: b.crossGateway.ownerUpdateRequired(place)
  })

  if (plan.classic) {
    return <DesktopGroupChatWorkspace {...props} />
  }
  const { canCreate } = plan

  return (
    <div className="grid gap-3 p-3">
      <h2>{props.group}</h2>
      <p>{plan.message}</p>
      {plan.problem && <p role="status">{plan.problem}</p>}
      {error && <p role="alert">{error}</p>}
      {plan.retry && (
        <Button
          onClick={() => (plan.retry === 'capability' ? setCapabilityAttempt : setLookupAttempt)(value => value + 1)}
        >
          {t.common.retry}
        </Button>
      )}
      {canCreate && (
        <Button
          disabled={busy}
          onClick={() => {
            const sourceCurrent = groupCreationSource(route, activationEpoch)

            if (!sourceCurrent()) {
              setError(b.canonical.driverUnavailable)

              return
            }

            setBusy(true)
            void createCanonicalGroup(route, props.group, props.members, intent.current)
              .then(({ room }) => {
                refreshGatewayGroupRooms()

                if (sourceCurrent()) {
                  publishCanonicalGroup(route, props.group, { authority: route, room }, props.origin ?? 'name')
                }
              })
              .catch(e => {
                if (sourceCurrent()) {
                  setError(canonicalGroupCreateError(e, b.canonical))
                }
              })
              .finally(() => setBusy(false))
          }}
        >
          {b.canonical.startGatewayGroup}
        </Button>
      )}
      {canonicalGroupKeyRoute(props.group, props.origin ?? 'name') === null && (
        <GateEarlierMessages labels={b.canonical} room={classicRoom} />
      )}
    </div>
  )
}

const THIS_DEVICE = { connectionId: 'local' }

/** A room Desktop itself runs, so its machine is this device. */
function DesktopGroupChatWorkspace(props: GroupChatWorkspaceProps) {
  usePublishedRoomAgent(props, THIS_DEVICE)

  return <LegacyGroupChatWorkspace {...props} />
}

function LegacyGroupChatWorkspace({ group, members, onBack, paneId, visible = true }: GroupChatWorkspaceProps) {
  const { locale } = useI18n()
  const b = useBots()
  const allMeta: Record<string, BotMeta> = useValue($botMeta)
  // A former member's line is labelled from the live roster (renderEntry).
  const liveRoster: RosterRow[] = useValue($lastRoster)

  const room: GroupChatRoom = useValue($groupChats)[group] || { log: [], running: false }

  const composerKey = groupComposerDraftKey(group, room)
  const composerKeyRef = useRef(composerKey)
  const [composerDraft, setComposerDraft] = useState(() => groupComposerDraftSnapshot(composerKey))

  if (composerKeyRef.current !== composerKey) {
    migrateGroupComposerDraft(composerKeyRef.current, composerKey)
    composerKeyRef.current = composerKey
  }

  const updateComposerDraft = (mutate: (draft: GroupComposerDraft) => GroupComposerDraft) => {
    const next = updateGroupComposerDraft(composerKeyRef.current, mutate)
    setComposerDraft(next)

    return next
  }

  const draft = composerDraft.main || ''
  const replyDrafts = composerDraft.replies || {}
  const replyThread = composerDraft.activeReplyThread || null
  const pendingImages = composerDraft.pendingAttachments || {}

  const setDraft = (value: GroupDraftSetter<string>) =>
    updateComposerDraft(current => ({
      ...current,
      main: typeof value === 'function' ? value(current.main || '') : value
    }))

  const setReplyDrafts = (value: GroupDraftSetter<Record<string, string>>) =>
    updateComposerDraft(current => ({
      ...current,
      replies: typeof value === 'function' ? value(current.replies || {}) : value
    }))

  const setReplyThread = (value: GroupDraftSetter<null | string>) =>
    updateComposerDraft(current => ({
      ...current,
      activeReplyThread: typeof value === 'function' ? value(current.activeReplyThread || null) : value
    }))

  const setPendingImages = (value: GroupDraftSetter<Record<string, Attachment[]>>) =>
    updateComposerDraft(current => ({
      ...current,
      pendingAttachments: typeof value === 'function' ? value(current.pendingAttachments || {}) : value
    }))

  // Browser Comment Mode can live in its own Electron pop-out on another
  // monitor. The ordinary composer bus is window-local and this room uses its
  // own New Thread composer anyway, so accept only batches explicitly pinned to
  // THIS room + THIS renderer. Packaged Electron windows use the preload IPC
  // relay; BroadcastChannel stays only as a browser/dev fallback. The protocol
  // strings remain literal here to preserve the plugin fence (Bot Mode imports
  // only the SDK + its own files). A stale route gets no ACK, leaving the
  // annotations intact.
  useEffect(() => {
    if (typeof window === 'undefined') {
      return
    }

    const desktopBridge = window.hermesDesktop?.windowRelay

    const channel =
      !desktopBridge && typeof BroadcastChannel !== 'undefined'
        ? new BroadcastChannel('hermes.desktop.preview-annotate-handoff.v1')
        : null

    if (!desktopBridge && !channel) {
      return
    }

    const send = (payload: unknown) => {
      if (desktopBridge) {
        desktopBridge.send(payload)
      } else {
        channel?.postMessage(payload)
      }
    }

    const onMessage = (data: unknown) => {
      if (!data || typeof data !== 'object') {
        return
      }

      const request = data as {
        count?: unknown
        destination?: { composerKey?: unknown; group?: unknown; kind?: unknown; windowId?: unknown }
        images?: unknown
        prompt?: unknown
        requestId?: unknown
        type?: unknown
      }

      const destination = request.destination
      const sourceWindowId = window.sessionStorage.getItem('hermes.desktop.previewAnnotate.windowId')?.trim()

      if (
        !sourceWindowId ||
        request.type !== 'preview-annotate-handoff' ||
        typeof request.requestId !== 'string' ||
        typeof request.prompt !== 'string' ||
        !Array.isArray(request.images) ||
        destination?.kind !== 'group' ||
        destination.windowId !== sourceWindowId ||
        destination.group !== group ||
        destination.composerKey !== composerKeyRef.current
      ) {
        return
      }

      try {
        const prompt = request.prompt

        const attachments: Attachment[] = request.images
          .filter((image): image is { dataUrl: string; name: string; number?: number } =>
            Boolean(
              image &&
              typeof image === 'object' &&
              typeof (image as { dataUrl?: unknown }).dataUrl === 'string' &&
              typeof (image as { name?: unknown }).name === 'string'
            )
          )
          .map(image => ({ data: image.dataUrl, kind: 'image' as const, name: image.name }))

        const next = updateGroupComposerDraft(composerKeyRef.current, current => ({
          ...current,
          activeReplyThread: null,
          main: current.main.trim() ? `${current.main.trimEnd()}\n\n${prompt}` : prompt,
          pendingAttachments: {
            ...(current.pendingAttachments || {}),
            main: [...(current.pendingAttachments?.main || []), ...attachments]
          }
        }))

        setComposerDraft(next)
        host.notify({
          kind: 'success',
          message: botsText().group.browserCommentsAdded(Number(request.count) || attachments.length, group)
        })
        send({
          ok: true,
          requestId: request.requestId,
          type: 'preview-annotate-handoff-ack'
        })
      } catch (error) {
        send({
          error: error instanceof Error ? error.message : String(error),
          ok: false,
          requestId: request.requestId,
          type: 'preview-annotate-handoff-ack'
        })
      }
    }

    const stopDesktop = desktopBridge?.onMessage(onMessage)
    const onBroadcast = (event: MessageEvent<unknown>) => onMessage(event.data)
    channel?.addEventListener('message', onBroadcast)

    return () => {
      stopDesktop?.()
      channel?.removeEventListener('message', onBroadcast)
      channel?.close()
    }
  }, [composerKey, group])

  const [confirmDisband, setConfirmDisband] = useState(false)
  const [settingsOpen, setSettingsOpen] = useState(false)
  const [memberPickerOpen, setMemberPickerOpen] = useState(false)
  const seatQuestion = useSeatQuestion(() => setMemberPickerOpen(true))
  // Click-to-disambiguate: which log entry is showing its speaker's full
  // @handle (the roster's name-device form when names collide across
  // connections). Naturally every speaker just shows its display name.
  const [revealedSpeaker, setRevealedSpeaker] = useState<null | string>(null)
  // Thread replies retain their own draft; the main composer starts a new topic.
  // Pending image attachments per composer: `null` thread key = the main
  // composer, otherwise the reply box of that thread. Data URLs, already
  // downscaled — they ride the send into every responding member's session.

  // Scroll anchoring (#89835): rooms used to open at scroll position 0 and
  // stay there while replies streamed in. Scroll the bottom sentinel into
  // view on mount and whenever the log grows — but only when the user is
  // already near the bottom, so reading history is never yanked away.
  const bottomSentinelRef = useRef<HTMLDivElement | null>(null)
  const [mainComposerInput, threadReplyInput] = [useRef<HTMLTextAreaElement>(null), useRef<HTMLTextAreaElement>(null)]
  const stickToBottomRef = useRef(true)
  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- tracks live scroll position from a DOM listener, not an atom
  useEffect(() => {
    const sentinel = bottomSentinelRef.current

    if (!sentinel) {
      return
    }

    const viewport = sentinel.closest('[data-slot="scroll-area-viewport"]')

    if (viewport) {
      const onScroll = () => {
        stickToBottomRef.current = viewport.scrollHeight - viewport.scrollTop - viewport.clientHeight < 80
      }

      viewport.addEventListener('scroll', onScroll, {
        passive: true
      })

      return () => viewport.removeEventListener('scroll', onScroll)
    }
  }, [])
  useEffect(() => {
    if (stickToBottomRef.current) {
      bottomSentinelRef.current?.scrollIntoView({
        block: 'end'
      })
    }
  }, [room.log.length, room.running])

  // Retained-pane reopen (#89835 follow-up): a hot-mounted room pane stays
  // mounted while another workspace tab is active, so returning to it never
  // remounts and the mount-time anchor doesn't rerun. Re-anchor on the
  // hidden → visible edge — an explicit reopen, so it overrides a stale
  // read-position and mirrors what a fresh open does.
  const wasVisibleRef = useRef(visible)
  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- previous-value tracker for the hidden → visible edge; lagging a render IS the contract
  useEffect(() => {
    if (visible && !wasVisibleRef.current) {
      stickToBottomRef.current = true
      bottomSentinelRef.current?.scrollIntoView({
        block: 'end'
      })
    }

    wasVisibleRef.current = visible
  }, [visible])
  const imagesFor = (thread: null | string) => pendingImages[thread ?? 'main'] || []

  const addImages = (thread: null | string, picked: Attachment[]) => {
    if (!picked.length) {
      return
    }

    const key = thread ?? 'main'
    setPendingImages(prev => ({
      ...prev,
      [key]: [...(prev[key] || []), ...picked]
    }))
  }

  const removeImage = (thread: null | string, index: number) => {
    const key = thread ?? 'main'
    setPendingImages(prev => ({
      ...prev,
      [key]: (prev[key] || []).filter((_, i) => i !== index)
    }))
  }

  // Ctrl/⌘-V a screenshot (or any file) into any composer in this room.
  const pasteImages = (thread: null | string, event: ClipboardEvent<HTMLTextAreaElement>) => {
    const files = [...(event.clipboardData?.files || [])]

    if (!files.length) {
      return
    }

    event.preventDefault()
    void filesToGroupAttachments(files).then(picked => addImages(thread, picked))
  }

  // Drag & drop anywhere on the room drops into the ACTIVE composer — the
  // open reply box when one owns the composer, else the main (new-thread)
  // composer. Matches the 1:1 chat's drop affordance.
  const [dragOver, setDragOver] = useState(false)

  const dropFiles = (event: DragEvent<HTMLDivElement>) => {
    const files = [...(event.dataTransfer?.files || [])]
    setDragOver(false)

    if (!files.length) {
      return
    }

    event.preventDefault()
    void filesToGroupAttachments(files).then(picked => addImages(replyThread, picked))
  }

  // Collapsible Activity view: collapsed by default — opening it is always an
  // explicit user action, it never steals focus, and it never auto-scrolls.
  const [activityOpen, setActivityOpen] = useState(false)
  // Subscribe: activity rows re-render as turn events land.
  useValue($groupActivity)
  // Pending member questions for THIS room (#90694), oldest first.
  const clarifyAll: Record<string, GroupRoomPrompt> = useValue($groupClarify)

  const roomClarifies = Object.values(clarifyAll || {})
    .filter(entry => entry?.group === group)
    .sort((a, b) => (a.at || 0) - (b.at || 0))

  const availableMembers = members.filter(member => botSourceStatus(member).available).length
  const availabilityLabel = b.group.availableCount(availableMembers, members.length)

  const memberNames = members.map(b => displayName(b, botRosterMeta(b, allMeta))).join(', ') || b.group.noBots

  const header = (
    <RoomHeader
      backLabel="Back"
      onBack={() => (onBack ? onBack() : $groupChatWorkspace.set(null))}
      stopLabel={b.group.stopHint}
      title={
        <LegacyRoomTitle
          availabilityLabel={availabilityLabel}
          countLabel={b.group.memberCount(members.length)}
          group={group}
          image={room.image}
          memberNames={memberNames}
          short={members.length > 0 && availableMembers < members.length}
        />
      }
      trailing={
        <>
          <Tip label={b.group.settingsHint(group)}>
            <Button
              aria-label={b.group.settingsLabel(group)}
              className="shrink-0 text-(--ui-text-tertiary) hover:text-foreground"
              onClick={() => setSettingsOpen(true)}
              size="icon-sm"
              variant="ghost"
            >
              <Codicon name="gear" />
            </Button>
          </Tip>
          <Tip label={b.group.manageMembers}>
            <Button
              aria-label={b.group.manageMembers}
              className="shrink-0 text-(--ui-text-tertiary) hover:text-foreground"
              onClick={() => setMemberPickerOpen(true)}
              size="icon-sm"
              variant="ghost"
            >
              <Codicon name="organization" />
            </Button>
          </Tip>
          <Tip label={b.group.disbandHint(group)}>
            <Button
              aria-label={b.group.disbandLabel(group)}
              className="shrink-0 text-(--ui-text-tertiary) hover:text-destructive"
              onClick={() => setConfirmDisband(true)}
              size="icon-sm"
              variant="ghost"
            >
              <Codicon name="trash" />
            </Button>
          </Tip>
        </>
      }
      working={Boolean(room.running)}
    />
  )

  // Seat from the live sources at send time, not from the painted `members`
  // prop: a roster save that lands between the last paint and Enter was seen
  // (live) to send with the removed Bot still seated. Same derivation the
  // main-tab wrapper paints from; the prop is the fallback when the roster
  // has not been fetched yet.
  const memberDescriptors = () => {
    const seated = groupChatMemberBots(group, $lastRoster.get(), $botMeta.get())

    return (seated.length ? seated : members).map(b => ({
      ...b,
      title: botRosterMeta(b, allMeta)?.title || b.title || ''
    }))
  }

  // Activity disclosure: quiet, collapsed by default. The collapsed row shows
  // the latest event; expanding lists the current run's events newest-first.
  // Events are epoch-tagged, so a superseded run's history drops out of view.
  const activityEvents: GroupActivityEntry[] = currentGroupActivity(group)
  const latestActivity = activityEvents.length ? activityEvents[activityEvents.length - 1] : null
  // A later "settled" event must not hide a member that failed to answer.
  // Successful completion for that member clears its unresolved warning.
  const unresolvedFailures = new Map<string, GroupActivityEntry>()

  for (const event of activityEvents) {
    const key = event.member || ''

    if (event.kind === 'failed' || event.kind === 'timed-out') {
      unresolvedFailures.delete(key)
      unresolvedFailures.set(key, event)
    } else if (event.kind === 'replied' || event.kind === 'passed' || event.kind === 'delivered') {
      unresolvedFailures.delete(key)
    }
  }

  const summaryActivity =
    !room.running && unresolvedFailures.size ? [...unresolvedFailures.values()].at(-1)! : latestActivity

  // #94570 shell rewired onto the real primitive (#91868/#94569): the button
  // must stop the ROUND, not just spray per-member interrupts — without the
  // epoch bump + holds the loop marched on to the next member. Thread scope:
  // the run being stopped is the one the latest activity belongs to.
  const stopRoomRun = async () => {
    await stopGroupThread(group, latestActivity?.thread || null, memberDescriptors())
    host.notify({
      kind: 'success',
      message: b.group.stopped(group)
    })
  }

  const activityPanel = (
    <div className="border-b border-(--ui-stroke-tertiary) px-4" data-room-activity-panel="">
      <div
        className="mx-auto flex w-full max-w-[var(--portal-conversation-column,48rem)] items-center gap-1"
        data-room-activity-inner=""
      >
        <RowButton
          aria-controls={`group-activity:${group}`}
          aria-expanded={activityOpen}
          className="flex min-w-0 flex-1 items-center gap-1.5 px-1 py-1.5 text-left text-xs text-(--ui-text-tertiary) transition-colors hover:text-foreground"
          onClick={() => setActivityOpen(prev => !prev)}
        >
          <Codicon className="shrink-0 text-[0.65rem]" name={activityOpen ? 'chevron-down' : 'chevron-right'} />
          <span className="shrink-0 font-medium">{b.group.activity}</span>
          {summaryActivity ? (
            <span
              className={cn('min-w-0 flex-1 truncate', groupActivityTone(summaryActivity.kind))}
            >{`${groupActivityLabel(summaryActivity, group)} · ${relativeTime(summaryActivity.at, undefined, locale)}`}</span>
          ) : null}
        </RowButton>
        {room.running ? (
          <Tip label={b.group.stopHint}>
            <Button
              className="shrink-0 text-(--ui-accent)"
              onClick={() => void stopRoomRun()}
              size="xs"
              variant="ghost"
            >
              <Codicon name="debug-stop" />
              {b.group.stop}
            </Button>
          </Tip>
        ) : null}
      </div>
      {activityOpen ? (
        <div
          className="mx-auto grid w-full max-w-[var(--portal-conversation-column,48rem)] gap-0.5 px-2.5 pb-1.5"
          data-room-activity-inner=""
          id={`group-activity:${group}`}
        >
          {activityEvents.length ? (
            [...activityEvents].reverse().map((event, i) => (
              <div className="flex items-center gap-1.5 text-[0.7rem]" key={`${event.at}:${i}`}>
                <Codicon
                  className={cn('shrink-0 text-[0.65rem]', groupActivityTone(event.kind))}
                  name={GROUP_ACTIVITY_GLYPHS[event.kind] || 'circle-outline'}
                />
                <span className={cn('min-w-0 flex-1 truncate', groupActivityTone(event.kind))}>
                  {groupActivityLabel(event, group)}
                </span>
                <span className="shrink-0 text-[0.625rem] text-(--ui-text-quaternary)">
                  {relativeTime(event.at, undefined, locale)}
                </span>
                {room.running && event.kind === 'working' ? (
                  <Tip label={b.group.stopHint}>
                    <Button
                      className="shrink-0 text-(--ui-accent)"
                      onClick={() => void stopRoomRun()}
                      size="micro"
                      variant="ghost"
                    >
                      <Codicon name="debug-stop" />
                      {b.group.stop}
                    </Button>
                  </Tip>
                ) : null}
              </div>
            ))
          ) : (
            <div className="px-0.5 pb-0.5 text-[0.625rem] text-(--ui-text-quaternary)">{b.group.noActivityYet}</div>
          )}
        </div>
      ) : null}
    </div>
  )

  const submit = () => {
    const text = draft.trim()
    const images = imagesFor(null)

    if ((!text && !images.length) || seatQuestion.holds(memberDescriptors(), text, submit)) {
      return
    }

    const before = groupComposerDraftSnapshot(composerKeyRef.current)

    const cleared = updateComposerDraft(current => ({
      ...current,
      main: '',
      pendingAttachments: {
        ...(current.pendingAttachments || {}),
        main: []
      }
    }))

    // Main composer = START A NEW THREAD with the whole group (Slack shape).
    // Full descriptors ride into the turn loop: remote members keep their
    // connection fields so their turns route to their own machines.
    const minted = sendToGroupChat(group, memberDescriptors(), text, null, images)

    if (!minted) {
      const restored = restoreGroupComposerDraft(composerKeyRef.current, cleared.revision, before)

      if (restored) {
        setComposerDraft(restored)
      }
    }
  }

  const submitReply = (thread: string) => {
    const text = (replyDrafts[thread] || '').trim()
    const images = imagesFor(thread)

    if (
      (!text && !images.length) ||
      seatQuestion.holds(memberDescriptors(), text, () => submitReply(thread), { group, thread })
    ) {
      return
    }

    const before = groupComposerDraftSnapshot(composerKeyRef.current)

    const cleared = updateComposerDraft(current => ({
      ...current,
      pendingAttachments: {
        ...(current.pendingAttachments || {}),
        [thread]: []
      },
      replies: {
        ...(current.replies || {}),
        [thread]: ''
      }
    }))

    // Reply box = CONTINUE this thread; the member turns it triggers are
    // scoped to it.
    const sent = sendToGroupChat(group, memberDescriptors(), text, thread, images)

    if (!sent) {
      const restored = restoreGroupComposerDraft(composerKeyRef.current, cleared.revision, before)

      if (restored) {
        setComposerDraft(restored)
      }
    }
  }

  /** Pending-attachment chips + the picker for one composer (thread = null →
   *  main). Image chips preview the pixels; PDFs/files show a type icon.
   *  X removes it. */
  const attachmentRow = (thread: null | string) => {
    const images = imagesFor(thread)

    if (!images.length) {
      return null
    }

    return (
      <div className="flex flex-wrap items-center gap-1.5 px-1 pb-1">
        {images.map((img, index) => (
          <div
            className="flex items-center gap-1 rounded-md border border-(--ui-stroke-secondary) bg-(--ui-bg-secondary) px-1 py-0.5"
            key={`${img.name || 'img'}:${index}`}
          >
            {img.kind === 'pdf' || img.kind === 'file' ? (
              <Codicon
                className="text-[0.9rem] text-(--ui-text-tertiary)"
                name={img.kind === 'pdf' ? 'file-pdf' : 'file'}
              />
            ) : (
              <img alt="" className="size-6 rounded object-cover" src={img.data} />
            )}
            <span className="max-w-32 truncate text-[0.65rem] text-(--ui-text-tertiary)">{img.name || 'image'}</span>
            <Tip label={b.group.removeAttachment}>
              <Button
                aria-label={b.group.removeAttachment}
                onClick={() => removeImage(thread, index)}
                size="icon-xs"
                variant="ghost"
              >
                <Codicon name="close" />
              </Button>
            </Tip>
          </div>
        ))}
      </div>
    )
  }

  const attachButton = (thread: null | string) => (
    <Tip label={b.group.attachHint}>
      <Button
        aria-label={b.group.attachHint}
        className="shrink-0 text-(--ui-text-tertiary) hover:text-foreground"
        onClick={() => void pickGroupAttachments().then(picked => addImages(thread, picked))}
        size="sm"
        type="button"
        variant="ghost"
      >
        <Codicon name="attach" />
      </Button>
    </Tip>
  )

  // #91359: recognized @mentions render as inline references; recomputed
  // when the roster or the translated tooltip labels change.
  const mentionComponents = useMemo(() => groupMentionComponents(members, b.group), [members, b.group])
  const mentionText = useMemo(() => groupMentionText(members, b.group), [members, b.group])

  // #89883: answer ONE bot from its message. Seeds `@tag ` into the composer
  // that owns this entry's thread — the open reply box when it is this
  // thread's, else the main composer — so parseGroupChatMentions routes the
  // next turn to that member only. Insert-only: the user still sends. The tag
  // is owner-qualified when a same-named twin shares the friendly form.
  const replyMentionTag = (entry: GroupMessage, member: GroupMember | null) =>
    groupReplyMentionTag(member || { name: entry.from.name }, members)

  const replyToMember = (entry: GroupMessage, member: GroupMember | null) => {
    const tag = replyMentionTag(entry, member)

    if (!tag) {
      return
    }

    const seed = (current: string) =>
      current.includes(`@${tag}`) ? current : `@${tag} ${current}`.replace(/\s+$/, ' ')

    const thread = groupThreadOf(entry)
    const inThread = replyThread === thread
    focusComposerEnd(inThread ? threadReplyInput : mainComposerInput)

    if (inThread) {
      setReplyDrafts(prev => ({ ...prev, [thread]: seed(prev[thread] || '') }))
    } else {
      setDraft(seed)
    }
  }

  // Same appearance pipeline as the roster: custom image/pet, else the deterministic shape+color face.
  const speakerFace = (name: string, meta: BotMeta | null | undefined) => {
    const appearance = botAppearance(name, meta)
    const image = appearance.image ?? null

    return (
      <BotBadge
        color={avatarColor(appearance.color, name)}
        image={image && !isBackfilledFacePng(image) ? image : null}
        name={name}
        shape={appearance.shape}
        size={ROOM_AVATAR_SIZE}
      />
    )
  }

  // One log entry, rendered exactly as before conversation folding existed.
  const renderEntry = (entry: GroupMessage, index: number) => {
    const isUser = entry.from.kind === 'user'
    const meta = groupTranscriptSpeakerMeta(entry, members, allMeta, liveRoster)

    // Match this speaker back to its member descriptor so display
    // names and disambiguating handles come from the roster (the
    // primary "default" profile renders as Hermes, remote dupes
    // carry their @name-device handle); a former member as its own machine names it.
    const speaker = groupTranscriptSpeaker(entry, members, liveRoster)
    const member = members.find(bot => bot === speaker) ?? null

    const display = isUser || !speaker ? b.group.you : displayName(speaker, meta)

    const entryKey = `${entry.at}:${index}`
    const revealed = !isUser && revealedSpeaker === entryKey

    // Clicked: append the gateway name so same-named agents on
    // two connections are tellable apart on demand.
    const label = isUser
      ? b.group.you
      : revealed
        ? `${display}${entry.from.source ? `-${entry.from.source}` : ''} (@${botHandle(entry.from.name, member || undefined)})`
        : display

    // Speaker avatar: same appearance pipeline as the roster (speakerFace).
    // Source-qualified speakers use owner-aware botRosterMeta (#96432).
    // The user's own lines carry no avatar.
    const actions =
      entry.text.trim() || !isUser ? (
        <>
          {isUser ? null : (
            <Tip label={b.group.replyTo(`@${replyMentionTag(entry, member)}`)}>
              <Button
                aria-label={b.group.replyTo(display)}
                className="text-(--ui-text-tertiary) hover:text-foreground"
                onClick={() => replyToMember(entry, member)}
                size="icon"
                variant="ghost"
              >
                <Codicon name="reply" />
              </Button>
            </Tip>
          )}
          {entry.text.trim() ? (
            <CopyButton appearance="icon" buttonSize="icon" stopPropagation text={entry.text} />
          ) : null}
        </>
      ) : undefined

    const author = isUser ? (
      label
    ) : (
      <Tip label={revealed ? b.group.hideHandle : b.group.showHandle}>
        <Button
          className="text-left text-[0.8125rem] font-semibold text-foreground"
          onClick={() => setRevealedSpeaker(revealed ? null : entryKey)}
          size="inline"
          variant="text"
        >
          {label}
        </Button>
      </Tip>
    )

    return (
      <RoomMessage
        actions={actions}
        author={author}
        avatar={isUser ? undefined : speakerFace(entry.from.name, meta)}
        isUser={isUser}
        key={entryKey}
        text={entry.text}
        timestampMs={entry.at}
      >
        <div
          className="min-w-0 [&_pre]:whitespace-pre-wrap [&_pre]:wrap-anywhere" // The app shell sets user-select: none globally; message bodies opt
          // back in so drag-select and ⌘C work in group chat logs.
          data-selectable-text="true"
          data-slot="group-chat-message-content"
        >
          {MessageTextContent ? (
            <MessageTextContent
              decorateText={mentionText}
              media={!member?.remoteSource}
              owner={groupMessageOwner(entry, members, liveRoster)}
              text={entry.text}
            />
          ) : Streamdown ? (
            <Streamdown components={mentionComponents}>{entry.text}</Streamdown>
          ) : (
            entry.text
          )}
        </div>
        {/* User attachments: what every responding bot was */
        /* shown — image previews, or a named chip for */
        /* PDFs/files. */}
        {Array.isArray(entry.images) && entry.images.length ? (
          <div className="mt-1 flex flex-wrap items-center gap-1.5">
            {entry.images.map((img, imgIndex) =>
              img.kind === 'pdf' || img.kind === 'file' ? (
                <div
                  className="flex items-center gap-1 rounded-md border border-(--ui-stroke-secondary) px-1.5 py-1 text-[0.65rem] text-(--ui-text-tertiary)"
                  key={`${entryKey}:img:${imgIndex}`}
                  title={img.name || 'attached file'}
                >
                  <Codicon className="text-[0.8rem]" name={img.kind === 'pdf' ? 'file-pdf' : 'file'} />
                  <span className="max-w-48 truncate">{img.name || 'attached file'}</span>
                </div>
              ) : (
                <img
                  alt={img.name || 'attached image'}
                  className="max-h-40 max-w-60 rounded-md border border-(--ui-stroke-secondary) object-contain"
                  key={`${entryKey}:img:${imgIndex}`}
                  src={img.data}
                  title={img.name || 'attached image'}
                />
              )
            )}
          </div>
        ) : null}
      </RoomMessage>
    )
  }

  // The public room is one arrival-ordered conversation. Thread ids scope
  // replies and prompts, not visibility: a newer topic must never hide a
  // member's completed answer or move it ahead of intervening messages.
  const threadEnds = new Map<string, number>()
  room.log.forEach((entry, index) => threadEnds.set(groupThreadOf(entry), index))
  const logChildren: ReactNode[] = []
  room.log.forEach((entry, index) => {
    logChildren.push(renderEntry(entry, index))
    const id = groupThreadOf(entry)

    if (threadEnds.get(id) !== index) {
      return
    }

    // Reply-in-thread: the newest thread's continuation ALSO lives here, so
    // the main composer below can stay "new thread" without ambiguity.
    logChildren.push(
      replyThread === id ? (
        <form
          className="grid gap-0 px-2 pb-1"
          key={`replybox:${id}`}
          onSubmit={event => {
            event.preventDefault()
            submitReply(id)
          }}
        >
          {attachmentRow(id)}
          <div className="flex items-center gap-1.5">
            <GroupMentionInput
              aria-label={b.group.replyInThread}
              autoFocus
              members={members}
              onChange={text =>
                setReplyDrafts(prev => ({
                  ...prev,
                  [id]: text
                }))
              }
              onPaste={event => pasteImages(id, event)}
              onSubmitDraft={() => submitReply(id)}
              placeholder={b.group.replyInThreadPlaceholder}
              ref={threadReplyInput}
              value={replyDrafts[id] || ''}
            />
            {attachButton(id)}
            <Button disabled={!(replyDrafts[id] || '').trim() && !imagesFor(id).length} size="sm" type="submit">
              {b.group.reply}
            </Button>
          </div>
        </form>
      ) : (
        <Button
          className="w-fit px-2 pb-1 text-left text-[0.65rem] text-(--ui-accent) transition-colors"
          key={`replylink:${id}`}
          onClick={() => setReplyThread(id)}
          size="inline"
          variant="link"
        >
          {b.group.replyInThread}
        </Button>
      )
    )
  })

  return (
    <div
      className="relative flex h-full flex-col"
      data-preview-annotate-composer-key={composerKey}
      data-preview-annotate-destination="group"
      data-preview-annotate-group={group}
      data-preview-annotate-owner-key={groupWorkspaceOwnerKey(group)}
      data-preview-annotate-pane={paneId}
      data-room-surface=""
      onDragLeave={event => {
        // Only clear when leaving the room container itself, not when the
        // cursor moves between its children. React types relatedTarget as a
        // bare EventTarget; on a drag it is always an element or null.
        if (!event.currentTarget.contains(event.relatedTarget as Node | null)) {
          setDragOver(false)
        }
      }}
      onDragOver={event => {
        if ([...(event.dataTransfer?.types || [])].includes('Files')) {
          event.preventDefault()
          setDragOver(true)
        }
      }}
      onDrop={dropFiles}
    >
      {dragOver ? (
        <div
          className="pointer-events-none absolute inset-0 z-40 flex items-center justify-center border-2 border-dashed border-(--ui-accent) text-sm font-medium text-(--ui-accent)"
          key={'dropzone'}
        >
          {replyThread ? b.group.dropToThread : b.group.dropToRoom}
        </div>
      ) : null}
      {header}
      <GroupHoldStatus
        holds={room.holds}
        memberLabel={member => displayName(member, botRosterMeta(member, allMeta))}
        members={members}
      />
      {activityPanel}
      <div className="flex min-h-0 flex-1 flex-col overflow-y-auto overscroll-contain px-4" data-room-transcript="">
        {/* minmax(0,1fr): an implicit grid track is min-content sized, so one */}
        {/* unbreakable code line widened every entry to its own width and the */}
        {/* log scrolled sideways as a whole instead of the code block (#91878). */}
        {/* mt-auto anchors a short room on the composer, like a chat thread. */}
        <div
          className="mx-auto mt-auto grid w-full max-w-[var(--portal-conversation-column,48rem)] grid-cols-[minmax(0,1fr)] gap-1.5 py-5"
          data-room-transcript-column=""
        >
          {room.log.length
            ? logChildren
            : [
                <div className="px-2 py-4 text-center text-xs text-(--ui-text-tertiary)" key={'empty'}>
                  {b.group.composerPlaceholder}
                </div>
              ]}
          {roomClarifies.map(entry => (
            <GroupClarifyCard
              entry={entry}
              key={`clarify:${entry.thread || 'legacy'}:${entry.memberKey}:${entry.requestId}`}
              members={members}
            />
          ))}
          <LegacyWorkingRow
            activity={activityEvents}
            avatar={(turn: GroupMember) => speakerFace(turn.name, botRosterMeta(turn, allMeta))}
            clarifying={roomClarifies.length > 0}
            key={'working'}
            labels={{ roomWorking: b.group.roomWorking, waitingForAnswer: b.group.waitingForAnswer }}
            nameOf={(turn: GroupMember) => displayName(turn, botRosterMeta(turn, allMeta))}
            running={Boolean(room.running)}
            turn={room.turn}
          />
          {/* Scroll anchor (#89835): rooms opened at scroll position 0, mid- */
          /* history. The effect below scrolls this sentinel into view on */
          /* mount and on log growth — unless the user has scrolled up. */}
          <div aria-hidden key={'bottom-sentinel'} ref={bottomSentinelRef} />
        </div>
      </div>
      <div className="px-4">
        <RoomComposer
          above={attachmentRow(null)}
          attach={<div className={ROOM_COMPOSER_AREAS.button}>{attachButton(null)}</div>}
          canSend={Boolean(draft.trim() || imagesFor(null).length)}
          className="mx-auto w-full max-w-[var(--portal-conversation-column,48rem)]"
          onSubmit={submit}
          sendLabel={b.group.newThread}
        >
          <GroupMentionInput
            aria-label={b.group.messageRoom(group)}
            className={ROOM_COMPOSER_INPUT_CLASS}
            members={members}
            onChange={setDraft}
            onPaste={event => pasteImages(null, event)}
            onSubmitDraft={submit}
            placeholder={b.group.newThreadPlaceholder(group)}
            ref={mainComposerInput}
            value={draft}
          />
        </RoomComposer>
      </div>
      <GroupChatSettingsDialog
        group={group}
        members={members}
        onClose={() => setSettingsOpen(false)}
        onManageMembers={() => setMemberPickerOpen(true)}
        open={settingsOpen}
      />
      <GroupMemberPicker
        group={group}
        members={members}
        onClose={() => setMemberPickerOpen(false)}
        open={memberPickerOpen}
      />
      {seatQuestion.dialog}
      <ConfirmDialog
        busyLabel={b.group.disbanding}
        confirmLabel={b.group.disbandAction}
        description={
          /* New rooms title member sessions by roomId, legacy rooms by name — */
          /* so the copy names the concept, not a literal session title. The */
          /* name is bolded mid-sentence, so the copy splits around it and the */
          /* prefix goes empty where the name leads (core's deleteDesc* shape). */
          <span>
            {b.group.disbandDescPrefix}
            <span className="font-medium text-foreground">{group}</span>
            {b.group.disbandDescSuffix(members.length)}
          </span>
        }
        destructive
        doneLabel={b.group.disbandDone}
        onClose={() => setConfirmDisband(false)}
        onConfirm={async () => {
          clearGroupComposerDraft(composerKeyRef.current)
          await disbandGroupChat(group, members)
          host.notify({
            kind: 'success',
            message: b.group.disbanded(group)
          })
        }}
        open={confirmDisband}
        title={b.group.disbandTitle}
      />
    </div>
  )
}

/** A room kept on this Desktop is keyed by its name. Renamed in another window or on another machine, its
 *  record moves away from under the open tab, which then follows as after a rename here. */
function useFollowRename(group: string, roomId: null | string | undefined, visible: boolean) {
  const rooms: Record<string, GroupChatRoom> = useValue($groupChats)

  useEffect(() => {
    if (!roomId || rooms[group] || !visible || renamingHere.has(group)) {
      return
    }

    const next = Object.keys(rooms).find(name => rooms[name].roomId === roomId && !rooms[name].tombstone)

    if (next && !gatewayGroupEngine(rooms[next]).engine) {
      closeGroupChatMainTab(group)
      openGroupChat(next, 'name')
    }
  }, [group, roomId, rooms, visible])
}

/** Main-window wrapper: seats the member roster reactively (live roster +
 *  bot meta + the room's stored cross-connection descriptors) so the room
 *  keeps working as members change while the tab is open. Also subscribes to
 *  this pane's visibility (feature-detected host.paneVisibility): retained
 *  panes stay mounted while hidden, so the workspace needs the hidden →
 *  visible edge to re-anchor its log to the bottom (#89835 follow-up). */
interface GroupChatMainViewProps {
  group: string
  origin: CanonicalGroupOrigin
  roomId?: null | string
}

function GroupChatMainView({ group, origin, roomId }: GroupChatMainViewProps) {
  const allMeta = useValue($botMeta)
  // Subscribe: membership changes ride bot meta AND the room record.
  const rooms = useValue($groupChats)
  const roster = useValue($lastRoster)
  const members = groupChatMemberBots(group, roster, allMeta, rooms)

  const paneId = `plugin-workspace:${ID}:group:${slugifyProfileName(group)}`

  // Older SDKs have no paneVisibility: fall back to an always-visible atom so
  // the hook order stays stable and behavior matches the previous build.
  const $visible = useMemo(
    () => (typeof host.paneVisibility === 'function' ? host.paneVisibility(paneId) : atom(true)),
    [paneId]
  )

  const visible = useValue($visible)
  useFollowRename(group, roomId, visible)

  return (
    <GroupChatWorkspace
      group={group}
      inMainTab
      members={members}
      onBack={() => closeGroupChatMainTab(group)}
      origin={origin}
      paneId={paneId}
      visible={visible}
    />
  )
}

/** Open a group chat the Discord way: a tab taking over the MAIN chat window
 *  (host.openWorkspace, newer desktops), falling back to the in-panel room
 *  view on desktops whose SDK predates the main-area door.
 *
 *  Ordering matters (#89788 follow-up): the main tab must be RECORDED before
 *  the selection atom is set. Setting the atom first opened a window where
 *  BotsPane rendered with a selected group and an empty tab map — the
 *  in-pane fallback painted alongside the main tab, and because the map
 *  write itself repaints nothing, the duplicate stuck until an unrelated
 *  re-render. */
export function openGroupChat(group: string, origin: CanonicalGroupOrigin): void {
  // A room selection supersedes any bot-open transition still hydrating.
  // The in-flight host navigation may complete underneath this workspace,
  // but it may not later close or visually steal the room the user chose.
  bumpBotOpenGeneration()
  $groupNeedsYou.set({
    ...$groupNeedsYou.get(),
    [group]: false
  })
  recordGroupOpenOrigin(group, origin)
  const ownerKey = groupWorkspaceOwnerKey(group)
  setBotsWorkspaceOwner(ownerKey, null, botsText().group.startInComposer())
  // #93813: what reached the members' room sessions while nobody drove them
  // (a Bot posting reports into its own session, a CLI resume) is posted as
  // the room opens, not only once the room next drives that member.
  void sweepExternalGroupWrites(group, groupChatMemberBots(group, $lastRoster.get(), $botMeta.get()))

  if (typeof host.openWorkspace === 'function') {
    try {
      const route = { connectionId: host.state.connectionId.get() ?? '', profile: host.state.gatewayProfile.get() }
      const title = canonicalGroupBindingFor($canonicalGroupBindings.get(), route, group, origin)?.roomName || group
      const roomId = $groupChats.get()[group]?.roomId

      const close = host.openWorkspace(`${ID}:group:${slugifyProfileName(group)}`, {
        approvalScope: 'per-profile',
        conversation: true,
        title,
        minWidth: '24rem',
        render: () => <GroupChatMainView group={group} origin={origin} roomId={roomId} />,
        onClose: () => {
          dropGroupMainTab(group)

          if ($groupChatWorkspace.get() === group) {
            $groupChatWorkspace.set(null)
          }
        }
      })

      recordGroupMainTab(group, close)
      // Tab ownership is on record — the atom now only drives the roster
      // highlight; shouldRenderGroupChatInPane stays false throughout.
      $groupChatWorkspace.set(group)

      return
    } catch {
      // Fall through to the in-panel room below.
    }
  }

  // No main-window door (older desktop) or it threw: select the group so
  // the in-panel room renders as the fallback surface.
  $groupChatWorkspace.set(group)
}
