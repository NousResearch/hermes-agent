import {
  Button,
  Checkbox,
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
  randomUuid,
  SearchField,
  useI18n,
  useValue
} from '@hermes/plugin-sdk'
import { useEffect, useRef, useState } from 'react'

import { type GroupMethods, groupSeatableProfiles } from './canonical-group-capabilities'
import { agentMemberName } from './canonical-group-names'
import {
  type CanonicalGroupBinding,
  canonicalGroupRequest,
  canonicalLocalGroupMember,
  type CanonicalRoom,
  type CanonicalRoomMember,
  onCanonicalConnection
} from './canonical-groups'
import { $botMeta, $lastRoster } from './data'
import { GROUP_CHAT_MAX_MEMBERS } from './group-chat'
import { groupReasonText } from './group-reason-text'
import { RoomBotAvatar } from './group-room-avatar'
import { useBots } from './i18n'
import { displayName } from './labels'
import { botRosterMeta } from './routing'

interface Candidate {
  member: CanonicalRoomMember
  label: string
  conflict?: true
  unavailable?: true
}

interface EditorProps {
  binding: CanonicalGroupBinding
  onClose: () => void
  onSaved: () => Promise<void>
  returnFocus?: HTMLElement | null
  room: CanonicalRoom
  roomBusy?: boolean
}

export function useCanonicalGroupMemberEditor({
  binding,
  methods,
  onSaved,
  room,
  roomBusy,
  visible
}: {
  binding: CanonicalGroupBinding
  methods: GroupMethods
  onSaved: EditorProps['onSaved']
  room?: CanonicalRoom
  roomBusy: boolean
  visible: boolean
}) {
  const [editor, setEditor] = useState<{ visible: boolean; draft?: { room: CanonicalRoom; trigger: HTMLElement } }>({
    visible
  })

  if (editor.visible !== visible) {
    setEditor({ visible })
  }

  const openMembers =
    visible && methods?.has('groups.members.update') && room?.revision !== undefined
      ? (trigger: HTMLElement) => setEditor({ visible, draft: { room, trigger } })
      : undefined

  const { draft } = editor

  const memberEditor =
    draft && visible ? (
      <CanonicalGroupMemberEditor
        binding={binding}
        onClose={() => setEditor(current => (current.draft === draft ? { visible } : current))}
        onSaved={onSaved}
        returnFocus={draft.trigger}
        room={draft.room}
        roomBusy={roomBusy}
      />
    ) : null

  return { memberEditor, openMembers }
}

// Saved seats keep their exact wire descriptors independently of roster availability; live Bots join as
// candidates or name conflicts.
function memberCandidates({
  bots,
  connectionId,
  meta,
  picked,
  room,
  roster,
  seatable,
  selected
}: {
  bots: Parameters<typeof canonicalLocalGroupMember>[0][]
  connectionId: string
  meta: Parameters<typeof botRosterMeta>[1]
  picked: ReadonlyMap<string, Candidate>
  room: CanonicalRoom
  roster: Parameters<typeof agentMemberName>[3]
  seatable: Set<string> | null
  selected: ReadonlySet<string>
}) {
  const candidates = new Map<string, Candidate>(
    room.members.map(member => [
      member.member_id,
      {
        member,
        label:
          agentMemberName(connectionId, member, meta, roster) ||
          member.display_name ||
          displayName({ name: member.profile })
      }
    ])
  )

  const seatedLocally = new Map(
    room.members.filter(member => member.target?.kind !== 'peer').map(member => [member.profile, member.member_id])
  )
  const occupiedIds = new Set(room.members.map(member => member.member_id.toLowerCase()))
  const occupiedHandles = new Set(room.members.map(member => member.handle.toLowerCase()))
  const conflicts: Candidate[] = []

  for (const bot of bots) {
    const entry = canonicalLocalGroupMember(bot)
    const seatedId = seatedLocally.get(entry.profile)
    const label = displayName(bot, botRosterMeta(bot, meta))

    if (seatedId !== undefined) {
      candidates.get(seatedId)!.label = label
    } else if (seatable?.has(entry.profile)) {
      if (occupiedIds.has(entry.member_id.toLowerCase()) || occupiedHandles.has(entry.handle.toLowerCase())) {
        conflicts.push({ member: entry, label, conflict: true })
      } else {
        candidates.set(entry.member_id, { member: entry, label })
      }
    }
  }

  // A checked Bot that left the live candidates stays checked and blocks Save until it returns or is unchecked.
  for (const [id, pick] of picked) {
    if (selected.has(id) && !candidates.has(id)) {
      candidates.set(id, { ...pick, unavailable: true })
    }
  }

  return { candidates, conflicts }
}

export function CanonicalGroupMemberEditor({
  binding,
  onClose,
  onSaved,
  returnFocus,
  room,
  roomBusy = false
}: EditorProps) {
  const { t } = useI18n()
  const { canonical, group } = useBots()
  // Add candidates follow the live roster: a restored room can open the dialog before the Bots load.
  const roster = useValue($lastRoster)
  const bots = roster.filter(bot => !bot.ghost && onCanonicalConnection(binding, bot))
  const meta = useValue($botMeta)
  const [seatable, setSeatable] = useState<Set<string> | null>(null)
  const [loadFailed, setLoadFailed] = useState(false)
  const [attempt, setAttempt] = useState(0)
  const [query, setQuery] = useState('')
  const [selected, setSelected] = useState(() => new Set(room.members.map(member => member.member_id)))
  // What each newly checked Bot looked like when picked, so a roster refresh cannot drop it from the selection.
  const [picked, setPicked] = useState<ReadonlyMap<string, Candidate>>(() => new Map())
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState('')
  const intent = useRef<{ key: string; id: string } | null>(null)

  useEffect(() => {
    let open = true
    void canonicalGroupRequest(binding, 'groups.capabilities').then(
      result => {
        if (!open) {
          return
        }
        const profiles = groupSeatableProfiles(result)
        setSeatable(profiles)
        setLoadFailed(profiles === null)
      },
      () => {
        if (open) {
          setLoadFailed(true)
        }
      }
    )

    return () => {
      open = false
    }
  }, [binding, attempt])

  const { candidates, conflicts } = memberCandidates({
    bots,
    connectionId: binding.connectionId,
    meta,
    picked,
    room,
    roster,
    seatable,
    selected
  })
  const unavailable = [...candidates.values()].some(entry => entry.unavailable && selected.has(entry.member.member_id))
  const matches = query.trim().toLowerCase()

  const visible = [...candidates.values(), ...conflicts].filter(
    ({ label, member }) => label.toLowerCase().includes(matches) || `@${member.handle.toLowerCase()}`.includes(matches)
  )

  const members = [...candidates.values()].map(({ member }) => member).filter(member => selected.has(member.member_id))
  const changed =
    members.length !== room.members.length || members.some((member, index) => member !== room.members[index])
  const canSave =
    !roomBusy && !saving && !unavailable && members.length >= 2 && members.length <= GROUP_CHAT_MAX_MEMBERS && changed

  async function save() {
    if (!canSave) {
      return
    }
    setError('')
    setSaving(true)
    const key = JSON.stringify(members)

    if (intent.current?.key !== key) {
      intent.current = { key, id: randomUuid() }
    }

    try {
      await canonicalGroupRequest(binding, 'groups.members.update', {
        room_id: binding.roomId,
        event_id: intent.current.id,
        expected_revision: room.revision,
        members
      })
    } catch (failure) {
      const refusal = failure as { data?: { reason?: unknown; detail?: unknown }; message?: unknown } | null
      const detail = refusal?.data?.detail
      const message = refusal?.message
      const reason = refusal?.data?.reason ?? message
      const text = groupReasonText(
        typeof detail === 'string' ? detail : typeof message === 'string' ? message : undefined,
        canonical
      )

      setError(
        reason === 'runtime_coordination_required'
          ? canonical.driverUnavailable
          : reason === 'room_membership_busy'
            ? group.memberEditBusy
            : text || group.memberEditFailed
      )
      setSaving(false)

      return
    }

    onClose()
    void onSaved().catch(() => undefined)
  }

  return (
    <Dialog
      onOpenChange={open => {
        if (!open && !saving) {
          onClose()
        }
      }}
      open
    >
      <DialogContent
        className="max-w-md"
        onCloseAutoFocus={event => {
          if (!returnFocus?.isConnected) {
            return
          }
          event.preventDefault()
          returnFocus.focus()
        }}
      >
        <DialogHeader>
          <DialogTitle>{group.manageMembers}</DialogTitle>
          <DialogDescription>{group.manageMembersDesc(GROUP_CHAT_MAX_MEMBERS, room.name)}</DialogDescription>
        </DialogHeader>
        {roomBusy && (
          <p className="text-xs text-(--ui-text-secondary)" role="status">
            {group.memberEditBusy}
          </p>
        )}
        <SearchField
          aria-label={group.searchToAdd}
          containerClassName="w-full"
          inputClassName="w-full"
          onChange={setQuery}
          placeholder={group.searchToAddPlaceholder}
          value={query}
        />
        <div className="grid max-h-[min(18rem,42dvh)] gap-0.5 overflow-y-auto overscroll-contain">
          {visible.map(({ conflict, label, member, unavailable: gone }) => {
            const checked = !conflict && selected.has(member.member_id)
            const remote = member.target?.kind === 'peer'

            return (
              <label
                className="flex min-w-0 items-center gap-2 rounded-md px-2 py-1.5 hover:bg-(--chrome-action-hover)"
                key={`${conflict ? 'unavailable' : 'seat'}:${member.member_id}`}
              >
                <RoomBotAvatar
                  connectionId={binding.connectionId}
                  member={member}
                  name={remote ? member.handle : member.profile}
                  size={24}
                />
                <span className="min-w-0 flex-1">
                  <span className="block truncate text-xs font-medium text-foreground">{label}</span>
                  <span className="block truncate text-xs text-(--ui-text-tertiary)">@{member.handle}</span>
                  {remote && (
                    <span className="block text-xs text-(--ui-text-secondary)">{group.remoteMemberLocked}</span>
                  )}
                  {conflict && (
                    <span className="block text-xs text-(--ui-text-secondary)">{group.memberNameConflict}</span>
                  )}
                  {gone && <span className="block text-xs text-(--ui-text-secondary)">{group.memberUnavailable}</span>}
                </span>
                <Checkbox
                  aria-label={`${label} (@${member.handle})`}
                  checked={checked}
                  disabled={
                    roomBusy || saving || remote || conflict || (!checked && members.length >= GROUP_CHAT_MAX_MEMBERS)
                  }
                  onCheckedChange={value => {
                    if (value === true && !gone) {
                      setPicked(current => new Map(current).set(member.member_id, { label, member }))
                    }
                    setSelected(current => {
                      const next = new Set(current)

                      if (value === true) {
                        next.add(member.member_id)
                      } else {
                        next.delete(member.member_id)
                      }

                      return next
                    })
                  }}
                />
              </label>
            )
          })}
          {!visible.length && seatable !== null && (
            <p className="px-2 py-3 text-center text-xs text-(--ui-text-secondary)">
              {group.noBotsMatch(query.trim())}
            </p>
          )}
        </div>
        {loadFailed ? (
          <div className="flex items-center gap-2">
            <p className="text-xs text-(--ui-text-secondary)" role="status">
              {canonical.driverUnavailable}
            </p>
            <Button
              onClick={() => {
                setLoadFailed(false)
                setAttempt(value => value + 1)
              }}
              size="xs"
              variant="secondary"
            >
              {t.common.retry}
            </Button>
          </div>
        ) : (
          seatable === null && (
            <p className="text-xs text-(--ui-text-secondary)" role="status">
              {t.common.loading}
            </p>
          )
        )}
        {error && (
          <p className="text-sm text-destructive" role="alert">
            {error}
          </p>
        )}
        <DialogFooter className="items-center">
          <p aria-live="polite" className="me-auto text-xs text-(--ui-text-secondary)">
            {unavailable
              ? group.memberUnavailable
              : members.length < 2 || members.length > GROUP_CHAT_MAX_MEMBERS
                ? group.memberSizeError(GROUP_CHAT_MAX_MEMBERS)
                : group.memberCount(members.length)}
          </p>
          <Button disabled={saving} onClick={onClose} variant="secondary">
            {t.common.cancel}
          </Button>
          <Button disabled={!canSave} onClick={() => void save()}>
            {saving ? t.common.saving : group.saveMembers}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}
