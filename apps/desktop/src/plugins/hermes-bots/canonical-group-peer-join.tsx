import { Button, ConfirmDialog, host, useValue } from '@hermes/plugin-sdk'
import { useEffect, useRef, useState } from 'react'

import { type CanonicalDriverStatus, canonicalMemberName } from './canonical-group-activity'
import { type GroupMethods, offersGroupMethod } from './canonical-group-capabilities'
import { useCanonicalGroupLabels } from './canonical-group-labels'
import { useShownMembers } from './canonical-group-names'
import {
  $peerJoinErrors,
  canRejoinPeer,
  peerAttentionText,
  PeerJoinError,
  peerJoinKey,
  peerJoinText,
  type PeerMemberState,
  peerMemberStates,
  peerRenewalSettled,
  rejoinPeer,
  renewPeers,
  startAgainWithout
} from './canonical-group-peers'
import { endCanonicalGroup, registerCanonicalGroup } from './canonical-group-registry'
import type { CanonicalGroupBinding, CanonicalRoom, CanonicalRoomMember, GroupCreationIntent } from './canonical-groups'
import { cachedUnionRoster } from './data'
import { RoomBotAvatar } from './group-room-avatar'
import type { RosterRow } from './types'

type RenewalState = { room: CanonicalRoom; driver_status?: { peer_routes?: unknown } } | null

function renewRoom(binding: CanonicalGroupBinding, state: RenewalState, methods: GroupMethods) {
  if (state?.driver_status && offersGroupMethod(methods, 'groups.peer.register')) {
    renewPeers(binding, state.room, state.driver_status.peer_routes, cachedUnionRoster()?.profiles ?? [])
  }
}

/** Keep this open room's members of other gateways seated (`renewPeers`) where its gateway registers them. */
export function usePeerRenewal(
  binding: CanonicalGroupBinding,
  state: RenewalState,
  methods: GroupMethods,
  visible: boolean
) {
  useEffect(() => {
    if (visible) {
      renewRoom(binding, state, methods)
    }
  }, [binding, methods, state, visible])
}

/** Before a send leaves: start a renewal that is due, then wait for the room's renewals in flight. */
export function peerRenewalBeforeSend(binding: CanonicalGroupBinding, state: RenewalState, methods: GroupMethods) {
  renewRoom(binding, state, methods)

  return peerRenewalSettled(binding)
}

const NO_MEMBERS: CanonicalRoomMember[] = []

const STATUS_WORDS = { missing: 'peerNotJoined', needs_reauthorization: 'peerRejoin', unavailable: 'peerAway' } as const

/** `offline` and `connecting` settle by themselves: they say so, and offer nothing to press. */
const WAITING = new Set(['offline', 'connecting'])

/** The computer a member runs on, as this Desktop names it, else as the room saved it (`Bot · Computer`). */
function memberMachine(member: CanonicalRoomMember, roster: Partial<RosterRow>[]) {
  const row = roster.find(bot => bot.installId && `install:${bot.installId}` === member.target?.installation_id)
  const [bot, ...rest] = canonicalMemberName(member).split(' · ')
  const saved = rest.join(' · ')
  const machine = row?.connectionLabel?.trim() || saved

  return { name: saved ? bot : canonicalMemberName(member), machine }
}

/** Members whose machine cannot be reached right now, each with the messages that wait for it. */
function PeerWaitingRows({
  binding,
  driver,
  waiting
}: {
  binding: CanonicalGroupBinding
  driver: CanonicalDriverStatus
  waiting: PeerMemberState[]
}) {
  const labels = useCanonicalGroupLabels()
  const roster = cachedUnionRoster()?.profiles ?? []

  return (
    <div className="px-4 py-2">
      <div className="mx-auto grid w-full max-w-3xl gap-1.5">
        {waiting.map(({ member, status, queued }) => {
          const { name, machine } = memberMachine(member, roster)
          const words =
            status === 'connecting' ? labels.peerConnecting : machine ? labels.peerOffline : labels.peerOfflineUnnamed
          const count =
            queued ??
            driver.member_activity?.filter(row => row.member_id === member.member_id && row.status === 'queued')
              .length ??
            0

          return (
            <p
              className="flex min-w-0 items-center gap-2 text-xs text-(--ui-text-secondary)"
              data-peer-state={status}
              key={member.member_id}
              role="status"
            >
              <RoomBotAvatar
                connectionId={binding.connectionId}
                member={member}
                name={member.profile || member.handle}
                size={18}
              />
              <span className="min-w-0">
                {[
                  words.replaceAll('{name}', name).replaceAll('{machine}', machine),
                  count > 0 && labels.peerWaiting.replace('{count}', String(count))
                ]
                  .filter(Boolean)
                  .join(' ')}
              </span>
            </p>
          )
        })}
      </div>
    </div>
  )
}

// A socket reset unmounts the controls. Keep uncertain attempts until acknowledgement or refusal.
const intents: Record<string, GroupCreationIntent> = {}

interface JoinRowsProps {
  binding: CanonicalGroupBinding
  methods: GroupMethods
  onChanged: () => void
  onReplaced?: (key: string) => void
}

/** Missing and unavailable peers, with Retry where Desktop can invite them and a new group
 *  without the member. A stored unavailable route still belongs to a joined member. */
export function CanonicalPeerJoinRows({
  state,
  ...props
}: JoinRowsProps & {
  state: { room: CanonicalRoom; driver_status?: CanonicalDriverStatus } | null
}) {
  const members = useShownMembers(props.binding.connectionId, state?.room.members ?? NO_MEMBERS)

  if (!state?.driver_status) {
    return null
  }
  const waiting = peerMemberStates(members, state.driver_status.peer_routes).filter(({ status }) => WAITING.has(status))

  return (
    <>
      {waiting.length > 0 && <PeerWaitingRows binding={props.binding} driver={state.driver_status} waiting={waiting} />}
      {offersGroupMethod(props.methods, 'groups.peer.register') && (
        <PeerJoinRows {...props} room={state.room} routes={state.driver_status.peer_routes} shown={members} />
      )}
    </>
  )
}

/** `room` is what requests carry; `shown` is the same seats under their agents' names. */
function PeerJoinRows({
  binding,
  room,
  routes,
  methods,
  onChanged,
  onReplaced,
  shown
}: JoinRowsProps & {
  room: CanonicalRoom
  routes: unknown
  shown: CanonicalRoomMember[]
}) {
  const nameOf = (member: CanonicalRoomMember) =>
    canonicalMemberName(shown.find(seat => seat.member_id === member.member_id) ?? member)
  const labels = useCanonicalGroupLabels()
  const errors = useValue($peerJoinErrors)
  const [busy, setBusy] = useState(false)
  const [removing, setRemoving] = useState<CanonicalRoomMember | null>(null)
  // A replacement that finishes after these controls unmount (a reconnect, the pane closed) stays
  // registered, but only the view that asked for it may move to it.
  const mounted = useRef(true)
  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- mounted lifetime, not a reactive store mirror
  useEffect(() => {
    mounted.current = true

    return () => {
      mounted.current = false
    }
  }, [])
  const away = peerMemberStates(room.members, routes).filter(({ status }) => status !== 'ready' && !WAITING.has(status))
  const roster = () => cachedUnionRoster()?.profiles ?? []

  const retry = async (member: CanonicalRoomMember) => {
    setBusy(true)

    try {
      await rejoinPeer(binding, room, member, roster(), methods, routes)
    } catch {
      // The row says why ($peerJoinErrors).
    } finally {
      setBusy(false)
      onChanged()
    }
  }

  // ConfirmDialog keeps itself open and shows a thrown message.
  const remove = async () => {
    if (!removing) {
      return
    }
    const attemptKey = peerJoinKey(binding, removing.member_id)
    const intent = intents[attemptKey]?.payload ? intents[attemptKey] : (intents[attemptKey] = {})

    const next = await startAgainWithout(
      binding,
      room,
      removing.member_id,
      roster(),
      labels,
      intent,
      methods,
      routes
    ).finally(() => {
      if (intents[attemptKey] === intent && !intent.payload) {
        delete intents[attemptKey]
      }
    })

    const key = registerCanonicalGroup({ connectionId: binding.connectionId, profile: binding.profile }, next.room)

    if (next.ended) {
      endCanonicalGroup(binding)
    } else {
      host.notify({
        kind: 'error',
        durationMs: 0,
        message: next.unjoined.length
          ? labels.peerStartWithoutKept.replace(
              '{reason}',
              next.unjoined.map(({ member, error }) => peerJoinText(error, nameOf(member), labels)).join(' ') +
                (next.unjoined.some(
                  ({ error }) => error instanceof PeerJoinError && error.reason === 'registration_unconfirmed'
                )
                  ? ''
                  : ' ' + labels.peerStartWithoutRetry)
            )
          : next.disbandError instanceof Error
            ? next.disbandError.message
            : labels.peerStartWithoutKept.replace('{reason}', labels.disbandUnconfirmed)
      })
    }

    if (!mounted.current) {
      return
    }
    setRemoving(null)
    onReplaced?.(key)
  }

  if (!away.length) {
    return null
  }

  return (
    <div className="px-4 py-2">
      <div className="mx-auto grid w-full max-w-3xl gap-2" data-peer-join="">
        {away.map(({ member, status, reason }) => {
          const name = nameOf(member)
          const error = errors[peerJoinKey(binding, member.member_id)]
          const words =
            status === 'needs_attention'
              ? peerAttentionText(reason, labels)
              : labels[STATUS_WORDS[status as keyof typeof STATUS_WORDS] ?? 'peerAway']
          // The gateway that runs the group chat reaches a saved machine itself; an address needs this Desktop there.
          const canRetry =
            status === 'missing' || status === 'needs_attention' || canRejoinPeer(binding, member, roster())

          return (
            <div className="grid gap-1 text-xs" data-member-id={member.member_id} key={member.member_id} role="status">
              <p>{words.replace('{name}', name)}</p>
              {error !== undefined && (
                <p className="text-(--ui-text-secondary)">
                  {status === 'missing'
                    ? peerJoinText(error, name, labels)
                    : labels.peerRetryFailed.replace('{name}', name)}
                </p>
              )}
              <div className="flex flex-wrap gap-2">
                {canRetry && (
                  <Button disabled={busy} onClick={() => void retry(member)}>
                    {labels.retry}
                  </Button>
                )}
                {room.members.length > 2 &&
                  offersGroupMethod(methods, 'groups.create') &&
                  offersGroupMethod(methods, 'groups.disband') && (
                    <Button
                      className="max-w-full whitespace-normal text-start"
                      disabled={busy}
                      onClick={() => setRemoving(member)}
                    >
                      {labels.peerStartWithout.replace('{name}', name)}
                    </Button>
                  )}
              </div>
            </div>
          )
        })}
        {removing && (
          <ConfirmDialog
            cancelLabel={labels.cancel}
            confirmLabel={labels.startGatewayGroup}
            description={labels.peerStartWithoutConfirm}
            destructive
            onClose={() => setRemoving(null)}
            onConfirm={remove}
            open
            title={labels.peerStartWithout.replace('{name}', nameOf(removing))}
          />
        )}
      </div>
    </div>
  )
}
