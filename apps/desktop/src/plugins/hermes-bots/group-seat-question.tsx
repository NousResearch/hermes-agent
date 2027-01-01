/** Asked before a message of a Desktop-run group chat leaves for an agent whose machine is not certain. */

import { ConfirmDialog } from '@hermes/plugin-sdk'
import { useRef, useState } from 'react'

import { connectionName } from './canonical-group-capabilities'
import { $botMeta, $lastRoster, botRosterKey, botSourceStatus } from './data'
import { $groupChats } from './group-chat'
import { groupMemberKey } from './group-membership'
import { resolveGroupResponders, unaddressedGroupMentions } from './group-rounds'
import { useBots } from './i18n'
import { displayName } from './labels'
import { botRosterMeta } from './routing'
import type { RosterRow } from './types'

/** `holds` is true while the message has to wait: nothing was sent and the draft is untouched. `send` runs
 *  again when the person sends without those agents; they keep their seat and get no turn. */
export function useSeatQuestion(chooseMachine: () => void) {
  const b = useBots()
  const [asked, setAsked] = useState<null | { machines: string; names: string; send: () => void }>(null)
  const without = useRef(false)

  /** `reply` is the thread the message continues: an agent another one asked there without an answer comes next. */
  const holds = (seats: RosterRow[], text: string, send: () => void, reply?: { group: string; thread: string }) => {
    const stopped = $groupChats.get()[reply?.group || '']?.holds || {}

    const next = new Set([
      ...resolveGroupResponders([{ at: 0, from: { kind: 'user', name: 'You' }, text }], seats).map(groupMemberKey),
      ...(reply ? unaddressedGroupMentions(reply.group, seats, reply.thread).filter(key => !stopped[key]) : [])
    ])

    const unsure = without.current
      ? []
      : seats.filter(seat => next.has(groupMemberKey(seat)) && seat.unproven && botSourceStatus(seat).available)

    if (!unsure.length) {
      return false
    }
    const taken = new Set(seats.filter(seat => !seat.unproven).map(botRosterKey))

    const fits = $lastRoster
      .get()
      .filter(
        row =>
          !row.ghost &&
          botSourceStatus(row).available &&
          !taken.has(botRosterKey(row)) &&
          unsure.some(seat => seat.name === row.name)
      )

    const list = (names: string[]) => [...new Set(names)].join(', ')

    setAsked({
      machines: list(
        fits.map(row => ((row.connectionId || 'local') === 'local' ? b.bot.thisDevice : connectionName(row)))
      ),
      names: list(unsure.map(seat => displayName(seat, botRosterMeta(seat, $botMeta.get())))),
      send
    })

    return true
  }

  const sendWithout = () => {
    without.current = true
    asked?.send()
    without.current = false
  }

  const dialog = asked && (
    <ConfirmDialog
      confirmLabel={b.crossGateway.seatChoose}
      description={b.crossGateway.seatHint(asked.names, asked.machines)}
      dismissOnConfirm
      onClose={() => setAsked(null)}
      onConfirm={chooseMachine}
      open
      secondaryAction={{ label: b.crossGateway.seatSkip(asked.names), onClick: sendWithout }}
      title={b.crossGateway.seatAsk(asked.names)}
    />
  )

  return { dialog, holds }
}
