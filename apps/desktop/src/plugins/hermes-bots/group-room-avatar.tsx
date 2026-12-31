import { useValue } from '@hermes/plugin-sdk'

import { avatarColor, botAppearance, BotBadge } from './avatar'
import { isBackfilledFacePng } from './avatar-image'
import { seatedAgent, seatProfile } from './canonical-group-names'
import type { CanonicalRoomMember } from './canonical-groups'
import { $botMeta, $lastRoster } from './data'
import { botRosterMeta } from './routing'

interface RoomBotAvatarProps {
  connectionId?: string
  member?: CanonicalRoomMember
  name: string
  size?: number
}

/** A bot's face from its Bot Mode appearance (custom image/pet, else its shape + color). */
export function RoomBotAvatar({ connectionId, member, name, size = 24 }: RoomBotAvatarProps) {
  const meta = useValue($botMeta)
  const roster = useValue($lastRoster)
  const target = member?.target
  let own: Parameters<typeof botAppearance>[1]

  const bot = seatedAgent(connectionId, member, roster)

  if (target?.kind === 'peer') {
    own = bot ? botRosterMeta(bot, meta) : undefined
  } else if (connectionId && member && (!target?.kind || target.kind === 'local')) {
    const profile = seatProfile(member)

    // Bare-name metadata belongs only to the legacy local store, never to a same-name remote member.
    own =
      meta[`${connectionId}::${profile}`] ??
      (bot ? botRosterMeta(bot, meta) : undefined) ??
      (connectionId === 'local' ? meta[profile] : undefined)
  }

  const appearance = botAppearance(name, own)
  const photo = appearance.image && !isBackfilledFacePng(appearance.image) ? appearance.image : null

  return (
    <BotBadge
      color={avatarColor(appearance.color, name)}
      image={photo}
      name={name}
      shape={appearance.shape}
      size={size}
    />
  )
}
