/**
 * Whose chat is in the header.
 *
 * Core's `ChatHeader` titles a chat from its stored row, and a canonical bot
 * chat's row is titled exactly "Bot Chat" — the gateway's UNIQUE(title)
 * identity, not a name a person reads. The roster already knows the bot behind
 * that row (its `canonical_session`), so the header claims the chat and puts
 * the bot's real name and compact face where the generic heading was. A
 * non-bot chat, or a bot-owned side-chat with its own title, is declined and
 * keeps core's header untouched.
 */

import { $botChatScopes, host } from '@hermes/plugin-sdk'
import type {
  ChatHeaderIdentity,
  ChatHeaderIdentityContribution,
  ChatHeaderIdentityProps
} from '@hermes/plugin-sdk'

import { avatarColor, botAppearance, BotBadge } from './avatar'
import { isBackfilledFacePng } from './avatar-image'
import { $focusedBotOwner, focusedRosterOwner } from './bot-state'
import { CANONICAL_CHAT_TITLE } from './canonical-chat'
import { $botMeta, $lastRoster, isActiveRosterBot } from './data'
import { displayName } from './labels'
import { botRosterMeta, botWorkspaceOwnerKey } from './routing'
import type { RosterRow } from './types'

/** Compact enough for the 24px title trigger, still legible as a face. */
const BADGE_SIZE = 16

/** The bot whose canonical chat this stored id is. Matches the durable
 *  registry id or the compression-lineage tip, the same pair the roster's
 *  click and preview identity resolve through. */
function botForStoredId(roster: readonly RosterRow[], storedId: string): null | RosterRow {
  if (!storedId || !Array.isArray(roster)) {
    return null
  }

  return (
    roster.find(bot => {
      const canonical = bot?.canonical_session

      return String(canonical?.id ?? '') === storedId || String(canonical?.resolved_id ?? '') === storedId
    }) ?? null
  )
}

/** The bot a canonical chat was opened as, from the Bot Mode scope the shell
 *  remembers for a stored id. Canonical Bot Chats are `hidden` and absent from
 *  `$sessions`, so this — not a stored title — is how a surface that never sees
 *  the row still knows whose chat it is. A Bot Mode side-chat carries a scope
 *  too, but its `workspaceTabTitle` is its own title (or unset), so only the
 *  canonical title claims the header. */
function botForBotScope(roster: readonly RosterRow[], storedId: string): null | RosterRow {
  const scope = storedId ? $botChatScopes.get()[storedId] : undefined

  if (
    scope?.workspaceMode !== 'bots' ||
    !scope.workspaceOwnerKey ||
    scope.workspaceTabTitle !== CANONICAL_CHAT_TITLE
  ) {
    return null
  }

  return roster.find(bot => botWorkspaceOwnerKey(bot) === scope.workspaceOwnerKey) ?? null
}

/** A gateway that does not report `canonical_session` still has one bot whose
 *  chat is on screen: the focused session's owner. Only the focused session
 *  titled exactly "Bot Chat" qualifies — never a tile the user is not looking
 *  at, and never a side-chat whose title is its own identity. */
function focusedCanonicalBot(roster: readonly RosterRow[], props: ChatHeaderIdentityProps): null | RosterRow {
  const focused = String(host.state.focusedStoredSessionId?.get?.() ?? '')

  if (!props.sessionId || props.title !== CANONICAL_CHAT_TITLE || props.sessionId !== focused) {
    return null
  }

  const owner = focusedRosterOwner($focusedBotOwner.get())

  return owner ? (roster.find(bot => isActiveRosterBot(bot, owner)) ?? null) : null
}

export function botChatHeaderIdentity(props: ChatHeaderIdentityProps): ChatHeaderIdentity | null {
  const { sessionId } = props
  const roster = $lastRoster.get()
  const bot =
    botForStoredId(roster, sessionId) ?? botForBotScope(roster, sessionId) ?? focusedCanonicalBot(roster, props)

  if (!bot) {
    return null
  }

  // Route-keyed exactly as the roster row and empty state resolve it:
  // metadata is scoped to the gateway it came from.
  const meta = botRosterMeta(bot, $botMeta.get())
  const name = displayName(bot, meta)
  const { color, image, shape } = botAppearance(bot.name, meta)
  // Same rule the rows use: keep a real photo or companion, drop the SVG backfill so
  // the math face can animate.
  const photo = Boolean(image && !isBackfilledFacePng(image))

  return {
    title: name,
    badge: (
      <BotBadge
        color={avatarColor(color, bot.name)}
        image={photo ? image : null}
        mood="idle"
        name={bot.name}
        shape={shape}
        size={BADGE_SIZE}
      />
    ),
    profile: bot.targetProfile || bot.name,
    connectionId: bot.connectionId
  }
}

/** A plugin's roster and per-bot metadata land after the chat mounts; the
 *  header must repaint when they do, without re-registering the contribution
 *  on every poll. */
export const botChatHeaderIdentityContribution: ChatHeaderIdentityContribution = {
  resolve: botChatHeaderIdentity,
  subscribe: onChange => {
    const stops = [
      $lastRoster.listen(onChange),
      $botMeta.listen(onChange),
      $botChatScopes.listen(onChange),
      $focusedBotOwner.listen(onChange)
    ]

    if (typeof host.state.focusedStoredSessionId?.listen === 'function') {
      stops.push(host.state.focusedStoredSessionId.listen(onChange))
    }

    return () => stops.forEach(stop => stop())
  }
}
