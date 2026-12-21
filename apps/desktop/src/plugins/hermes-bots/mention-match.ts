/**
 * mention-match.ts
 *
 * Which roster row a connection-qualified `@tag@connection` names. The row's own handle or
 * profile name wins over a friendly-name form some other row claimed, so `@dixie@mac` never
 * lands on a different bot that renamed itself "dixie"; only then does any claimable form
 * count. The roster's handle rule stays with the roster (passed in). This module also owns the
 * picker's tag-selection policy: which tags it may offer for a set of rows, and when two rows
 * tagging alike must be pinned to their connection.
 */

import { botFriendlyNames, botHandle, botMentionTag, mentionNameForms } from './data'
import type { RosterRow } from './types'

export function findQualifiedMentionBot(
  formsByBot: Map<RosterRow, Set<string>>,
  connection: string,
  token: string,
  handleOf: (row: RosterRow) => string
): RosterRow | undefined {
  let fallback: RosterRow | undefined

  for (const [row, forms] of formsByBot) {
    if (String(row.connectionId || '').toLowerCase() !== connection) {
      continue
    }

    if (handleOf(row).toLowerCase() === token || String(row.name || '').toLowerCase() === token) {
      return row
    }

    if (!fallback && forms.has(token)) {
      fallback = row
    }
  }

  return fallback
}

/** The tags a picker may offer, and the tag each row shows. Two rows tagging alike on one
 *  connection (two remote defaults both titled "CoS Bot") cannot share a bare tag — it would
 *  resolve to neither — so the ambiguous ones fall back to their profile handle, and the
 *  caller pins the rest to `@tag@connection`. */
export function buildOfferMentionTags(offered: RosterRow[]): {
  tagCounts: Map<string, number>
  tagFor: (profile: RosterRow) => string
} {
  const perConnection = new Map<string, number>()

  for (const profile of offered) {
    const key = `${String(profile.connectionId || '').toLowerCase()}::${botMentionTag(profile).toLowerCase()}`
    perConnection.set(key, (perConnection.get(key) || 0) + 1)
  }

  const tagFor = (profile: RosterRow): string => {
    const handle = botHandle(profile.name, profile)
    const tag = botMentionTag(profile)
    const key = `${String(profile.connectionId || '').toLowerCase()}::${tag.toLowerCase()}`

    return (perConnection.get(key) || 0) > 1 && tag.toLowerCase() !== handle.toLowerCase() ? handle : tag
  }

  const tagCounts = new Map<string, number>()

  for (const profile of offered) {
    // Submit matches every alias a row carries (its name, its handle, its friendly names), so a
    // tag the picker offers must count the same forms — not just the one it chose to show.
    const forms = new Set([
      String(profile.name || '').toLowerCase(),
      botHandle(profile.name, profile).toLowerCase(),
      ...botFriendlyNames(profile).flatMap(mentionNameForms)
    ])

    for (const key of forms) {
      tagCounts.set(key, (tagCounts.get(key) || 0) + 1)
    }
  }

  return { tagCounts, tagFor }
}
