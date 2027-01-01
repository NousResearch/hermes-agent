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

import { botFriendlyNames, botHandle, mentionNameForms } from './data'
import { foldedMentionNameForms, foldedMentionOwner, mentionNameTag } from './mention-names'
import type { GroupMember, RosterRow } from './types'

function findQualifiedMentionBot(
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

/** The row a token names only with accents folded (`@gozcu` for "Gözcü"), asked once no saved form
 *  answers. A name of the chat's own agent means that agent, never a row that merely folds to it. */
function foldedMentionBot(
  rows: Iterable<RosterRow>,
  connection: string,
  token: string,
  own: RosterRow | undefined
): RosterRow | undefined {
  const inScope = (row: RosterRow) => !connection || String(row.connectionId || '').toLowerCase() === connection

  return own && inScope(own) && savedMentionForms(own).includes(token)
    ? undefined
    : foldedMentionOwner(token, [...rows].filter(inScope), botFriendlyNames)
}

/** The row `@token` or `@token@connection` names. Forms a saved mention may use settle first, and an
 *  ambiguous one stays ambiguous; a folded form is only ever a name nobody else answers to. */
export function mentionedBot(
  byForm: Map<string, RosterRow | null>,
  formsByBot: Map<RosterRow, Set<string>>,
  own: RosterRow | undefined,
  connection: string,
  token: string
): RosterRow | null | undefined {
  const saved = connection
    ? findQualifiedMentionBot(formsByBot, connection, token, row => botHandle(row.name, row))
    : byForm.get(token)

  return saved === undefined ? foldedMentionBot(formsByBot.keys(), connection, token, own) : saved
}

/** Every form a saved mention may name this row by. */
function savedMentionForms(row: RosterRow): string[] {
  return [...ownMentionForms(row), ...botFriendlyNames(row).flatMap(mentionNameForms)]
}

/** The tag a picker shows for a row: its friendly name with accents folded, else its handle. */
export function pickerMentionTag(bot: GroupMember | RosterRow): string {
  return botFriendlyNames(bot).map(mentionNameTag).find(Boolean) || botHandle(bot.name, bot)
}

/** Whether `bot` lives on another machine than the chat on `connectionId`. A cached row's
 *  remoteSource flag is relative to the socket that filled the cache, so ids decide when known. */
export function isRemoteMention(bot: RosterRow, connectionId: null | string | undefined): boolean {
  return bot.connectionId && connectionId ? bot.connectionId !== connectionId : Boolean(bot.remoteSource)
}

/** The names the gateway's own `@` rows use for the chat's agent. */
export function ownMentionForms(own: RosterRow): string[] {
  return [...new Set([own.name.toLowerCase(), botHandle(own.name, own).toLowerCase()])]
}

/** The gateway's `@` rows carry bare names from the chat's machine. When an agent on another machine
 *  would answer the chat's own agent's name, that name stays with the chat's own agent. */
export function keepOwnMentionForms(
  byForm: Map<string, RosterRow | null>,
  formsByBot: Map<RosterRow, Set<string>>,
  own: RosterRow | undefined,
  connectionId: null | string | undefined
): void {
  if (!own) {
    return
  }

  const here = [...formsByBot].filter(([row]) => !isRemoteMention(row, connectionId))

  const free = ownMentionForms(own).filter(form => {
    const holder = byForm.get(form)

    return !(holder && !isRemoteMention(holder, connectionId)) && !here.some(([, forms]) => forms.has(form))
  })

  if (free.some(form => byForm.has(form))) {
    free.forEach(form => byForm.set(form, own))
  }
}

/** The tags a picker may offer, and the tag each row shows. Two rows tagging alike on one
 *  connection (two remote defaults both titled "CoS Bot") cannot share a bare tag — it would
 *  resolve to neither — so the ambiguous ones fall back to their profile handle, and the
 *  caller pins the rest to `@tag@connection`. A tag that only accent folding gives a row also
 *  yields to the chat's `own` agent and to another row's earlier name: both answer to it first. */
export function buildOfferMentionTags(
  offered: RosterRow[],
  own?: RosterRow
): {
  tagCounts: Map<string, number>
  tagFor: (profile: RosterRow) => string
} {
  const scoped = (profile: RosterRow, form: string) =>
    `${String(profile.connectionId || '').toLowerCase()}::${form.toLowerCase()}`

  // Submit matches every alias a row carries (its name, its handle, its friendly names), so a
  // tag the picker offers must count the same forms — not just the one it chose to show.
  const perConnection = new Map<string, number>()
  const tagCounts = new Map<string, number>()

  for (const profile of offered) {
    const forms = new Set([
      String(profile.name || '').toLowerCase(),
      botHandle(profile.name, profile).toLowerCase(),
      ...botFriendlyNames(profile).flatMap(name => [...mentionNameForms(name), ...foldedMentionNameForms(name)])
    ])

    for (const form of forms) {
      tagCounts.set(form, (tagCounts.get(form) || 0) + 1)
      perConnection.set(scoped(profile, form), (perConnection.get(scoped(profile, form)) || 0) + 1)
    }
  }

  const answeredFirst = new Set([
    ...(own ? savedMentionForms(own) : []),
    ...offered.flatMap(row => (Array.isArray(row.previous_names) ? row.previous_names : []).flatMap(mentionNameForms))
  ])

  const tagFor = (profile: RosterRow): string => {
    const tag = pickerMentionTag(profile)

    const taken =
      (perConnection.get(scoped(profile, tag)) || 0) > 1 ||
      (answeredFirst.has(tag.toLowerCase()) && !savedMentionForms(profile).includes(tag.toLowerCase()))

    return taken ? botHandle(profile.name, profile) : tag
  }

  return { tagCounts, tagFor }
}
