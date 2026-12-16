/**
 * mention-match.ts
 *
 * Which roster row a connection-qualified `@tag@connection` names. The row's own handle or
 * profile name wins over a friendly-name form some other row claimed, so `@dixie@mac` never
 * lands on a different bot that renamed itself "dixie"; only then does any claimable form
 * count. The roster's handle rule stays with the roster (passed in), so this module reads no
 * global state.
 */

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
