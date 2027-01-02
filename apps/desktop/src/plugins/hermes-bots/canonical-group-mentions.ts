/**
 * `@mention` rules for gateway-hosted (canonical) group chats. Routing is the room gateway's alone
 * (`gateway/hosted_room_discussion.py`); this module only shows it:
 *   - Mentions are main's tokens (`@` + ASCII letters, digits and `._:-`). A handle, `@all`/`@everyone`
 *     and `@user` read exactly as before and always win; a Bot title is reachable only through its
 *     ASCII alias (`mentionNameForms`: `Research Buddy` → `@research-buddy`). A title without ASCII
 *     letters or digits is mentioned by its `@handle`.
 *   - The transcript styles a title only where the gateway recorded it on the message when it was
 *     written (`mention_spans`): a rename never moves a highlight.
 *   - The composer inserts `@handle` for a picked Bot.
 */

import type { CanonicalRoomMember } from './canonical-groups'
import type { GroupMentionKind, MentionSpan } from './group-mention-text'

const EVERYONE = new Set(['all', 'everyone'])
// main's gateway grammar. Python re.IGNORECASE also matches İ, ı, ſ and the Kelvin sign in ASCII ranges.
const MENTION = /@([A-Za-z0-9İıſK][A-Za-z0-9._:İıſK-]*)/gu

/** Python's casefold() on a mention token (only ſ folds differently from toLowerCase there). */
const foldToken = (token: string) => token.toLowerCase().replaceAll('ſ', 's')

export function canonicalMentionHandles(members: readonly CanonicalRoomMember[]): ReadonlySet<string> {
  return new Set(members.map(member => foldToken(member.handle)))
}

/** Style handles, broadcasts, `@user`, and the titles recorded for this message. */
export function canonicalMentionSpans(
  text: string,
  handles: ReadonlySet<string>,
  recordedTitles: readonly string[] = []
): MentionSpan[] {
  const spans: MentionSpan[] = []

  for (const match of text.matchAll(MENTION)) {
    const token = foldToken(match[1])
    const at = { length: match[0].length, start: match.index }

    const kind: GroupMentionKind | null =
      EVERYONE.has(token) ? 'broadcast' : handles.has(token) || handles.has(token.replace(/\.+$/, '')) ? 'agent' : token === 'user' ? 'human' : null

    if (kind) {
      spans.push({ ...at, kind })
    } else if (recordedTitles.includes(match[0])) {
      spans.push({ ...at, kind: 'agent' })
    }
  }

  return spans
}

/** The `@alias` texts the room's gateway recorded as routed on a logged message (`mention_spans`:
 *  `[start, end, member_id]` in code points of the payload's text). */
export function recordedTitleMentions(payload: Record<string, unknown> | undefined): string[] {
  const text = payload?.text
  const spans = payload?.mention_spans

  if (typeof text !== 'string' || !Array.isArray(spans)) {
    return []
  }

  const chars = Array.from(text)

  const surfaces = spans.flatMap(span => Array.isArray(span) && Number.isInteger(span[0]) && Number.isInteger(span[1])
    && span[0] >= 0 && span[1] > span[0]
    ? [chars.slice(span[0], span[1]).join('')]
    : [])

  return [...new Set(surfaces.filter(surface => surface.length > 1 && surface.startsWith('@')))]
}
