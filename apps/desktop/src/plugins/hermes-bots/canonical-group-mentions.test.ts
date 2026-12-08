import { describe, expect, it } from 'vitest'

import { canonicalMentionHandles, canonicalMentionSpans, recordedTitleMentions } from './canonical-group-mentions'
import type { CanonicalRoomMember } from './canonical-groups'

const local = (id: string, handle: string, displayName?: string): CanonicalRoomMember => ({
  member_id: id,
  profile: id,
  handle,
  ...(displayName ? { display_name: displayName } : {}),
  target: { kind: 'local', profile: id }
})

/** The styled substrings of `text`, as the transcript shows them (handles plus `recorded` titles). */
function styled(text: string, members: CanonicalRoomMember[], recorded: string[] = []) {
  return canonicalMentionSpans(text, canonicalMentionHandles(members), recorded).map(({ kind, length, start }) => [
    text.slice(start, start + length),
    kind
  ])
}

describe('the transcript styles what the room gateway routed', () => {
  const room = [local('code', 'code'), local('rev', 'reviewer', 'Code Review'), local('k', 'koder'), local('b', 'builder', '빌더')]

  it('reads main’s tokens and handle precedence, including its re.IGNORECASE edge cases', () => {
    // Kelvin sign in `@Koder`, a particle after `@code`, and `prefix@code` all route in main.
    const text = '@code review this, @all hands now, @code가 확인, prefix@code, @Koder check, @code: check, @user'
    expect(styled(text, room)).toEqual([
      ['@code', 'agent'], ['@all', 'broadcast'], ['@code', 'agent'], ['@code', 'agent'], ['@Koder', 'agent'], ['@user', 'human']
    ])
  })

  it('styles a recorded title alias after a rename, and an unrecorded one never', () => {
    const payload = { text: '😀 @code-review 확인 @code-review가', mention_spans: [[2, 14, 'rev'], [18, 30, 'rev']] }
    expect(recordedTitleMentions(payload)).toEqual(['@code-review'])
    expect(recordedTitleMentions({ text: '@code-review', mention_spans: 'bad' })).toEqual([])
    expect(recordedTitleMentions({ text: '@code-review', mention_spans: [[-12, -1, 'rev']] })).toEqual([])
    expect(styled(payload.text, room, recordedTitleMentions(payload))).toEqual([['@code-review', 'agent'], ['@code-review', 'agent']])
    expect(styled(payload.text, room)).toEqual([])
  })
})
