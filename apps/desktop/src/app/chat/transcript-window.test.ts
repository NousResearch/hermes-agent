import { describe, expect, it } from 'vitest'

import type { ChatMessage } from '@/lib/chat-messages'
import { RENDER_WEIGHT_CHARS } from '@/lib/render-weight'

import {
  advanceSessionTranscriptWindow,
  advanceTranscriptWindow,
  alignToBranchGroup,
  MAX_SESSION_WINDOWS,
  selectTranscriptWindow,
  type SessionWindowMemo,
  TRANSCRIPT_WINDOW_BUDGET,
  TRANSCRIPT_WINDOW_MIN_MESSAGES,
  TRANSCRIPT_WINDOW_SLACK
} from './transcript-window'

const message = (id: string, chars: number, branchGroupId?: string): ChatMessage => ({
  id,
  parts: [{ type: 'text', text: 'x'.repeat(chars) }],
  role: id.startsWith('u') ? 'user' : 'assistant',
  ...(branchGroupId ? { branchGroupId } : {})
})

/** Messages of `chars` each, newest last. */
const transcript = (count: number, chars: number): ChatMessage[] =>
  Array.from({ length: count }, (_, i) => message(`m-${i}`, chars))

describe('selectTranscriptWindow', () => {
  it('does not window a transcript that fits the budget', () => {
    const messages = transcript(50, 100)

    const window = selectTranscriptWindow(messages)

    expect(window.windowed).toBe(false)
    // Reference identity preserved — a fresh array would re-render the runtime.
    expect(window.messages).toBe(messages)
  })

  it('windows a HEAVY-but-SHORT transcript that a message-count cap would miss', () => {
    // 40 messages, each a big tool result. Well under any sane count cap, but
    // this is the shape that exhausts the renderer heap (#55191).
    const messages = transcript(40, RENDER_WEIGHT_CHARS * 400)

    const window = selectTranscriptWindow(messages)

    expect(window.windowed).toBe(true)
    expect(window.messages.length).toBeLessThan(messages.length)
    expect(window.messages.at(-1)).toBe(messages.at(-1))
  })

  it('keeps far MORE messages when they are light than when they are heavy', () => {
    // The contract is weight, not count: a message-count cap would treat these
    // two identically. 500 tiny messages are cheaper than 500 tool results, so
    // many more of them survive the same budget.
    const light = selectTranscriptWindow(transcript(500, 20))
    const heavy = selectTranscriptWindow(transcript(500, RENDER_WEIGHT_CHARS * 40))

    expect(light.messages.length).toBeGreaterThan(heavy.messages.length * 10)
  })

  it('leaves a long transcript whole when the whole thing is cheap', () => {
    const messages = transcript(600, 20)

    const window = selectTranscriptWindow(messages)

    expect(window.windowed).toBe(false)
    expect(window.messages).toBe(messages)
  })

  it('keeps a floor of messages when single turns are enormous', () => {
    const messages = transcript(80, RENDER_WEIGHT_CHARS * TRANSCRIPT_WINDOW_BUDGET)

    const window = selectTranscriptWindow(messages)

    expect(window.messages.length).toBeGreaterThanOrEqual(TRANSCRIPT_WINDOW_MIN_MESSAGES)
  })

  it('grows by one budget page per expand and eventually covers everything', () => {
    const messages = transcript(400, RENDER_WEIGHT_CHARS * 40)

    const first = selectTranscriptWindow(messages, 1)
    const second = selectTranscriptWindow(messages, 2)

    expect(first.windowed).toBe(true)
    expect(second.messages.length).toBeGreaterThan(first.messages.length)

    let pages = 1
    let window = selectTranscriptWindow(messages, pages)

    while (window.windowed && pages < 100) {
      window = selectTranscriptWindow(messages, ++pages)
    }

    // Paging terminates at the full transcript — never a dead end.
    expect(window.windowed).toBe(false)
    expect(window.messages).toHaveLength(messages.length)
  })

  it('never cuts inside a branch group, so branches keep their fork point', () => {
    const heavy = RENDER_WEIGHT_CHARS * 200

    // A branch group sits right where a weight-only cut would land.
    const messages: ChatMessage[] = [
      ...transcript(20, heavy),
      message('a-branch-1', heavy, 'group-1'),
      message('a-branch-2', heavy, 'group-1'),
      message('a-branch-3', heavy, 'group-1'),
      ...transcript(20, heavy).map(m => ({ ...m, id: `tail-${m.id}` }))
    ]

    for (let pages = 1; pages <= 6; pages++) {
      const kept = selectTranscriptWindow(messages, pages).messages
      const groupMembers = kept.filter(m => m.branchGroupId === 'group-1')

      // Either the whole group survives or none of it does — never a partial
      // group, which would re-parent the surviving branches.
      expect([0, 3]).toContain(groupMembers.length)
    }
  })

  it('handles an empty transcript', () => {
    const messages: ChatMessage[] = []

    expect(selectTranscriptWindow(messages)).toEqual({ messages, windowed: false })
  })
})

describe('advanceTranscriptWindow', () => {
  const heavyChars = RENDER_WEIGHT_CHARS * 40

  it('matches a fresh walk on first call', () => {
    const messages = transcript(400, heavyChars)

    const state = advanceTranscriptWindow(null, messages)

    expect(state.window).toEqual(selectTranscriptWindow(messages))
    expect(state.anchorId).toBe(state.window.messages[0].id)
  })

  it('holds the cut while a streaming tail grows within slack', () => {
    const messages = transcript(400, heavyChars)
    const state = advanceTranscriptWindow(null, messages)

    // Stream: the tail message grows, no new messages. A fresh weight-walk
    // would slide the cut forward; the sticky window must not.
    const grown = [...messages.slice(0, -1), message('m-399', heavyChars * 2)]
    const next = advanceTranscriptWindow(state, grown)

    expect(next.anchorId).toBe(state.anchorId)
    expect(next.window.messages[0].id).toBe(state.window.messages[0].id)
    // Same message set from the anchor on — every existing row keeps its index.
    expect(next.window.messages.length).toBe(state.window.messages.length)
  })

  it('re-cuts once the tail outgrows budget plus slack', () => {
    const messages = transcript(400, heavyChars)
    let state = advanceTranscriptWindow(null, messages)

    // Keep appending. Each step either HOLDS the cut (identical anchor) or
    // RE-CUTS to exactly what a fresh walk would pick — never something in
    // between — and at least one re-cut must happen before the tail has grown
    // by a full slack's worth of weight.
    const appended = [...messages]
    let recuts = 0

    for (let i = 0; i < TRANSCRIPT_WINDOW_SLACK + 1; i++) {
      appended.push(message(`a-new-${i}`, RENDER_WEIGHT_CHARS))
      const prev = state
      state = advanceTranscriptWindow(state, appended)

      if (state.anchorId === prev.anchorId) {
        expect(state.window.messages[0].id).toBe(prev.window.messages[0].id)
      } else {
        recuts++
        expect(state.window).toEqual(selectTranscriptWindow(appended))
      }
    }

    expect(recuts).toBeGreaterThanOrEqual(1)
    // Streaming causes a re-cut per ~half page of content, not one per flush.
    expect(recuts).toBeLessThan(5)
  })

  it('falls back to a fresh walk when the anchor disappears', () => {
    const messages = transcript(400, heavyChars)
    const state = advanceTranscriptWindow(null, messages)

    // Session swap / compression rewrite: disjoint ids.
    const swapped = transcript(300, heavyChars).map(m => ({ ...m, id: `other-${m.id}` }))
    const next = advanceTranscriptWindow(state, swapped)

    expect(next.window).toEqual(selectTranscriptWindow(swapped))
  })

  it('re-walks when pages change so Show earlier still grows the window', () => {
    const messages = transcript(400, heavyChars)
    const one = advanceTranscriptWindow(null, messages, 1)
    const two = advanceTranscriptWindow(one, messages, 2)

    expect(two.window.messages.length).toBeGreaterThan(one.window.messages.length)
  })

  it('strictly reveals older messages on every Show earlier step even when the 30-message tail outweighs multiple pages (HADESK-883)', () => {
    // 60 tool-heavy messages (~250 weight each -> 30-message floor weighs ~7,500 >> 2,400).
    const veryHeavyChars = RENDER_WEIGHT_CHARS * 250
    const messages = transcript(60, veryHeavyChars)
    const p1 = advanceTranscriptWindow(null, messages, 1)

    expect(p1.window.windowed).toBe(true)
    expect(p1.window.messages.length).toBe(TRANSCRIPT_WINDOW_MIN_MESSAGES)

    // Page 2 must strictly prepend older rows instead of returning the same 30-message slice.
    const p2 = advanceTranscriptWindow(p1, messages, 2)
    expect(p2.window.messages.length).toBeGreaterThan(p1.window.messages.length)

    // A streaming flush right after expanding must hold the expanded cut rather than snapping back.
    const streamed = [...messages.slice(0, -1), message(messages[messages.length - 1].id, veryHeavyChars + 500)]
    const p2Streamed = advanceTranscriptWindow(p2, streamed, 2)
    expect(p2Streamed.anchorId).toBe(p2.anchorId)
    expect(p2Streamed.window.messages.length).toBe(p2.window.messages.length)

    // Continued clicks keep walking backwards until the whole store is revealed.
    let state = p2
    for (let pages = 3; state.window.windowed && pages <= 20; pages++) {
      const next = advanceTranscriptWindow(state, messages, pages)
      expect(next.window.messages.length).toBeGreaterThan(state.window.messages.length)
      state = next
    }
    expect(state.window.windowed).toBe(false)
    expect(state.window.messages).toBe(messages)
  })

  it('holds expanded heavy pages instead of collapsing back to 30 messages when streaming overflows slack (HADESK-883)', () => {
    const veryHeavyChars = RENDER_WEIGHT_CHARS * 250
    const messages = transcript(60, veryHeavyChars)
    let state = advanceTranscriptWindow(null, messages, 1)
    state = advanceTranscriptWindow(state, messages, 2)
    state = advanceTranscriptWindow(state, messages, 3)
    const expandedCount = state.window.messages.length
    expect(expandedCount).toBeGreaterThan(TRANSCRIPT_WINDOW_MIN_MESSAGES + 5)

    // Streaming adds > TRANSCRIPT_WINDOW_SLACK (600) units across 3 new heavy messages.
    const grown = [
      ...messages,
      message('s-1', RENDER_WEIGHT_CHARS * 250),
      message('s-2', RENDER_WEIGHT_CHARS * 250),
      message('s-3', RENDER_WEIGHT_CHARS * 250)
    ]
    const afterOverflow = advanceTranscriptWindow(state, grown, 3)

    // Must trim only ~slack off the top, not collapse all expanded pages back to 30 messages.
    expect(afterOverflow.window.messages.length).toBeGreaterThan(TRANSCRIPT_WINDOW_MIN_MESSAGES + 3)
    expect(afterOverflow.budget).toBe(state.budget)
  })

  it('reveals newly backfilled older messages across advanceSessionTranscriptWindow on a 30-message heavy tail and post-retention sequence (HADESK-883)', () => {
    const veryHeavyChars = RENDER_WEIGHT_CHARS * 250
    const memos = new Map<string, SessionWindowMemo>()

    // Case 1: initial hydrated store holds exactly 30 heavy messages (unwindowed -> memo deleted).
    const tail30 = transcript(TRANSCRIPT_WINDOW_MIN_MESSAGES, veryHeavyChars)
    const p1 = advanceSessionTranscriptWindow(memos, 'heavy-30', tail30, 1)
    expect(p1.window.windowed).toBe(false)
    expect(memos.has('heavy-30')).toBe(false)

    // REST backfill prepends 30 older rows and bumps pages 1 -> 2.
    const older = Array.from({ length: 30 }, (_, i) => message(`older-${i}`, veryHeavyChars))
    const merged = [...older, ...tail30]
    const p2 = advanceSessionTranscriptWindow(memos, 'heavy-30', merged, 2)
    expect(p2.window.messages.length).toBeGreaterThan(tail30.length)
    expect(p2.window.messages.some(m => m.id.startsWith('older-'))).toBe(true)

    // Case 2: windowed -> Show earlier reaches store head (unwindowed, memo deleted) -> REST backfill must keep prior rows + reveal new ones.
    const retainedPrefix = Array.from({ length: 4 }, (_, i) => message(`retained-${i}`, veryHeavyChars))
    const afterRetention = [...retainedPrefix, ...tail30]
    const r1 = advanceSessionTranscriptWindow(memos, 'retained-heavy', afterRetention, 1)
    expect(r1.window.windowed).toBe(true)

    const r2 = advanceSessionTranscriptWindow(memos, 'retained-heavy', afterRetention, 2)
    expect(r2.window.windowed).toBe(false)
    expect(r2.window.messages).toBe(afterRetention)
    expect(memos.has('retained-heavy')).toBe(false)

    const restFetched = Array.from({ length: 20 }, (_, i) => message(`rest-${i}`, veryHeavyChars))
    const r3 = advanceSessionTranscriptWindow(memos, 'retained-heavy', [...restFetched, ...afterRetention], 3)
    expect(r3.window.messages.length).toBeGreaterThan(afterRetention.length)
    expect(r3.window.messages.some(m => m.id.startsWith('rest-'))).toBe(true)
  })

  it('keeps page 1 on baseBudget so old heavy messages roll off as new light messages arrive (HADESK-883)', () => {
    const veryHeavyChars = RENDER_WEIGHT_CHARS * 250
    const messages = transcript(40, veryHeavyChars)
    const p1 = advanceTranscriptWindow(null, messages, 1)

    expect(p1.window.windowed).toBe(true)
    expect(p1.budget).toBe(TRANSCRIPT_WINDOW_BUDGET)

    // One light message appended pushes the 30-message heavy tail past baseBudget + slack,
    // letting the oldest heavy message leave the window instead of lingering for 300 messages.
    const withLight = [...messages, message('light-1', 100)]
    const next = advanceTranscriptWindow(p1, withLight, 1)

    expect(next.window.messages.length).toBe(TRANSCRIPT_WINDOW_MIN_MESSAGES)
    expect(next.window.messages[0].id).not.toBe(p1.window.messages[0].id)
  })

  it('stays pass-through (uncut) while the transcript fits the budget', () => {
    const messages = transcript(50, 100)
    const state = advanceTranscriptWindow(null, messages)

    expect(state.anchorId).toBeNull()
    expect(state.window.messages).toBe(messages)

    const grown = [...messages, message('m-next', 100)]
    const next = advanceTranscriptWindow(state, grown)

    // Still uncut: identity of the full array is preserved for the runtime.
    expect(next.window.messages).toBe(grown)
    expect(next.window.windowed).toBe(false)
  })

  // #133569: `windowed` means "store holds older messages than this window"
  // (transcript-window.ts:41-42). Once the sticky cut's anchor IS the store's
  // first message, the window is the whole store and olderAvailable must fall
  // through to the tail flag instead of staying true on a stale anchor —
  // otherwise "Show earlier" keeps offering pages the REST branch (index.tsx
  // requires !windowed) can never fetch, and every click is a no-op.
  it('reports windowed:false when the sticky cut sits at the store head', () => {
    const messages = transcript(400, RENDER_WEIGHT_CHARS * 50)
    const cut = advanceTranscriptWindow(null, messages, 1)

    expect(cut.anchorId).not.toBeNull()
    expect(cut.window.windowed).toBe(true)

    // Everything older than the anchor is gone from the store: the window now
    // starts at messages[0] and covers the entire store.
    const anchorIndex = messages.findIndex(candidate => candidate.id === cut.anchorId)
    const trimmed = messages.slice(anchorIndex)
    const next = advanceTranscriptWindow(cut, trimmed, 1)

    expect(next.window.messages).toBe(trimmed)
    expect(next.window.messages[0]).toBe(trimmed[0])
    expect(next.window.windowed).toBe(false)
  })
})

describe('advanceSessionTranscriptWindow', () => {
  it('keeps an expanded heavy store head through a streaming flush without pinning the array (HADESK-883)', () => {
    const memos = new Map<string, SessionWindowMemo>()
    const chars = RENDER_WEIGHT_CHARS * 250
    const messages = transcript(34, chars)

    advanceSessionTranscriptWindow(memos, 'live', messages, 1)
    const expanded = advanceSessionTranscriptWindow(memos, 'live', messages, 2)
    expect(expanded.window.messages).toBe(messages)
    expect(memos.has('live')).toBe(false)

    const streamed = [...messages.slice(0, -1), message('m-33', chars + 1)]
    const next = advanceSessionTranscriptWindow(memos, 'live', streamed, 2)
    expect(next.window.messages).toHaveLength(34)
    expect(next.window.windowed).toBe(false)
    expect(memos.has('live')).toBe(false)

    // Appending a small new message at the same page count also preserves the revealed head.
    const appended = [...streamed, message('m-34', 100)]
    const afterAppend = advanceSessionTranscriptWindow(memos, 'live', appended, 2)
    expect(afterAppend.window.messages).toHaveLength(35)
    expect(afterAppend.window.windowed).toBe(false)
    expect(memos.has('live')).toBe(false)
  })

  it('keeps the store head on screen on the flush after the cut reaches it', () => {
    const memos = new Map<string, SessionWindowMemo>()
    const messages = transcript(400, RENDER_WEIGHT_CHARS * 50)
    const cut = advanceSessionTranscriptWindow(memos, 'runtime', messages, 1)
    const trimmed = messages.slice(messages.findIndex(message => message.id === cut.anchorId))

    expect(advanceSessionTranscriptWindow(memos, 'runtime', trimmed, 1).window.windowed).toBe(false)

    const next = advanceSessionTranscriptWindow(memos, 'runtime', [...trimmed, ...transcript(1, 10)], 1)

    expect(next.window.messages[0]).toBe(trimmed[0])
  })

  const heavyChars = RENDER_WEIGHT_CHARS * 40

  it('matches a fresh walk on first visit', () => {
    const memos = new Map()
    const messages = transcript(400, heavyChars)

    const state = advanceSessionTranscriptWindow(memos, 'session-a', messages)

    expect(state.window).toEqual(selectTranscriptWindow(messages))
    expect(state.anchorId).toBe(state.window.messages[0].id)
  })

  it('returns the SAME windowed slice by reference on a warm re-visit with an unchanged transcript', () => {
    const memos = new Map()
    const sessionA = transcript(400, heavyChars)
    const sessionB = transcript(300, heavyChars).map(m => ({ ...m, id: `b-${m.id}` }))

    // Visit B, then A, then B again — the exact warm-switch shape of #95595.
    const firstB = advanceSessionTranscriptWindow(memos, 'session-b', sessionB)
    advanceSessionTranscriptWindow(memos, 'session-a', sessionA)
    const secondB = advanceSessionTranscriptWindow(memos, 'session-b', sessionB)

    expect(secondB.window.windowed).toBe(true)
    // THE perf guard: same transcript array => same windowed slice reference,
    // so the runtime repository and every row keep their identity.
    expect(secondB.window.messages).toBe(firstB.window.messages)
    expect(secondB.anchorId).toBe(firstB.anchorId)
  })

  it('holds the sticky cut when a re-visited session grew while away', () => {
    const memos = new Map()
    const messages = transcript(400, heavyChars)
    const state = advanceSessionTranscriptWindow(memos, 'session-a', messages)

    // While away, the session streamed a few light turns (within slack).
    const grown = [...messages, ...transcript(10, 100)]
    const next = advanceSessionTranscriptWindow(memos, 'session-a', grown)

    // Sticky cut survived the switch-away: same anchor, no fresh re-walk.
    expect(next.anchorId).toBe(state.anchorId)
    expect(next.window.messages[0].id).toBe(state.window.messages[0].id)
    // The anchored slice now simply includes the 10 new light turns.
    expect(next.window.messages.length).toBe(state.window.messages.length + 10)
  })

  it('falls back to a fresh walk when the anchor vanished while away', () => {
    const memos = new Map()
    const messages = transcript(400, heavyChars)
    advanceSessionTranscriptWindow(memos, 'session-a', messages)

    // Compression rewrite: disjoint ids while the user was elsewhere.
    const rewritten = transcript(300, heavyChars).map(m => ({ ...m, id: `compressed-${m.id}` }))
    const next = advanceSessionTranscriptWindow(memos, 'session-a', rewritten)

    expect(next.window).toEqual(selectTranscriptWindow(rewritten))
  })

  it('re-walks when pages change on re-entry', () => {
    const memos = new Map()
    const messages = transcript(400, heavyChars)

    const one = advanceSessionTranscriptWindow(memos, 'session-a', messages, 1)
    const two = advanceSessionTranscriptWindow(memos, 'session-a', messages, 2)

    expect(two.window.messages.length).toBeGreaterThan(one.window.messages.length)
  })

  it('keeps sessions independent and evicts the oldest memo past the cap', () => {
    const memos = new Map()

    for (let i = 0; i < MAX_SESSION_WINDOWS + 5; i++) {
      advanceSessionTranscriptWindow(memos, `session-${i}`, transcript(400, heavyChars))
    }

    expect(memos.size).toBeLessThanOrEqual(MAX_SESSION_WINDOWS)
    expect(memos.has('session-0')).toBe(false)
    expect(memos.has(`session-${MAX_SESSION_WINDOWS + 4}`)).toBe(true)
  })
})

describe('alignToBranchGroup', () => {
  const messages = [message('u-1', 10), message('a-1', 10, 'g'), message('a-2', 10, 'g'), message('u-2', 10)]

  it('widens a cut that lands mid-group back to the group start', () => {
    expect(alignToBranchGroup(messages, 2)).toBe(1)
  })

  it('leaves a cut on a non-branch message alone', () => {
    expect(alignToBranchGroup(messages, 3)).toBe(3)
  })

  it('clamps out-of-range indices', () => {
    expect(alignToBranchGroup(messages, -5)).toBe(0)
    expect(alignToBranchGroup(messages, 99)).toBe(messages.length)
  })
})

// Regression guard for #90473 / #96606 / #96875: for a LIGHT transcript (the
// reported shape — a long chat of short messages, e.g. 142 turns), the store
// window must surface messages[0] (the opening user greeting) as the first
// rendered message. The 30-message floor and the weight budget both keep a
// light transcript uncut, so paging to the top can never drop the oldest user
// turn through the window slice.
describe('opening user message is the first rendered message (light transcript)', () => {
  const light = (count: number): ChatMessage[] => transcript(count, 20)

  it('selectTranscriptWindow keeps messages[0] first when the whole transcript is light', () => {
    const messages = light(142)

    const window = selectTranscriptWindow(messages)

    expect(window.windowed).toBe(false)
    expect(window.messages[0]).toBe(messages[0])
  })

  it('growing the window terminates at the full transcript with messages[0] still first', () => {
    const messages = light(142)

    let pages = 1
    let window = selectTranscriptWindow(messages, pages)

    while (window.windowed && pages < 100) {
      window = selectTranscriptWindow(messages, ++pages)
    }

    expect(window.windowed).toBe(false)
    expect(window.messages).toHaveLength(messages.length)
    // The first user message is the head of the fully-rendered transcript.
    expect(window.messages[0]).toBe(messages[0])
  })

  it('advanceTranscriptWindow also surfaces messages[0] once pages cover the transcript', () => {
    const messages = light(142)

    let pages = 1
    let state = advanceTranscriptWindow(null, messages, pages)

    while (state.window.windowed && pages < 100) {
      state = advanceTranscriptWindow(state, messages, ++pages)
    }

    expect(state.window.windowed).toBe(false)
    expect(state.window.messages[0]).toBe(messages[0])
  })
})
