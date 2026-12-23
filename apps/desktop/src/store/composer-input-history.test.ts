import { beforeEach, describe, expect, it } from 'vitest'

import {
  $perSessionBrowse,
  browseBackward,
  browseForward,
  deriveUserHistory,
  isBrowsingHistory,
  resetBrowseState
} from './composer-input-history'

const SESSION_A = 'session-a'
const SESSION_B = 'session-b'

// Newest-first user text ring, what the caller passes to browse*.
const HISTORY = ['third', 'second', 'first']

const MSG = (role: string, text: string) => ({ id: '', role, text })

beforeEach(() => {
  $perSessionBrowse.set({})
})

describe('deriveUserHistory', () => {
  it('returns user messages newest-first with empty/whitespace skipped', () => {
    const messages = [MSG('user', '   '), MSG('assistant', 'hi'), MSG('user', 'first'), MSG('user', 'second')]

    expect(deriveUserHistory(messages, m => m.text)).toEqual(['second', 'first'])
  })
})

describe('browseBackward', () => {
  it('returns null when history is empty', () => {
    expect(browseBackward(SESSION_A, '', [])).toBeNull()
  })

  it('returns the most recent entry on first press and saves the draft', () => {
    const result = browseBackward(SESSION_A, 'unsent draft', HISTORY)

    expect(result).toBe('third')
    expect($perSessionBrowse.get()[SESSION_A]!.draftSnapshot).toBe('unsent draft')
  })

  it('moves to older entries on subsequent presses and stops at the oldest', () => {
    expect(browseBackward(SESSION_A, '', HISTORY)).toBe('third')
    expect(browseBackward(SESSION_A, '', HISTORY)).toBe('second')
    expect(browseBackward(SESSION_A, '', HISTORY)).toBe('first')
    expect(browseBackward(SESSION_A, '', HISTORY)).toBeNull()
  })

  it('uses caller-provided history, not a mirrored ring', () => {
    // The store never owns the ring — the caller passes it every press.
    // If the ring changes between presses (e.g. a new message was sent),
    // the next press sees the updated ring and the cursor continues
    // from where it was within it.
    expect(browseBackward(SESSION_A, '', ['youngest', 'older'])).toBe('youngest')

    // Caller added a new message; ring is now [brand-new, youngest, older].
    // Cursor was at 0, next press advances to 1 -> "youngest".
    expect(browseBackward(SESSION_A, '', ['brand-new', 'youngest', 'older'])).toBe('youngest')

    // One more press -> "older".
    expect(browseBackward(SESSION_A, '', ['brand-new', 'youngest', 'older'])).toBe('older')
  })
})

describe('browseForward', () => {
  it('returns null when not browsing', () => {
    expect(browseForward(SESSION_A, '', HISTORY)).toBeNull()
  })

  it('moves toward the present', () => {
    browseBackward(SESSION_A, 'draft', HISTORY) // cursor 0 -> 'third'
    browseBackward(SESSION_A, '', HISTORY) // cursor 1 -> 'second'

    expect(browseForward(SESSION_A, '', HISTORY)).toEqual({
      text: 'third',
      returnedToPresent: false
    })
  })

  it('restores the saved draft and resets when reaching the present', () => {
    browseBackward(SESSION_A, 'my original draft', HISTORY)

    const result = browseForward(SESSION_A, '', HISTORY)

    expect(result).toEqual({ text: 'my original draft', returnedToPresent: true })
    expect(isBrowsingHistory(SESSION_A)).toBe(false)
  })
})

describe('in-progress edits survive recall navigation', () => {
  // The caller passes the LIVE composer text on every press (what the user
  // sees on the entry being left), exactly like the ArrowUp/ArrowDown handlers
  // in the composer do via liveComposerDraft.
  it('banks the edit when stepping away and restores it when stepping back', () => {
    // The reported flow: recall the newest entry, edit it, then press ArrowUp
    // again (one entry too far). The edit must not be lost.
    expect(browseBackward(SESSION_A, '', HISTORY)).toBe('third')
    expect(browseBackward(SESSION_A, 'third EDITED', HISTORY)).toBe('second')

    // ArrowDown back onto the entry restores the edit, not the raw text.
    expect(browseForward(SESSION_A, 'second', HISTORY)).toEqual({
      text: 'third EDITED',
      returnedToPresent: false
    })
  })

  it('keeps edits of every visited entry independently', () => {
    browseBackward(SESSION_A, '', HISTORY) // 0: shows 'third'
    browseBackward(SESSION_A, 'third+edit', HISTORY) // banks 0, shows 'second'
    browseBackward(SESSION_A, 'second+edit', HISTORY) // banks 1, shows 'first'

    expect(browseForward(SESSION_A, 'first', HISTORY)).toEqual({ text: 'second+edit', returnedToPresent: false })
    expect(browseForward(SESSION_A, 'second+edit', HISTORY)).toEqual({ text: 'third+edit', returnedToPresent: false })
    expect(browseForward(SESSION_A, 'third+edit', HISTORY)).toEqual({ text: '', returnedToPresent: true })
  })

  it('does not bank an emptied composer: the raw entry stays reachable', () => {
    browseBackward(SESSION_A, '', HISTORY) // 0: 'third'
    browseBackward(SESSION_A, '', HISTORY) // user cleared it; nothing banked, shows 'second'

    // Back onto the entry: the sent text is still there, not a permanent blank.
    expect(browseForward(SESSION_A, 'second', HISTORY)).toEqual({ text: 'third', returnedToPresent: false })
  })

  it('keeps an earlier edit when a later entry is emptied', () => {
    browseBackward(SESSION_A, '', HISTORY) // 0: 'third'
    browseBackward(SESSION_A, 'third EDITED', HISTORY) // banks 0, shows 'second'
    browseBackward(SESSION_A, '', HISTORY) // clears 'second'; nothing banked at 1, shows 'first'

    expect(browseForward(SESSION_A, 'first', HISTORY)).toEqual({ text: 'second', returnedToPresent: false })
    // The edit banked at entry 0 survives the whole walk.
    expect(browseForward(SESSION_A, 'second', HISTORY)).toEqual({ text: 'third EDITED', returnedToPresent: false })
  })

  it('does not bank on the first press (the pre-browse draft is the snapshot)', () => {
    browseBackward(SESSION_A, 'pre-browse draft', HISTORY) // 0: 'third'

    expect($perSessionBrowse.get()[SESSION_A]!.edits).toEqual({})
    expect($perSessionBrowse.get()[SESSION_A]!.draftSnapshot).toBe('pre-browse draft')
  })

  it('a re-edited entry keeps the latest edit', () => {
    browseBackward(SESSION_A, '', HISTORY) // 0: 'third'
    browseBackward(SESSION_A, 'edit v1', HISTORY) // banks 0='edit v1', shows 'second'

    expect(browseForward(SESSION_A, 'second', HISTORY)).toEqual({ text: 'edit v1', returnedToPresent: false })

    browseBackward(SESSION_A, 'edit v2', HISTORY) // re-edit, banks 0='edit v2'

    expect(browseForward(SESSION_A, 'second', HISTORY)).toEqual({ text: 'edit v2', returnedToPresent: false })
  })

  it('resetBrowseState clears the banked edits too', () => {
    browseBackward(SESSION_A, '', HISTORY)
    browseBackward(SESSION_A, 'third EDITED', HISTORY)
    resetBrowseState(SESSION_A)

    expect($perSessionBrowse.get()[SESSION_A]).toEqual({ cursor: -1, draftSnapshot: '', edits: {} })
    // A fresh browse shows the raw ring again.
    expect(browseBackward(SESSION_A, '', HISTORY)).toBe('third')
  })
})

describe('per-session isolation', () => {
  it('tracks cursor and draft independently per session', () => {
    browseBackward(SESSION_A, 'draft-a', HISTORY)
    browseBackward(SESSION_A, '', HISTORY) // older

    browseBackward(SESSION_B, 'draft-b', HISTORY)

    const a = $perSessionBrowse.get()[SESSION_A]!
    const b = $perSessionBrowse.get()[SESSION_B]!

    expect(a.cursor).toBe(1)
    expect(a.draftSnapshot).toBe('draft-a')
    expect(b.cursor).toBe(0)
    expect(b.draftSnapshot).toBe('draft-b')
  })
})

describe('session switch behavior', () => {
  it('resets the previous session cursor and lets the new session derive its own ring', () => {
    // Session A: user browsed into the past
    browseBackward(SESSION_A, '', HISTORY)
    expect(isBrowsingHistory(SESSION_A)).toBe(true)

    // Caller switches to session B; resets A's browse state
    resetBrowseState(SESSION_A)

    // Session B's ring is derived from B's messages, not A's
    const sessionBMessages = [MSG('user', 'hello-b'), MSG('user', 'world-b')]
    const sessionBHistory = deriveUserHistory(sessionBMessages, m => m.text)

    expect(browseBackward(SESSION_B, '', sessionBHistory)).toBe('world-b')
    expect(browseBackward(SESSION_B, '', sessionBHistory)).toBe('hello-b')
    expect(isBrowsingHistory(SESSION_A)).toBe(false)
  })
})
