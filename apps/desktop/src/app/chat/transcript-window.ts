import type { ChatMessage } from '@/lib/chat-messages'
import { messageStoreWeight } from '@/lib/render-weight'

/**
 * Bound what reaches assistant-ui at all.
 *
 * Rendering the full transcript of an oversized session rebuilds an unbounded
 * runtime repository on every store update and exhausts the renderer's V8 heap
 * (#55191). The DOM budget in `thread/list.tsx` already bounds what PAINTS, but
 * every message still gets normalized into the repository first — so a session
 * only has to be heavy, not visible, to crash the window.
 *
 * The window spends the same currency as the DOM budget: render weight, not
 * message count. A count cap gets this wrong in both directions — measured on a
 * real 1,175-session store, a 400-message cap would disable itself on 37
 * sessions that are heavy but short (one was 133 messages / 1.05MB) while
 * engaging on 92 long-but-light sessions that were never at risk.
 */

/**
 * One window page, in render-weight units.
 *
 * Two DOM pages (the `RENDER_BUDGET` of 600 in `thread/list.tsx`). "Show
 * earlier" spends the DOM budget first, so the user pages through the
 * already-materialized window once more before this asks the store for more
 * — and the reported crash shape (~231K tokens ≈ 2,260 units) is windowed
 * rather than handed to the repository whole.
 */
export const TRANSCRIPT_WINDOW_BUDGET = 1200

/**
 * Floor on messages kept regardless of weight. A transcript of enormous turns
 * must still render the turn the user is having; without this a single
 * multi-megabyte tool result could window everything after it away.
 */
export const TRANSCRIPT_WINDOW_MIN_MESSAGES = 30

export interface TranscriptWindow {
  /** The tail assistant-ui is allowed to materialize. */
  messages: ChatMessage[]
  /** Store holds older messages than this window. */
  windowed: boolean
}

/**
 * Widen a cut backwards so it never lands inside an assistant branch group.
 *
 * `useRuntimeMessageRepository` records a group's fork point the first time it
 * sees the group (`branchParentByGroup`). A cut through the middle of a group
 * therefore anchors the surviving branches to whatever message happens to
 * precede them in the window — silently re-parenting a branch. Include the
 * whole group or none of it.
 */
export function alignToBranchGroup(messages: readonly ChatMessage[], start: number): number {
  if (start <= 0 || start >= messages.length) {
    return Math.max(0, Math.min(start, messages.length))
  }

  let aligned = start
  const group = messages[aligned].branchGroupId

  if (group) {
    while (aligned > 0 && messages[aligned - 1].branchGroupId === group) {
      aligned--
    }
  }

  // Keep a merged carrier's zero-span compaction boundary attached to its owning row.
  while (aligned > 0 && messages[aligned - 1].serverRowSpan === 0) {
    aligned--
  }

  return aligned
}

/**
 * Select the tail of the transcript that fits one window, grown by `pages`.
 *
 * Walks newest-first accumulating weight until the budget is met, keeps at
 * least MIN messages, then aligns the cut off a branch-group boundary.
 */
function selectTranscriptWindowWithBudget(messages: readonly ChatMessage[], budget: number): TranscriptWindow {
  if (messages.length === 0) {
    return { messages: messages as ChatMessage[], windowed: false }
  }

  let start = messages.length
  let weight = 0

  for (let i = messages.length - 1; i >= 0; i--) {
    weight += messageStoreWeight(messages[i].parts)
    start = i

    if (weight >= budget && messages.length - i >= TRANSCRIPT_WINDOW_MIN_MESSAGES) {
      break
    }
  }

  start = alignToBranchGroup(messages, start)

  if (start <= 0) {
    // Preserve reference identity when the whole transcript fits: handing React
    // a fresh array of the same messages re-renders the runtime for nothing.
    return { messages: messages as ChatMessage[], windowed: false }
  }

  return { messages: messages.slice(start), windowed: true }
}

export function selectTranscriptWindow(messages: readonly ChatMessage[], pages = 1): TranscriptWindow {
  return selectTranscriptWindowWithBudget(messages, TRANSCRIPT_WINDOW_BUDGET * Math.max(1, Math.floor(pages)))
}

/**
 * How far past the budget a window may grow before the cut moves again.
 * Half a page: each re-cut trims about this much, so streaming causes one
 * re-cut per ~half page of new content instead of one per flush.
 */
export const TRANSCRIPT_WINDOW_SLACK = TRANSCRIPT_WINDOW_BUDGET / 2

export interface TranscriptWindowState {
  /** Id of the window's first message; null while the transcript is uncut. */
  anchorId: null | string
  /** Effective weight ceiling for this sticky cut (at least `TRANSCRIPT_WINDOW_BUDGET * pages`). */
  budget?: number
  pages: number
  window: TranscriptWindow
}

/**
 * `selectTranscriptWindow` with a STICKY cut.
 *
 * A fresh weight-walk per store flush moves the cut forward as the streaming
 * tail grows — one message at a time, ~30x/s. Every slide re-indexes the whole
 * windowed transcript: each row of the thread now renders a DIFFERENT message
 * (full markdown re-parse + re-highlight per row) and the runtime repository
 * takes its O(window) rebuild path instead of the one-message update. That —
 * not the transcript's size — was the long-session collapse: below the budget
 * the window is pass-through and streaming is O(1); the flush the transcript
 * outgrew it, every token cost a whole-window re-render.
 *
 * So the cut is anchored to a message id and holds while the tail stays within
 * budget + slack. Streaming then costs a re-cut once per ~half page of content.
 * The anchor vanishing (session swap, compression rewrite) or a pages change
 * ("Show earlier") falls through to a fresh walk.
 */
function windowWeight(messages: readonly ChatMessage[], start: number): number {
  let weight = 0

  for (let i = messages.length - 1; i >= start; i--) {
    weight += messageStoreWeight(messages[i].parts)
  }

  return weight
}

/** Step strictly earlier than `prevStart` by one bounded page of store weight, branch-aligned. */
function expandWindowBefore(messages: readonly ChatMessage[], prevStart: number): TranscriptWindow {
  let start = prevStart
  let addedWeight = 0

  for (let i = prevStart - 1; i >= 0; i--) {
    addedWeight += messageStoreWeight(messages[i].parts)
    start = i

    if (addedWeight >= TRANSCRIPT_WINDOW_BUDGET) {
      break
    }
  }

  start = alignToBranchGroup(messages, start)

  if (start <= 0) {
    return { messages: messages as ChatMessage[], windowed: false }
  }

  return { messages: messages.slice(start), windowed: true }
}

interface PrevWindowHead {
  firstId: string
  pages: number
  passThroughBudget?: number
}

function holdStickyWindow(
  prev: Pick<TranscriptWindowState, 'anchorId'>,
  messages: readonly ChatMessage[],
  pages: number,
  stickyBudget: number
): null | TranscriptWindowState {
  const rawStart = prev.anchorId === null ? 0 : messages.findIndex(message => message.id === prev.anchorId)
  const start = rawStart > 0 ? alignToBranchGroup(messages, rawStart) : rawStart

  if (start === -1 || windowWeight(messages, start) > stickyBudget + TRANSCRIPT_WINDOW_SLACK) {
    return null
  }

  // #133569: the cut sits at the store head, so the window IS the whole store
  // and `windowed` must say false (otherwise Show earlier gates off REST backfill).
  if (start === 0) {
    return {
      anchorId: prev.anchorId,
      budget: stickyBudget,
      pages,
      window: { messages: messages as ChatMessage[], windowed: false }
    }
  }

  return {
    anchorId: prev.anchorId,
    budget: stickyBudget,
    pages,
    window: { messages: messages.slice(start), windowed: true }
  }
}

// HADESK-883: an explicit Show earlier step (`pages > prevPages`) must strictly
// reveal older rows whenever any precede the previous window — even if the
// visible tail outweighed `baseBudget` (MIN_MESSAGES floor, branch alignment,
// or REST backfill after a pass-through state dropped the strong memo).
function ensureBackwardStep(
  window: TranscriptWindow,
  messages: readonly ChatMessage[],
  pages: number,
  head: null | PrevWindowHead | undefined
): TranscriptWindow {
  if (!head || pages <= head.pages || !window.windowed) {
    return window
  }

  const prevStart = messages.findIndex(message => message.id === head.firstId)
  const nextStart = messages.length - window.messages.length

  return prevStart > 0 && nextStart >= prevStart ? expandWindowBefore(messages, prevStart) : window
}

// A pass-through expansion releases the source array, not the reader's budget.
function resolveStickySource(
  prev: null | TranscriptWindowState,
  prevHead: null | PrevWindowHead | undefined,
  messages: readonly ChatMessage[],
  pageCount: number
): null | Pick<TranscriptWindowState, 'anchorId' | 'budget' | 'pages'> {
  if (prev) {
    return prev
  }

  if (pageCount > 1 && prevHead?.passThroughBudget && prevHead.firstId === messages[0]?.id) {
    return { anchorId: null, budget: prevHead.passThroughBudget, pages: prevHead.pages }
  }

  return null
}

export function advanceTranscriptWindow(
  prev: null | TranscriptWindowState,
  messages: readonly ChatMessage[],
  pages = 1,
  prevHead?: null | PrevWindowHead
): TranscriptWindowState {
  const pageCount = Math.max(1, Math.floor(pages))
  const baseBudget = TRANSCRIPT_WINDOW_BUDGET * pageCount
  const sticky = resolveStickySource(prev, prevHead, messages, pageCount)
  const samePage = sticky?.pages === pages
  const stickyBudget = samePage ? Math.max(baseBudget, sticky.budget ?? baseBudget) : baseBudget

  if (samePage && messages.length > 0) {
    const held = holdStickyWindow(sticky, messages, pages, stickyBudget)

    if (held) {
      return held
    }
  }

  // Same-page streaming overflow on an expanded heavy transcript (`pages > 1`):
  // trim ~one slack unit off the top against `stickyBudget` instead of snapping
  // every expanded page back to the 30-message floor. Keep `pages === 1` on
  // `baseBudget` so heavy turns roll off naturally as the 30-message floor moves.
  const sameExpandedPage = samePage && pageCount > 1
  const walked = selectTranscriptWindowWithBudget(messages, sameExpandedPage ? stickyBudget : baseBudget)
  const head = prev?.window.messages.length ? { firstId: prev.window.messages[0].id, pages: prev.pages } : prevHead
  const window = ensureBackwardStep(walked, messages, pages, head)
  const cutStart = window.windowed ? messages.length - window.messages.length : 0
  const budget =
    pageCount <= 1
      ? baseBudget
      : sameExpandedPage
        ? stickyBudget
        : Math.max(baseBudget, windowWeight(messages, cutStart))

  return { anchorId: window.windowed ? window.messages[0].id : null, budget, pages, window }
}
/** How many sessions keep a sticky window before the oldest is evicted. */
export const MAX_SESSION_WINDOWS = 12

/**
 * A window state plus a weak identity reference to the exact source array it
 * was computed from. While the session store still owns that array, a warm
 * switch can reuse the exact `window.messages` slice and avoid rebuilding the
 * runtime. Once cold-session cleanup releases the store transcript, this memo
 * must not become an independent strong owner of every old tool result; the
 * bounded window slice in `state` is the only payload intentionally retained.
 */
export interface SessionWindowMemo {
  messages: WeakRef<readonly ChatMessage[]>
  state: TranscriptWindowState
}

/**
 * `advanceTranscriptWindow` with a STICKY cut that survives session switches.
 *
 * The previous single-slot state was nulled on every switch, so a warm
 * re-entry always re-ran the weight walk and rebuilt the windowed slice —
 * which re-indexed the whole windowed transcript (markdown re-parse +
 * re-highlight per row) even though nothing had changed. This keeps one memo
 * per windowed session:
 *
 * - Re-entering a session with the same live transcript array returns the
 *   cached windowed slice BY REFERENCE — the runtime repository and every
 *   message row stay mounted, so the switch is O(1).
 * - Re-entering with a changed transcript keeps the sticky cut (anchor still
 *   present, tail within budget + slack) instead of re-walking from scratch.
 * - The anchor vanishing (compression rewrite) or a pages change falls
 *   through to `advanceTranscriptWindow`'s existing fresh-walk behaviour.
 * - An unwindowed result is the source array itself, so caching it adds no
 *   identity benefit and would make `state.window.messages` a second strong
 *   owner of the complete transcript. Pass-through sessions are not memoized,
 *   except a cut that reached the store head: it keeps its anchor so the next
 *   flush holds the cut, and that store is within one window budget.
 *
 * The map is bounded (oldest session evicted) and source arrays are weakly held,
 * so cold-session cleanup can release the full transcript independently.
 */
// Primitive-only leading-row continuity per session memo map so pass-through
// sessions can drop their strong `SessionWindowMemo` (allowing cold-session GC)
// without losing the previous window's leading id across a subsequent REST
// backfill (`pages: N -> N+1`).
const headContinuityByMemos = new WeakMap<Map<string, SessionWindowMemo>, Map<string, PrevWindowHead>>()

function continuityMap(memos: Map<string, SessionWindowMemo>): Map<string, PrevWindowHead> {
  let map = headContinuityByMemos.get(memos)

  if (!map) {
    map = new Map()
    headContinuityByMemos.set(memos, map)
  }

  return map
}

export function advanceSessionTranscriptWindow(
  memos: Map<string, SessionWindowMemo>,
  sessionKey: string,
  messages: readonly ChatMessage[],
  pages = 1
): TranscriptWindowState {
  const memo = memos.get(sessionKey)

  // Warm re-visit with the identical live transcript and page count: reuse the
  // cached state wholesale, preserving the windowed slice reference.
  if (memo && memo.messages.deref() === messages && memo.state.pages === pages) {
    return memo.state
  }

  const continuity = continuityMap(memos)
  const state = advanceTranscriptWindow(memo?.state ?? null, messages, pages, continuity.get(sessionKey) ?? null)

  if (state.window.messages.length > 0) {
    continuity.set(sessionKey, {
      firstId: state.window.messages[0].id,
      pages,
      passThroughBudget: !state.window.windowed && pages > 1 ? state.budget : undefined
    })

    if (continuity.size > MAX_SESSION_WINDOWS) {
      const oldestHead = continuity.keys().next().value as string
      continuity.delete(oldestHead)
    }
  } else {
    continuity.delete(sessionKey)
  }

  if (!state.window.windowed && state.anchorId === null) {
    // The pass-through state already returns `messages` itself. Keeping it in
    // the component-local map would pin the complete source array after the
    // session store intentionally releases a cold transcript.
    memos.delete(sessionKey)

    return state
  }

  memos.set(sessionKey, { messages: new WeakRef(messages), state })

  if (memos.size > MAX_SESSION_WINDOWS) {
    const oldest = memos.keys().next().value as string
    memos.delete(oldest)
  }

  return state
}
