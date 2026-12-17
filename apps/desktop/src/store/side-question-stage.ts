import { atom } from 'nanostores'

/**
 * A side question staged from highlighted transcript prose.
 *
 * Selecting text in a reply and choosing "Ask a side question" stages the
 * excerpt here; the composer of the SAME pane and session shows it as a card
 * with its own question field. Nothing is sent until the user asks, the
 * composer draft is never touched, and the question goes out as `/btw` (a
 * conversation snapshot answers it while the live turn keeps running).
 *
 * One staged question per pane (composer surface). The selection pins the
 * pane and session it was made in: a card only renders, and a question only
 * sends, while that pane still shows that session, so a stale tile selection
 * can never cross into another chat.
 */

/** Longest excerpt carried into the question; the rest is cut with an ellipsis. */
export const SIDE_QUESTION_EXCERPT_MAX = 600

/** How much of the turn's prompt names the excerpt's turn. */
const ATTRIBUTION_MAX = 60

export interface StagedSideQuestion {
  question?: string
  /** The composer surface (pane) the selection was made in. */
  surfaceId: string
  /** The session that pane showed when the selection was made. */
  sessionId: string
  messageId: string
  role: 'assistant' | 'user'
  /** Start of the prompt that opened the excerpt's turn ('' when unknown). */
  turnPrompt: string
  excerpt: string
  truncated: boolean
}

export type SideQuestionCapture =
  | { ok: true; staged: StagedSideQuestion }
  | { ok: false; reason: 'empty' | 'outside-transcript' | 'spans-messages' }

/** Keyed by composer surface id. */
export const $stagedSideQuestions = atom<Record<string, StagedSideQuestion>>({})

const clip = (text: string, max: number): { text: string; truncated: boolean } => {
  const chars = Array.from(text)

  return chars.length > max
    ? { text: `${chars.slice(0, max).join('').trimEnd()}…`, truncated: true }
    : { text, truncated: false }
}

const closestElement = (node: Node | null): Element | null =>
  node ? (node instanceof Element ? node : node.parentElement) : null

/** The prompt of the turn an assistant message answers: the nearest user message above it. */
function turnPromptFor(message: Element, viewport: Element): string {
  if (message.getAttribute('data-role') === 'user') {
    return ''
  }

  const users = Array.from(viewport.querySelectorAll('[data-role="user"][data-message-id]'))
  let prompt: Element | null = null

  for (const user of users) {
    if (user.compareDocumentPosition(message) & Node.DOCUMENT_POSITION_FOLLOWING) {
      prompt = user
    }
  }

  const text = (prompt?.querySelector('[data-slot="user-prompt-text"]')?.textContent ?? '').replace(/\s+/g, ' ').trim()

  return clip(text, ATTRIBUTION_MAX).text
}

/**
 * Resolve a live DOM selection to a stageable excerpt. The selection must lie
 * inside ONE message of ONE transcript that names its pane and session.
 */
export function captureSideQuestion(
  selection: Pick<Selection, 'rangeCount' | 'getRangeAt' | 'toString'> | null
): SideQuestionCapture {
  const raw = selection?.toString() ?? ''
  const normalized = raw
    .replace(/\r\n?/g, '\n')
    .replace(/[ \t]+\n/g, '\n')
    .replace(/\n{3,}/g, '\n\n')
    .trim()

  if (!selection || !selection.rangeCount || !normalized) {
    return { ok: false, reason: 'empty' }
  }

  const range = selection.getRangeAt(0)
  const start = closestElement(range.startContainer)
  const end = closestElement(range.endContainer)
  const viewport = start?.closest('[data-side-question-surface]')
  const message = start?.closest('[data-message-id][data-role]')

  if (!viewport || !message || end?.closest('[data-side-question-surface]') !== viewport) {
    return { ok: false, reason: 'outside-transcript' }
  }

  if (end?.closest('[data-message-id][data-role]') !== message || selection.rangeCount > 1) {
    return { ok: false, reason: 'spans-messages' }
  }

  const surfaceId = viewport.getAttribute('data-side-question-surface') ?? ''
  const sessionId = viewport.getAttribute('data-side-question-session') ?? ''

  if (!surfaceId || !sessionId) {
    return { ok: false, reason: 'outside-transcript' }
  }

  const { text, truncated } = clip(normalized, SIDE_QUESTION_EXCERPT_MAX)

  return {
    ok: true,
    staged: {
      surfaceId,
      sessionId,
      messageId: message.getAttribute('data-message-id') ?? '',
      role: message.getAttribute('data-role') === 'user' ? 'user' : 'assistant',
      turnPrompt: turnPromptFor(message, viewport),
      excerpt: text,
      truncated
    }
  }
}

/** Marks the element holding a pane's transcript with the pane and the chat it shows, so a
 *  highlighted excerpt is pinned to both. */
export function sideQuestionScopeAttrs(surfaceId: null | string, sessionId: null | string | undefined, enabled = true) {
  if (!enabled) {
    return {}
  }

  return {
    'data-side-question-session': sessionId || undefined,
    'data-side-question-surface': surfaceId || undefined
  }
}

export function stageSideQuestion(staged: StagedSideQuestion) {
  $stagedSideQuestions.set({ ...$stagedSideQuestions.get(), [staged.surfaceId]: staged })
}

export function clearStagedSideQuestion(surfaceId: string) {
  const { [surfaceId]: _removed, ...rest } = $stagedSideQuestions.get()

  if (_removed) {
    $stagedSideQuestions.set(rest)
  }
}

/** The staged question a pane may show: only while it still shows the session it was staged in. */
export function stagedSideQuestionFor(
  staged: Record<string, StagedSideQuestion>,
  surfaceId: null | string,
  sessionId: null | string | undefined
): StagedSideQuestion | null {
  const entry = surfaceId ? staged[surfaceId] : undefined

  return entry && sessionId && entry.sessionId === sessionId ? entry : null
}

/**
 * The `/btw` text sent for a staged question: the user's question, then the
 * quoted excerpt attributed to its turn so the snapshot answer knows what
 * "this" refers to.
 */
export function sideQuestionText(staged: StagedSideQuestion, question: string, attribution: string): string {
  const quoted = staged.excerpt
    .split('\n')
    .map(line => (line ? `> ${line}` : '>'))
    .join('\n')

  return `/btw ${question.trim()}\n\n${attribution}\n${quoted}`
}
