import { type RefObject, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'

import type { HermesGateway } from '@/hermes'
import { useResizeObserver } from '@/hooks/use-resize-observer'
import { hasCredentialShape } from '@/lib/browser-client-log-redaction'
import { type ChatMessage, chatMessageText } from '@/lib/chat-messages'
import { deriveUserHistory } from '@/store/composer-input-history'
import { $gatewaySocketStates } from '@/store/gateway-socket-states'

import { completionOwner } from './hooks/completion-route'
import {
  loadPromptHistory,
  onPromptHistoryForget,
  promptHistoryEntries,
  rememberPrompt,
  suggestFromHistory
} from './prompt-history'
import { composerPlainText, insertComposerContentsAtCaret } from './rich-editor'
import { useComposerScope } from './scope'

interface Ghost {
  text: string
  suffix: string
}

/** Copied from the editor so the ghost's hidden copy of the draft wraps exactly as the draft does. */
const MIRRORED_STYLES = [
  'fontFamily',
  'fontSize',
  'fontWeight',
  'letterSpacing',
  'lineHeight',
  'paddingBottom',
  'paddingLeft',
  'paddingRight',
  'paddingTop',
  'textAlign',
  'direction',
  'tabSize'
] as const

/** Whether the collapsed caret sits at the very end of the editor's content. */
function caretAtEnd(editor: HTMLElement): boolean {
  const selection = window.getSelection()

  if (!selection || selection.rangeCount === 0) {
    return false
  }

  const caret = selection.getRangeAt(0)

  if (!caret.collapsed || (selection.rangeCount > 1 && !selection.isCollapsed)) {
    return false
  }

  if (!editor.contains(caret.endContainer)) {
    return false
  }

  const rest = document.createRange()

  rest.setStart(caret.endContainer, caret.endOffset)
  rest.setEnd(editor, editor.childNodes.length)

  return rest.toString() === ''
}

// Return only the last line that extends the prefix. Splitting a pasted log into
// every one of its lines on each selection change can itself take a frame.
function matchingLine(text: string, line: string): null | string {
  const boundary = `\n${line}`
  let start = 0
  let match = -1

  do {
    const end = start + line.length

    if (text.startsWith(line, start) && end < text.length && text[end] !== '\n') {
      match = start
    }

    start = text.indexOf(boundary, start) + 1
  } while (start > 0)

  if (match === -1) {
    return null
  }

  const newline = text.indexOf('\n', match)

  return newline < 0 ? text.slice(match) : text.slice(match, newline)
}

type Approvals = WeakMap<ChatMessage['parts'], string>

function localMatch(messages: readonly ChatMessage[], line: string, approved: Approvals): null | string {
  for (let i = messages.length - 1; i >= 0; i--) {
    const message = messages[i]!

    if (message.role !== 'user') {
      continue
    }

    const text = chatMessageText(message).trim()
    const previous = approved.get(message.parts)

    if (previous !== undefined && previous !== text) {
      approved.delete(message.parts)
    }

    const match = matchingLine(text, line)

    if (match === null) {
      continue
    }

    // A credential on a different line still disqualifies the entire prompt.
    if (previous !== text) {
      if (hasCredentialShape(text)) {
        continue
      }

      approved.set(message.parts, text)
    }

    return match
  }

  return null
}

// No argument requests the full list. A line requests just enough to complete it.
type HistoryCandidates = (line?: string) => readonly string[]

/** The suggestion for the editor as it is right now, or null. Plain-text drafts only: a chip's
 *  rendered width differs from its text, so the ghost could not line up behind it. */
function ghostFor(editor: HTMLElement, candidates: HistoryCandidates): Ghost | null {
  const eligible =
    editor.ownerDocument.activeElement === editor && !editor.querySelector('[data-ref-text]') && caretAtEnd(editor)
  const text = eligible ? composerPlainText(editor) : ''
  const line = text.slice(text.lastIndexOf('\n') + 1)
  const suffix = suggestFromHistory(text, candidates(line))

  return suffix ? { suffix, text } : null
}

/**
 * The CLI's history auto-suggest for the composer: typing the start of a prompt
 * sent before (this chat's, or any surface's via the shared prompt history)
 * shows the rest as dim ghost text; Tab, Right arrow or End takes it
 * ({@link HistoryGhost} paints it and owns the keys). Tab is taken only while a
 * suffix is actually painted, so a second Tab moves focus as it always did.
 */
export function useHistorySuggestion({
  enabled = true,
  gateway,
  profile,
  sessionId
}: {
  /** False while composer autopredict is off: nothing paints, so do not fetch the history. */
  enabled?: boolean
  gateway: HermesGateway | null | undefined
  profile: null | string | undefined
  sessionId: null | string | undefined
}) {
  const scope = useComposerScope()
  const argsRef = useRef({ gateway, profile, sessionId })
  argsRef.current = { gateway, profile, sessionId }

  useEffect(() => {
    if (enabled && gateway) {
      loadPromptHistory(gateway, completionOwner(sessionId), profile)
    }
  }, [enabled, gateway, profile, sessionId])

  const candidates = useMemo<HistoryCandidates>(() => {
    // Only local approvals live here. Recheck the exact text even when the
    // same parts array is reused, and never cache rejected or shared prompts.
    const approved: Approvals = new WeakMap()

    return (line?: string) => {
      // Resolve on every lookup, including empty focus: the shared history
      // may have expired or switched owner before the first keystroke.
      const owner = completionOwner(sessionId)

      if (gateway) {
        loadPromptHistory(gateway, owner, profile)
      }

      if (line === undefined) {
        return [
          ...deriveUserHistory(scope.$messages.get(), chatMessageText).filter(text => !hasCredentialShape(text)),
          ...promptHistoryEntries(owner, profile, gateway)
        ]
      }

      if (!line.trim()) {
        return []
      }

      const match = localMatch(scope.$messages.get(), line, approved)

      return match === null ? promptHistoryEntries(owner, profile, gateway) : [match]
    }
  }, [gateway, profile, scope, sessionId])

  const remember = useCallback((text: string) => {
    const { gateway: gw, profile: p, sessionId: sid } = argsRef.current

    rememberPrompt(gw ?? null, completionOwner(sid), p, text)
  }, [])

  return { candidates, remember }
}

/** Plain Tab, Right arrow or End, unmodified, outside an IME gesture: the keys that complete a
 *  painted suffix. Every other Tab (Shift/Ctrl/Alt/Meta, composing) stays the browser's own. */
function isAcceptKey(event: KeyboardEvent): boolean {
  return (
    (event.key === 'Tab' || event.key === 'ArrowRight' || event.key === 'End') &&
    !event.metaKey &&
    !event.ctrlKey &&
    !event.altKey &&
    !event.shiftKey &&
    !event.isComposing
  )
}

export function HistoryGhost({
  candidates,
  disabled,
  editorRef,
  onBeforeAccept,
  trigger
}: {
  candidates: HistoryCandidates
  disabled: boolean
  editorRef: RefObject<HTMLDivElement | null>
  /** Banks the pre-accept draft so Undo takes the accepted text back out. */
  onBeforeAccept: () => void
  /** An open `/` or `@` completion list owns the keys and the draft's tail. */
  trigger: unknown
}) {
  const [ghost, setGhost] = useState<Ghost | null>(null)
  const overlayRef = useRef<HTMLDivElement | null>(null)
  // The suffix the user can actually see; only that is taken.
  const paintedRef = useRef<null | string>(null)
  const suppressed = disabled || Boolean(trigger)
  const beforeAcceptRef = useRef(onBeforeAccept)
  beforeAcceptRef.current = onBeforeAccept
  // Retract the taken suffix before the frame that would repaint it: a Tab pressed again in the
  // same tick must fall through to focus, not re-match (or re-take) a ghost already completed.
  const clearPainted = useCallback(() => {
    paintedRef.current = null
    setGhost(null)
  }, [])

  useEffect(() => {
    const editor = editorRef.current

    if (!editor || suppressed) {
      setGhost(null)

      return
    }

    let frame: number | undefined

    const compute = () => {
      frame = undefined
      const next = ghostFor(editor, candidates)

      setGhost(prev => (prev?.text === next?.text && prev?.suffix === next?.suffix ? prev : next))
    }

    // Typing, a programmatic clear or restore, and caret moves all land here;
    // one computation per frame.
    const schedule = () => {
      frame ??= window.requestAnimationFrame(compute)
    }

    const observer = new MutationObserver(schedule)
    const offSocket = $gatewaySocketStates.listen(() => {
      if (document.activeElement === editor) {
        schedule()
      }
    })
    // A just-sent prompt the owner did not keep must not stay painted.
    const offForget = onPromptHistoryForget(schedule)

    // On the editor itself, so it runs before the composer's own (root-delegated)
    // key handling, which then never sees an accepted key. The suggestion is
    // re-derived from the live editor, and taken only while that is what shows.
    const accept = (event: KeyboardEvent) => {
      const current = isAcceptKey(event) ? ghostFor(editor, candidates) : null

      if (!current || current.suffix !== paintedRef.current) {
        return
      }

      event.preventDefault()
      event.stopPropagation()
      beforeAcceptRef.current()
      clearPainted()
      insertComposerContentsAtCaret(editor, current.suffix)
      // The composer's input path syncs the draft from the editor.
      editor.dispatchEvent(new InputEvent('input', { bubbles: true, inputType: 'insertText' }))
    }

    observer.observe(editor, { characterData: true, childList: true, subtree: true })
    editor.addEventListener('keydown', accept)
    document.addEventListener('selectionchange', schedule)
    editor.addEventListener('focus', schedule)
    editor.addEventListener('blur', schedule)
    schedule()

    return () => {
      offSocket()
      offForget()
      observer.disconnect()
      editor.removeEventListener('keydown', accept)
      document.removeEventListener('selectionchange', schedule)
      editor.removeEventListener('focus', schedule)
      editor.removeEventListener('blur', schedule)

      if (frame !== undefined) {
        window.cancelAnimationFrame(frame)
      }
    }
  }, [candidates, clearPainted, editorRef, suppressed])

  // Lay the overlay exactly over the editor's text box, scrolled with it.
  const place = useCallback(() => {
    const editor = editorRef.current
    const overlay = overlayRef.current

    paintedRef.current = null

    if (!ghost || !editor || !overlay) {
      return
    }

    const computed = window.getComputedStyle(editor)

    for (const key of MIRRORED_STYLES) {
      overlay.style[key] = computed[key]
    }

    overlay.style.left = `${editor.offsetLeft + editor.clientLeft}px`
    overlay.style.top = `${editor.offsetTop + editor.clientTop}px`
    overlay.style.width = `${editor.clientWidth}px`
    overlay.style.height = `${editor.clientHeight}px`
    overlay.scrollTop = editor.scrollTop

    // The suggestion stays on the caret's line, clipped at the edge as in a
    // terminal. Where it cannot start there, it is not shown, nor taken.
    const [typed, rest] = [overlay.firstElementChild, overlay.lastElementChild]
    const typedEnd = typed?.getClientRects()
    const restStart = rest?.getClientRects()[0]
    const onCaretLine = Boolean(
      typedEnd?.length && restStart && Math.abs(typedEnd[typedEnd.length - 1]!.top - restStart.top) < 2
    )

    overlay.style.visibility = onCaretLine ? '' : 'hidden'
    paintedRef.current = onCaretLine ? ghost.suffix : null
  }, [editorRef, ghost])

  // The buttons of a running turn narrow the editor while the suggestion stays the same.
  useResizeObserver(place, editorRef)

  useLayoutEffect(() => {
    const editor = editorRef.current
    const overlay = overlayRef.current

    place()

    if (!ghost || !editor || !overlay) {
      return
    }

    const sync = () => {
      overlay.scrollTop = editor.scrollTop
    }

    editor.addEventListener('scroll', sync)

    return () => editor.removeEventListener('scroll', sync)
  }, [editorRef, ghost, place])

  if (!ghost) {
    return null
  }

  return (
    <div
      aria-hidden
      className="pointer-events-none absolute overflow-hidden whitespace-pre-wrap break-words [overflow-wrap:anywhere]"
      data-slot="composer-history-ghost"
      ref={overlayRef}
    >
      <span className="invisible">{ghost.text}</span>
      {/* Out of flow, at its static spot right after the draft: it never re-wraps the hidden copy. */}
      <span className="absolute whitespace-pre text-muted-foreground/70">{ghost.suffix}</span>
    </div>
  )
}
