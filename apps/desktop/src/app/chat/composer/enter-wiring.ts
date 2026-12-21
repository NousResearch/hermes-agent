import { SLASH_COMMAND_RE } from '@hermes/shared'
import type { KeyboardEvent } from 'react'

import { $composerEnterSends, $composerSendPrefs } from '@/store/composer-prefs'

import { composerPressInput } from './composer-send-policy'
import { liveComposerDraft } from './composer-utils'
import type { ComposerSendGestures } from './hooks/use-composer-send-gestures'
import { enterLocked } from './paused-reply'

export interface ModEnterDeps {
  busy: boolean
  disabled: boolean
  draftRef: { current: string }
  editorRef: { current: HTMLDivElement | null }
  queueDraft: () => void
  setComposerText: (text: string) => void
  submitDraft: () => void
}

/** Cmd/Ctrl+Enter sends when idle, queues a follow-up while a turn runs — and in
 *  multiline mode it is the only submit chord, so a slash command goes at once. */
export function submitOnModEnter(event: KeyboardEvent<HTMLDivElement>, deps: ModEnterDeps): boolean {
  if (!(event.key === 'Enter' && (event.metaKey || event.ctrlKey) && !event.shiftKey)) {
    return false
  }

  event.preventDefault()

  if (deps.disabled) {
    return true
  }

  if (!deps.busy) {
    deps.submitDraft()

    return true
  }

  // As with plain Enter, source the just-typed content from the DOM so a fast
  // keypress cannot queue a stale draft.
  const editorText = liveComposerDraft(deps.editorRef.current, deps.draftRef.current)

  if (editorText !== deps.draftRef.current) {
    deps.draftRef.current = editorText
    deps.setComposerText(editorText)
  }

  if ($composerEnterSends.get() === false && SLASH_COMMAND_RE.test(editorText.trim())) {
    deps.submitDraft()

    return true
  }

  deps.queueDraft()

  return true
}

/** True when the key belongs to the multiline-first send policy. */
export function onMultilineEnter(event: KeyboardEvent<HTMLDivElement>, deps: MultilineEnterDeps): boolean {
  if (event.key !== 'Enter' || event.metaKey || event.ctrlKey || $composerEnterSends.get() !== false) {
    return false
  }

  runMultilineEnter(event, deps)

  return true
}

export function runMultilineEnter(event: KeyboardEvent<HTMLDivElement>, deps: MultilineEnterDeps): void {
  const editorText = liveComposerDraft(deps.editorRef.current, deps.draftRef.current)
  const trimmed = editorText.trim()
  const intent = deps.gestures.resolvePress(
    composerPressInput(event, {
      attachmentCount: deps.attachmentCount,
      blocked: deps.blocked,
      busy: deps.busy,
      text: trimmed
    })
  )

  if (intent === 'native') {
    return
  }

  event.preventDefault()

  if (intent === 'nothing' || intent === 'deferPause') {
    return
  }

  if (intent === 'armSteer') {
    // First press of the chord: a line break when the user kept the break on,
    // otherwise nothing — the second press is the one that steers.
    if ($composerSendPrefs.get().enterNewline) {
      event.currentTarget.ownerDocument.execCommand('insertLineBreak')
      deps.flushEditorToDraft(event.currentTarget)
    }

    return
  }

  if (intent === 'newline') {
    // The edit a native Shift+Enter makes: one line break, the undo point banked
    // by the editor's beforeinput, no message sent.
    event.currentTarget.ownerDocument.execCommand('insertLineBreak')
    deps.flushEditorToDraft(event.currentTarget)

    return
  }

  if (deps.disabled) {
    return
  }

  if (intent === 'steer') {
    deps.flushEditorToDraft(event.currentTarget)
    deps.steerDraft('steer')

    return
  }

  if (intent === 'queue') {
    deps.flushEditorToDraft(event.currentTarget)
    deps.queueDraft()

    return
  }

  // A double tap or a typing pause asked to send: the grace window decides
  // whether it waits (send_grace_for) or goes now.
  if (intent === 'doubleTap' || intent === 'pause') {
    deps.flushEditorToDraft(event.currentTarget)

    if (deps.gestures.commitGestureSend(intent)) {
      return
    }
  }

  // A press while a send waits confirms it (`commitOnPress`): commit the one
  // send and take its timer with it.
  if (intent === 'submit') {
    deps.gestures.confirmGraceSend()

    return
  }

  deps.submitDraft()
}

export interface MultilineEnterDeps {
  attachmentCount: number
  /** Compacting, a blocking prompt, a queued-turn edit, or no steer handler. */
  blocked: boolean
  busy: boolean
  disabled: boolean
  draftRef: { current: string }
  editorRef: { current: HTMLDivElement | null }
  flushEditorToDraft: (editor: HTMLDivElement) => void
  gestures: ComposerSendGestures
  queueDraft: () => void
  steerDraft: (mode?: 'interrupt' | 'steer') => void
  submitDraft: () => void
}

export interface PlainEnterDeps {
  attachmentsCount: number
  blockPendingPaste: () => boolean
  busy: boolean
  deliverQueuedNow: (id: string) => unknown
  disabled: boolean
  draftRef: { current: string }
  drainNextQueued: () => unknown
  editorRef: { current: HTMLDivElement | null }
  queueEditId?: string
  queuedPrompts: readonly { id: string }[]
  replyPaused: boolean
  sessionLoading: boolean
  submitDraft: () => void
}

/** The plain-Enter path: send, drain the queue, or deliver a queued turn. */
export function submitOnPlainEnter(event: KeyboardEvent<HTMLDivElement>, deps: PlainEnterDeps): boolean {
  if (event.key !== 'Enter' || event.shiftKey) {
    return false
  }

  event.preventDefault()

  // Decide from the DOM, not React state. `hasComposerPayload` is derived from the
  // AUI composer state, which lags the latest keystroke by a render, so on fast
  // typing / IME the just-typed text isn't in state yet. submitDraft() re-syncs.
  const editorText = liveComposerDraft(deps.editorRef.current, deps.draftRef.current)
  const hasLivePayload = editorText.trim().length > 0 || deps.attachmentsCount > 0

  if (isEnterBlocked(deps.sessionLoading, deps.disabled, deps.replyPaused, deps.blockPendingPaste)) {
    return true
  }

  if (!deps.busy && !hasLivePayload && deps.queuedPrompts.length > 0) {
    void deps.drainNextQueued()

    return true
  }

  // Empty Enter while busy: with prompts queued this is the double-send, the
  // second Enter delivering the head of the queue now. With nothing queued it
  // stays a no-op — interrupting is explicit (Stop/Esc), never a stray Enter.
  if (deps.busy && !hasLivePayload) {
    const head = deps.queuedPrompts.find(entry => entry.id !== deps.queueEditId)

    if (head) {
      void deps.deliverQueuedNow(head.id)
    }

    return true
  }

  deps.submitDraft()

  return true
}

function isEnterBlocked(
  sessionLoading: boolean,
  disabled: boolean,
  replyPaused: boolean,
  blockPendingPaste: () => boolean
): boolean {
  return sessionLoading || enterLocked(disabled, replyPaused) || blockPendingPaste()
}
