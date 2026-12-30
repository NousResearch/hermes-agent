import './reply-comments.css'

import { useStore } from '@nanostores/react'
import { type KeyboardEvent, type RefObject, useEffect, useLayoutEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'

import { transcriptSelection } from '@/app/context-menu/target'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { Popover, PopoverAnchor, PopoverContent } from '@/components/ui/popover'
import { Textarea } from '@/components/ui/textarea'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { browserUiScale, layoutViewport, toLayoutRect } from '@/lib/browser-zoom'
import { triggerHaptic } from '@/lib/haptics'
import { formatCombo } from '@/lib/keybinds/combo'
import { isTouchInteraction } from '@/lib/touch-interaction'
import { useStoreSelector } from '@/lib/use-session-slice'
import {
  $replyCommentBox,
  $replyComments,
  closeReplyComment,
  editReplyComment,
  openReplyComment,
  removeReplyComment,
  type ReplyComment,
  type ReplySelection,
  saveReplyComment,
  setReplyCommentText
} from '@/store/reply-comments'

import { release, sharedHighlight } from '../overlay/highlights'

import { requestComposerFocus } from './focus'
import { useVoiceRecorder } from './hooks/use-voice-recorder'
import { PortalMicButton } from './portal/portal-mic-button'
import { useComposerScope } from './scope'
import { transcribeVoiceClip } from './transcribe-voice-clip'

const HIGHLIGHT = 'hermes-reply-comment'
const CHIP_GAP = 6
const EDGE = 8
// Long enough for a drag, a double click or a touch handle to settle before the button appears.
const SELECTION_SETTLE_MS = 180
const NONE: ReplyComment[] = []

/** This composer has saved comments to send. */
export function useHasReplyComments(sessionKey: null | string | undefined): boolean {
  return useStoreSelector($replyComments, all => Boolean(sessionKey && all[sessionKey]?.length))
}

/** Comments on passages of this chat: the Reply button by a selection, the comment box, and the saved
 *  comments above the composer. `onSend` is the composer's own send. */
export function ReplyComments({ onSend, sessionKey }: { onSend: () => void; sessionKey: null | string | undefined }) {
  const { target } = useComposerScope()
  const comments = useStoreSelector($replyComments, all => (sessionKey && all[sessionKey]) || NONE)
  const open = useStore($replyCommentBox)
  const box = open && open.sessionKey === sessionKey && (open.composerTarget ?? 'main') === target ? open : null
  const listRef = useRef<HTMLDivElement | null>(null)

  useCommentHighlights(comments, box)

  return (
    <div ref={listRef}>
      <SavedComments boxId={box?.id} comments={comments} />
      {box ? (
        <CommentBox box={box} fallbackRef={listRef} key={box.id} onSend={onSend} target={target} />
      ) : (
        <SelectionReplyButton sessionKey={sessionKey} target={target} />
      )}
    </div>
  )
}

/** Keep the commented passages marked: focusing the box takes the browser's own selection away. */
function useCommentHighlights(comments: ReplyComment[], box: null | ReplyComment) {
  const boxRange = box?.range

  useEffect(() => {
    if (typeof Highlight !== 'function' || !CSS.highlights) {
      return
    }

    const ranges = [...comments.map(entry => entry.range), boxRange].filter(range => range !== undefined)
    const highlight = ranges.length ? sharedHighlight(HIGHLIGHT) : null

    ranges.forEach(range => highlight?.add(range))

    return () => release(HIGHLIGHT, ranges)
  }, [boxRange, comments])
}

function SavedComments({ boxId, comments }: { boxId?: string; comments: ReplyComment[] }) {
  const copy = useI18n().t.assistant.thread

  if (!comments.length) {
    return null
  }

  return (
    <ul
      aria-label={copy.replyComments}
      className="mx-1 mb-1 flex max-h-40 min-w-0 flex-col gap-0.5 overflow-y-auto rounded-lg border border-(--ui-stroke-tertiary) bg-(--ui-bg-elevated) p-1 text-[length:var(--conversation-caption-font-size)] leading-5"
      data-slot="composer-reply-comments"
    >
      {comments.map(entry => (
        <li
          className="flex min-w-0 items-start gap-1 rounded-md px-1.5 py-0.5 hover:bg-(--ui-control-hover-background)"
          key={entry.id}
        >
          <button
            aria-expanded={entry.id === boxId}
            aria-label={`${copy.replyCommentEdit}: ${entry.comment || entry.reply.excerpt}`}
            className="min-w-0 flex-1 bg-transparent text-left"
            onClick={() => editReplyComment(entry)}
            type="button"
          >
            <span className="flex min-w-0 items-center gap-2 text-(--ui-text-tertiary)">
              <Codicon aria-hidden className="shrink-0" name="reply" size="0.75rem" />
              <span className="truncate">{entry.reply.excerpt}</span>
            </span>
            {entry.comment && <span className="line-clamp-2 ps-5 whitespace-pre-line">{entry.comment}</span>}
          </button>
          <Tip label={copy.replyCommentRemove}>
            <button
              aria-label={copy.replyCommentRemove}
              className="grid size-5 shrink-0 place-items-center rounded-md bg-transparent text-(--ui-text-tertiary) transition-colors hover:text-foreground"
              onClick={() => removeReplyComment(entry.sessionKey, entry.id)}
              type="button"
            >
              <Codicon name="close" size="0.75rem" />
            </button>
          </Tip>
        </li>
      ))}
    </ul>
  )
}

/** The passage's place on screen, or the composer's once the message has re-rendered under it. */
function passageRect(range: Range | undefined, fallback: HTMLElement | null): DOMRect {
  const rect = range?.getBoundingClientRect?.()

  return rect?.width || rect?.height ? rect : (fallback?.getBoundingClientRect() ?? new DOMRect())
}

function CommentBox({
  box,
  fallbackRef,
  onSend,
  target
}: {
  box: ReplyComment
  fallbackRef: RefObject<HTMLElement | null>
  onSend: () => void
  target: string
}) {
  const { t } = useI18n()
  const copy = t.assistant.thread
  const inputRef = useRef<HTMLTextAreaElement | null>(null)
  const anchorRef = useRef({ getBoundingClientRect: () => passageRect(box.range, fallbackRef.current) })
  const focusInput = () => inputRef.current?.focus({ preventScroll: true })

  const dictation = useVoiceRecorder({
    focusInput,
    onTranscribeAudio: transcribeVoiceClip,
    onTranscript: spoken => {
      const typed = $replyCommentBox.get()?.comment.trimEnd()

      setReplyCommentText(typed ? `${typed} ${spoken.trim()}` : spoken.trim())
    }
  })

  // Until the words are in, saving would leave them behind.
  const dictating = dictation.voiceStatus !== 'idle'

  // A phone keyboard comes up for the comment only; it does not jump to the composer afterwards.
  const done = () => {
    if (!isTouchInteraction()) {
      requestComposerFocus(target)
    }
  }

  const save = () => {
    if (!dictating) {
      saveReplyComment()
      done()
    }
  }

  const send = () => {
    if (!dictating) {
      triggerHaptic('submit')
      saveReplyComment()
      onSend()
    }
  }

  const onKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key !== 'Enter' || event.nativeEvent.isComposing || event.shiftKey) {
      return
    }

    const now = event.metaKey || event.ctrlKey

    // Return on a phone keyboard is a new line, as in the composer.
    if (now || !isTouchInteraction()) {
      event.preventDefault()
      now ? send() : save()
    }
  }

  return (
    <Popover onOpenChange={next => !next && closeReplyComment()} open>
      <PopoverAnchor virtualRef={anchorRef} />
      <PopoverContent
        align="start"
        aria-label={copy.reply}
        className="w-[min(24rem,calc(100vw-1rem))] p-2"
        data-slot="reply-comment-box"
        onCloseAutoFocus={event => event.preventDefault()}
        onInteractOutside={event => {
          // A click elsewhere closes an empty box, never one holding words.
          if (box.comment.trim() || dictating) {
            event.preventDefault()
          }
        }}
        onOpenAutoFocus={event => {
          event.preventDefault()
          // The passage has its own highlight now. A selection left behind would bring the Reply button
          // back when the box closes, and make the next drag over it a text drag.
          window.getSelection()?.removeAllRanges()
          focusInput()
        }}
        side="top"
        variant="menu"
      >
        <Textarea
          aria-label={copy.replyCommentPlaceholder}
          autoCapitalize="sentences"
          autoCorrect="on"
          className="max-h-48 w-full resize-none border-0 bg-transparent shadow-none focus-visible:ring-0"
          onChange={event => setReplyCommentText(event.target.value)}
          onKeyDown={onKeyDown}
          placeholder={copy.replyCommentPlaceholder}
          ref={inputRef}
          rows={3}
          spellCheck
          value={box.comment}
        />
        <div className="flex items-center justify-end gap-1.5 pt-1">
          <PortalMicButton
            disabled={false}
            levelStore={dictation.voiceActivityState.levelStore}
            onDictate={dictation.dictate}
            status={dictation.voiceStatus}
          />
          <Button onClick={closeReplyComment} size="sm" variant="ghost">
            {t.common.cancel}
          </Button>
          <Button disabled={dictating} onClick={save} size="sm">
            {t.common.save}
            <Shortcut combo="enter" />
          </Button>
          <Button disabled={dictating} onClick={send} size="sm" variant="outline">
            {t.common.send}
            <Shortcut combo="mod+enter" />
          </Button>
        </div>
      </PopoverContent>
    </Popover>
  )
}

function Shortcut({ combo }: { combo: string }) {
  return isTouchInteraction() ? null : (
    <span aria-hidden className="opacity-60">
      {formatCombo(combo)}
    </span>
  )
}

interface ChipPlace {
  left: number
  selection: ReplySelection
  top: number
}

/** A Reply button beside the passage just selected. Pressing it keeps the selection it acts on. */
function SelectionReplyButton({ sessionKey, target }: { sessionKey: null | string | undefined; target: string }) {
  const copy = useI18n().t.assistant.thread
  const [place, setPlace] = useState<ChipPlace | null>(null)
  const chipRef = useRef<HTMLButtonElement | null>(null)

  useEffect(() => {
    let settle = 0
    let pressed = false

    const read = () => {
      const selection = pressed ? undefined : transcriptSelection()
      const mine = selection?.sessionKey === sessionKey && (selection?.composerTarget ?? 'main') === target
      const place = mine && selection ? chipPlace(selection) : null

      setPlace(current => (place || current ? place : current))
    }

    const later = () => {
      window.clearTimeout(settle)
      settle = window.setTimeout(read, SELECTION_SETTLE_MS)
    }

    const onPress = (event: PointerEvent) => {
      if (!chipRef.current?.contains(event.target as Node)) {
        pressed = true
        setPlace(null)
      }
    }

    const onRelease = () => {
      pressed = false
      later()
    }

    const hide = () => {
      setPlace(null)
      later()
    }

    document.addEventListener('selectionchange', later)
    document.addEventListener('pointerdown', onPress, true)
    document.addEventListener('pointerup', onRelease, true)
    document.addEventListener('pointercancel', onRelease, true)
    window.addEventListener('scroll', hide, true)
    window.addEventListener('resize', hide)

    return () => {
      window.clearTimeout(settle)
      document.removeEventListener('selectionchange', later)
      document.removeEventListener('pointerdown', onPress, true)
      document.removeEventListener('pointerup', onRelease, true)
      document.removeEventListener('pointercancel', onRelease, true)
      window.removeEventListener('scroll', hide, true)
      window.removeEventListener('resize', hide)
    }
  }, [sessionKey, target])

  // Keep the whole button on screen, whatever the label's length.
  useLayoutEffect(() => {
    const chip = chipRef.current

    if (place && chip) {
      chip.style.left = `${Math.max(EDGE, Math.min(place.left, layoutViewport().width - chip.offsetWidth - EDGE))}px`
      chip.style.top = `${Math.max(EDGE, place.top - chip.offsetHeight - CHIP_GAP)}px`
    }
  }, [place])

  return place
    ? createPortal(
        <Button
          className="fixed z-50"
          data-slot="selection-reply"
          onClick={() => {
            triggerHaptic('selection')
            openReplyComment(place.selection)
            setPlace(null)
          }}
          onMouseDown={event => event.preventDefault()}
          ref={chipRef}
          size="sm"
          variant="floating"
        >
          <Codicon name="reply" size="0.75rem" />
          {copy.reply}
        </Button>,
        document.body
      )
    : null
}

function chipPlace(selection: ReplySelection): ChipPlace | null {
  const rect = selection.range?.getClientRects?.()[0]

  if (!rect || rect.bottom < 0 || rect.top > window.innerHeight) {
    return null
  }

  const { left, top } = toLayoutRect(rect, browserUiScale())

  return { left, selection, top }
}
