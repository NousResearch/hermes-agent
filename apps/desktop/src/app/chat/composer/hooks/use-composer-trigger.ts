import type { Unstable_TriggerAdapter, Unstable_TriggerItem } from '@assistant-ui/core'
import { type MouseEvent, type MutableRefObject, type RefObject, useCallback, useEffect, useRef, useState } from 'react'

import { hermesDirectiveFormatter } from '@/components/assistant-ui/directive-text'
import { useActiveOption } from '@/lib/active-option'
import { desktopSlashCommandArgumentMode, desktopSlashCommandPicksArgument } from '@/lib/desktop-slash-commands'

import {
  COMPLETION_ACTIONS,
  followTriggerPick,
  isEmptySlashArgumentStage,
  isSkillItem,
  slashArgStage,
  slashChipKindForItem,
  slashCommandToken,
  slashMenuFinished
} from '../composer-utils'
import {
  appendComposerContents,
  caretOffsetInEditor,
  composerPlainText,
  moveSelectionOutOfChip,
  placeCaretAtOffset,
  refChipElement,
  renderComposerContents,
  replaceBeforeCaret,
  RICH_INPUT_SLOT,
  slashChipElement
} from '../rich-editor'
import { detectTrigger, textBeforeCaret, type TriggerState } from '../text-utils'

/**
 * Rebuild-from-text fallback for carets the range walk can't anchor (a
 * non-collapsed selection, a caret not preceded by contiguous text). It
 * re-renders the whole editor from serialized text, so it only runs when the
 * in-place path reports failure — never as the default.
 *
 * The split is around the CARET, not the end of the draft. Slicing
 * `length - tokenLength` off the end assumed the trigger token was the last
 * thing in the editor: a completion picked mid-message chopped the trailing
 * prose off and stranded a partial `folder:` in front of the chip, because the
 * window it removed wasn't the token the user was typing.
 */
/** The keyup half of trigger detection, shared by both composers.
 *
 *  If the open popover already consumed this key in keydown (Arrow/Enter/Tab/
 *  Escape), skip the refresh: those keys never edit text, and for Escape the
 *  keydown already closed the menu — refreshing here would re-detect the
 *  still-present `/` and instantly reopen it. It reads a ref set during keydown
 *  rather than `trigger`, because by keyup time React has re-rendered and
 *  `trigger` may already be null. */
export function triggerKeyUpHandler(consumedRef: MutableRefObject<boolean>, refreshTrigger: () => void) {
  return () => {
    if (consumedRef.current) {
      consumedRef.current = false

      return
    }

    window.setTimeout(refreshTrigger, 0)
  }
}

/** The mouseup half, shared by both composers: a click on a chip leaves the caret
 *  where typing works before the trigger is read from it. */
export function triggerMouseUpHandler(refreshTrigger: () => void) {
  return (event: MouseEvent<HTMLElement>) => {
    moveSelectionOutOfChip(event.currentTarget)
    refreshTrigger()
  }
}

export function rebuildAroundCaret(editor: HTMLDivElement, tokenLength: number, insert: DocumentFragment | string) {
  const current = composerPlainText(editor)
  const caret = caretOffsetInEditor(editor)
  const prefix = current.slice(0, Math.max(0, caret - tokenLength))
  const suffix = current.slice(caret)

  if (typeof insert === 'string') {
    renderComposerContents(editor, `${prefix}${insert}${suffix}`)
    placeCaretAtOffset(editor, prefix.length + insert.length)

    return
  }

  // Measure before appending — moving a fragment empties it. Appending the
  // element rather than re-serializing keeps mid-message slash pills alive:
  // they have no text hydration, unlike `@` refs and the leading command.
  const scratch = document.createElement('div')

  scratch.dataset.slot = RICH_INPUT_SLOT
  scratch.append(insert.cloneNode(true))

  const inserted = composerPlainText(scratch)

  renderComposerContents(editor, prefix)
  editor.append(insert)
  appendComposerContents(editor, suffix)
  placeCaretAtOffset(editor, prefix.length + inserted.length)
}

interface CompletionSource {
  adapter: Unstable_TriggerAdapter | null
  loading: boolean
}

interface UseComposerTriggerOptions {
  at: CompletionSource
  draftRef: MutableRefObject<string>
  editorRef: RefObject<HTMLDivElement | null>
  /** `:joy` emoji completions — inserts the emoji character, never a chip. */
  emoji?: CompletionSource
  /** Bank the pre-commit state so a popover pick is a single undo step. */
  recordUndoPoint?: () => void
  requestMainFocus: () => void
  setComposerText: (text: string) => void
  slash: CompletionSource
}

/** The fields that decide the completion popover. */
export function sameTriggerState(previous: TriggerState | null, detected: TriggerState | null): boolean {
  return (
    previous === detected ||
    (previous !== null &&
      detected !== null &&
      previous.kind === detected.kind &&
      previous.query === detected.query &&
      previous.inline === detected.inline &&
      previous.scope === detected.scope &&
      previous.tokenLength === detected.tokenLength &&
      previous.value === detected.value)
  )
}

/**
 * Trigger / completion engine: `@`/`/` detection against the live editor, the
 * adapter-driven item list, the open popover's selection state, and the chip
 * insertion that commits a pick back into the contentEditable. Owns the trigger
 * state; ChatBar threads its editor refs in and consumes the returned API from
 * the input/keydown/keyup paths + the popover render. `triggerKeyConsumedRef` is
 * exposed so keydown can mark a navigation/control key as handled and the
 * subsequent keyup skips its refresh.
 */
/** True when the caret sits inside a plain prose word (no `@`, `/`, `:` in the active token and
 *  the prompt does not start with `/`), letting `refreshTrigger` skip O(n) DOM Range work. */
function caretInPlainProseWord(editor: HTMLDivElement): boolean {
  const sel = window.getSelection()

  if (
    !sel ||
    !sel.anchorNode ||
    sel.anchorNode.nodeType !== Node.TEXT_NODE ||
    sel.anchorNode !== sel.focusNode ||
    sel.anchorOffset !== sel.focusOffset
  ) {
    return false
  }

  if (!editor.contains(sel.anchorNode)) {
    return false
  }

  const nodeText = sel.anchorNode.textContent ?? ''
  let i = Math.min(sel.anchorOffset, nodeText.length) - 1

  while (i >= 0 && !/\s/.test(nodeText[i]!)) {
    const ch = nodeText[i]

    if (ch === '@' || ch === '/' || ch === ':') {
      return false
    }

    i -= 1
  }

  if (i < 0) {
    return false
  }

  let first = editor.firstChild

  while (first && first.nodeType === Node.TEXT_NODE && !first.textContent) {
    first = first.nextSibling
  }

  const firstText = first?.textContent ?? ''

  return !firstText.trimStart().startsWith('/')
}

export function useComposerTrigger({
  at,
  draftRef,
  editorRef,
  emoji,
  recordUndoPoint,
  requestMainFocus,
  setComposerText,
  slash
}: UseComposerTriggerOptions) {
  const [trigger, setTrigger] = useState<TriggerState | null>(null)
  const [triggerActive, setTriggerActive] = useState(0)
  // The list highlights its first row on open, which is a suggestion rather
  // than a choice. This records that the user moved the highlight themselves,
  // which is what lets Enter accept a completion in a free-text argument stage
  // without stealing prose from everyone who never chose a row.
  const [triggerActiveExplicit, setTriggerActiveExplicit] = useState(false)
  const [triggerItems, setTriggerItems] = useState<readonly Unstable_TriggerItem[]>([])
  // Set synchronously in keydown when the open trigger popover consumes a
  // navigation/control key (Arrow/Enter/Tab/Escape). The subsequent keyup must
  // NOT run refreshTrigger for that keypress: it never edits text, and for
  // Escape the keydown has already set trigger=null, so a keyup refresh would
  // re-detect the still-present `/` and instantly reopen the menu. A ref is
  // used instead of reading `trigger` in keyup because by keyup time React has
  // re-rendered and the handler closure sees the post-keydown state.
  const triggerKeyConsumedRef = useRef(false)

  const resetTriggerActive = useCallback(() => {
    setTriggerActive(0)
    setTriggerActiveExplicit(false)
  }, [])

function hasTriggerPrefixChar(rawText: string): boolean {
  return rawText.length > 0 && (rawText.includes('@') || rawText.includes('/') || rawText.includes(':'))
}

function isUnsupportedSlashArgStage(found: TriggerState | null): boolean {
  if (found?.kind !== '/' || !slashArgStage(found.query)) {
    return false
  }

  const argumentMode = desktopSlashCommandArgumentMode(slashCommandToken(found.query))

  return argumentMode !== 'options' && argumentMode !== 'mixed'
}
  const slashOff = !slash.adapter

  const refreshTrigger = useCallback(() => {
    const editor = editorRef.current

    if (!editor) {
      return
    }

    // Fast-bail BEFORE calling window.getSelection() (which forces a synchronous
    // UpdateLayoutTree in Blink when styles are dirty, e.g. on ⌘K open/close):
    // if neither `@`, `/` nor `:` appears in the current draft, there's nothing
    // for `detectTrigger` to match. Use `textContent` (cheap browser-native walk)
    // rather than `composerPlainText` (recursive chip-aware walk).
    const rawText = editor.textContent ?? ''

    if (!hasTriggerPrefixChar(rawText)) {
      if (trigger) {
        setTrigger(null)
        resetTriggerActive()
      }

      return
    }

    if (!trigger && caretInPlainProseWord(editor)) {
      return
    }

    const before = textBeforeCaret(editor)
    const typed = detectTrigger(before ?? composerPlainText(editor))
    const found = slashOff && typed?.kind === '/' ? null : typed

    // A text-only command has no completion screen once its prose begins. Mixed
    // commands such as /goal stay live so their finite subcommands can still be
    // suggested, while arbitrary goal text remains valid.
    const detected =
      isUnsupportedSlashArgStage(found) || (found?.kind === '/' && slashMenuFinished(found.query)) ? null : found

    // Re-detecting the same token (the input flush, then the keyup for the same
    // keystroke; or a caret move inside an unchanged prefix) used to install a
    // fresh object and re-render the composer plus re-run the item search. Keep
    // the previous state when every field that shapes the popover is identical.
    setTrigger(previous => (sameTriggerState(previous, detected) ? previous : detected))

    // Only reset the highlight when the trigger actually changed (opened, or
    // the query/kind differs). Re-detecting the *same* trigger — e.g. on a
    // caret move (mouseup) or a stray refresh — must preserve the user's
    // current selection instead of snapping back to the first item.
    if (detected?.kind !== trigger?.kind || detected?.query !== trigger?.query) {
      resetTriggerActive()
    }
  }, [editorRef, resetTriggerActive, slashOff, trigger])

  const triggerAdapter: Unstable_TriggerAdapter | null =
    trigger?.kind === '@'
      ? at.adapter
      : trigger?.kind === '/'
        ? slash.adapter
        : trigger?.kind === ':'
          ? (emoji?.adapter ?? null)
          : null

  useEffect(() => {
    if (!trigger || !triggerAdapter?.search) {
      setTriggerItems([])

      return
    }

    const items = triggerAdapter.search(trigger.query)

    // Mid-message only offers SKILLS. A built-in like `/model` or `/new` acts
    // on the app, so it's meaningless as a reference inside prose — only a
    // skill reads as "handle this part with X". Filtering here rather than in
    // the fetcher keeps one completion source for both shapes.
    setTriggerItems(trigger.inline ? items.filter(isSkillItem) : items)
  }, [trigger, triggerAdapter])

  const triggerLoading =
    trigger?.kind === '@'
      ? at.loading
      : trigger?.kind === '/'
        ? slash.loading
        : trigger?.kind === ':'
          ? (emoji?.loading ?? false)
          : false

  // Suppress the "No matches" empty state once a slash command is past its name:
  // a no-arg command has nothing to offer, and a fully-typed arg commits on
  // Space/Tab — neither should dead-end on a popover.
  const argStageEmpty = isEmptySlashArgumentStage(trigger, triggerItems.length > 0)

  // What the message box tells a screen reader about the list, which it keeps the focus over.
  const completionList = useActiveOption(Boolean(trigger) && !argStageEmpty, triggerItems[triggerActive]?.id)

  const slashArgumentMode =
    trigger?.kind === '/' && slashArgStage(trigger.query)
      ? desktopSlashCommandArgumentMode(slashCommandToken(trigger.query))
      : null

  const slashFreeTextArgStage = slashArgumentMode === 'mixed' || slashArgumentMode === 'text'

  const closeTrigger = () => {
    setTrigger(null)
    setTriggerItems([])
    resetTriggerActive()
  }

  /** Step the highlight, marking it as the user's own deliberate pick. */
  const moveTriggerActive = (delta: number) => {
    setTriggerActiveExplicit(true)
    setTriggerActive(idx => (idx + delta + triggerItems.length) % triggerItems.length)
  }

  /** A row under the pointer. Only a pointer the user moved there picks it, as an arrow key would: a list that
   *  opens or scrolls under a resting pointer lights a row nobody chose. */
  const hoverTriggerActive = (index: number, moved = false) => {
    setTriggerActive(index)

    if (moved) {
      setTriggerActiveExplicit(true)
    }
  }

  // A replaced list (more commands finished loading) must not move Enter/Tab
  // onto a row the user never chose: see followTriggerPick.
  const [seenItems, setSeenItems] = useState(triggerItems)

  if (seenItems !== triggerItems) {
    const next = followTriggerPick(seenItems, triggerItems, triggerActive, triggerActiveExplicit)

    setSeenItems(triggerItems)
    setTriggerActive(next.activeIndex)
    setTriggerActiveExplicit(next.activeExplicit)
  }

  // Commit the literally-typed `/command arg` as a directive chip — used when
  // the completion list is empty because the arg is already fully typed (the
  // backend completer drops exact matches). Reuses the chip path via a
  // synthetic item whose serialized form is the verbatim text.
  const commitTypedSlashDirective = (): boolean => {
    if (trigger?.kind !== '/') {
      return false
    }

    // Free prose must stay ordinary contentEditable text. This guard also
    // protects against a stale completion result reaching the keydown path
    // before refreshTrigger has caught up with the latest DOM input.
    if (desktopSlashCommandArgumentMode(slashCommandToken(trigger.query)) !== 'options') {
      return false
    }

    const text = `/${trigger.query.trimEnd()}`

    replaceTriggerWithChip({
      id: text,
      type: 'slash',
      label: text.slice(1),
      metadata: {
        command: slashCommandToken(trigger.query),
        display: text,
        meta: '',
        group: '',
        action: '',
        rawText: text
      }
    })

    return true
  }

  const replaceTriggerWithChip = (item: Unstable_TriggerItem, options?: { descend?: boolean }) => {
    const editor = editorRef.current

    if (!editor || !trigger) {
      return
    }

    // Bank the pre-commit state first — every path below mutates the editor,
    // and a pick must be exactly one undo step.
    recordUndoPoint?.()

    const rebuildAround = (insert: DocumentFragment | string) => rebuildAroundCaret(editor, trigger.tokenLength, insert)

    // Action items (e.g. "Browse all sessions…") run a side effect instead of
    // inserting a chip: strip the typed trigger token, then fire the action.
    const completionAction = (item.metadata as { action?: unknown } | undefined)?.action
    const runAction = typeof completionAction === 'string' ? COMPLETION_ACTIONS[completionAction] : undefined

    if (runAction) {
      if (!replaceBeforeCaret(editor, trigger.tokenLength, document.createDocumentFragment())) {
        rebuildAround('')
      }

      draftRef.current = composerPlainText(editor)
      setComposerText(draftRef.current)
      closeTrigger()
      runAction()
      requestMainFocus()

      return
    }

    const serialized = hermesDirectiveFormatter.serialize(item)
    const starter = serialized.endsWith(':')

    // Tab on a folder walks INTO it instead of committing it: re-type the
    // token as the bare path so the next `complete.path` lists that folder's
    // children, exactly as typing the path by hand would. Enter still commits
    // the folder itself — the two intents are distinct, so the keys are too.
    // Only `@` folders descend; a slash command's arg list has no hierarchy.
    const descendInto =
      options?.descend && trigger.kind === '@' && item.type === 'folder'
        ? String((item.metadata as { insertId?: unknown } | undefined)?.insertId ?? '')
        : ''

    const finish = (keepOpen: boolean) => {
      draftRef.current = composerPlainText(editor)
      setComposerText(draftRef.current)
      requestMainFocus()
      if (keepOpen) {
        window.setTimeout(refreshTrigger, 0)
      } else {
        closeTrigger()
      }
    }

    if (descendInto) {
      const path = descendInto.endsWith('/') ? descendInto : `${descendInto}/`
      // Carry the browse scope down with the path. Dropping it turned an
      // explicit `@folder:` browse into a bare `@apps/desktop/` token halfway
      // through, so the next completion silently widened back to files and the
      // committed chip had to re-guess the kind from a trailing slash.
      const scope = trigger.scope ? `${trigger.scope}:` : ''
      const fragment = document.createDocumentFragment()

      fragment.append(document.createTextNode(`@${scope}${path}`))

      if (!replaceBeforeCaret(editor, trigger.tokenLength, fragment)) {
        rebuildAround(`@${scope}${path}`)
      }

      return finish(true)
    }

    // Picking a bare arg-taking command (e.g. `/personality`) shouldn't commit
    // it — expand to its options step so the popover shows the inline list, just
    // as typing `/personality ` by hand would. A serialized value with a space is
    // already an arg pick (`/personality alice`), so it commits normally. An
    // inline (mid-message) pick never expands: it's a reference inside prose, so
    // there's no command invocation for the args to belong to.
    const command = (item.metadata as { command?: string } | undefined)?.command ?? ''

    const argumentMode = desktopSlashCommandArgumentMode(command)
    const expandsToArgs = trigger.kind === '/' && !trigger.inline && !serialized.includes(' ') && argumentMode !== null

    const text = starter || serialized.endsWith(' ') ? serialized : `${serialized} `
    const directive = !starter && serialized.match(/^@([^:]+):(.+)$/)
    // No pill while expanding — the bare command stays plain text until an arg
    // is picked, at which point a single pill is emitted for the full command.
    const slashKind = !expandsToArgs && trigger.kind === '/' ? slashChipKindForItem(item) : null
    const keepTriggerOpen = starter || (expandsToArgs && desktopSlashCommandPicksArgument(command))

    const chip = slashKind
      ? slashChipElement(serialized, slashKind)
      : directive
        ? // Carry the picked row's own label into the chip rather than letting
          // it re-derive one from the value. Upstream's DirectiveNode does the
          // same (`__label = item.label`), and it's what makes the list and the
          // chip agree: you get the string you just read, not a second guess at
          // it. Falls back to the shared deriver for callers with no label.
          refChipElement(directive[1], directive[2], (item.metadata as { display?: string })?.display || item.label)
        : null

    // The trailing space is a convenience for "keep typing after the chip", so
    // it's wrong when the caret already has whitespace in front of it — a pick
    // made mid-sentence would leave a double space in the prose.
    const followedBySpace = /^\s/.test(composerPlainText(editor).slice(caretOffsetInEditor(editor)))
    const fragment = document.createDocumentFragment()

    if (chip) {
      fragment.append(chip, ...(followedBySpace ? [] : [document.createTextNode(' ')]))
    } else {
      fragment.append(document.createTextNode(followedBySpace ? text.trimEnd() : text))
    }

    if (!replaceBeforeCaret(editor, trigger.tokenLength, fragment)) {
      // The failed in-place attempt never consumed the fragment, so the chip +
      // trailing space are re-inserted around the caret here. Moving the
      // element (rather than re-serializing) keeps mid-message slash pills
      // alive — they have no text hydration, unlike `@` refs and the leading
      // command.
      rebuildAround(chip ? fragment : text)
    }

    finish(keepTriggerOpen)
  }

  /** Backspace inside an `@` path drops the last segment (`a/b/` → `a/`)
   *  instead of one character, and once the path is empty it drops the browse
   *  scope (`@folder:` → `@`) rather than nibbling `:`, `r`, `e`, `d`… back
   *  through the directive syntax the user never typed. Descending is one Tab
   *  per level, so climbing back out costs one key per level too. Returns
   *  false when the caret isn't in a path, so keydown falls through. */
  const ascendTriggerPath = () => {
    const editor = editorRef.current

    if (!editor || trigger?.kind !== '@') {
      return false
    }

    const scope = trigger.scope ? `${trigger.scope}:` : ''

    if (!trigger.value.includes('/') && !scope) {
      return false
    }

    // Trailing slash means we're listing a folder's children: drop that
    // folder. Otherwise a partial segment is typed — drop just that. With the
    // value already empty, the only thing left to drop is the scope itself.
    const trimmed = trigger.value.replace(/\/$/, '')
    const parent = trimmed.slice(0, trimmed.lastIndexOf('/') + 1)
    const next = trigger.value ? `${scope}${parent}` : ''

    recordUndoPoint?.()

    const fragment = document.createDocumentFragment()

    fragment.append(document.createTextNode(`@${next}`))

    // In place first: the destructive re-render fallback rebuilds the editor
    // from text, which is exactly what used to demote a leading command pill
    // to plaintext on every Backspace inside a path.
    if (!replaceBeforeCaret(editor, trigger.tokenLength, fragment)) {
      rebuildAroundCaret(editor, trigger.tokenLength, `@${next}`)
    }

    draftRef.current = composerPlainText(editor)
    setComposerText(draftRef.current)
    window.setTimeout(refreshTrigger, 0)

    return true
  }

  return {
    completionList,
    argStageEmpty,
    ascendTriggerPath,
    closeTrigger,
    commitTypedSlashDirective,
    hoverTriggerActive,
    moveTriggerActive,
    refreshTrigger,
    replaceTriggerWithChip,
    slashFreeTextArgStage,
    trigger,
    triggerActive,
    triggerActiveExplicit,
    triggerItems,
    triggerKeyConsumedRef,
    triggerLoading
  }
}
