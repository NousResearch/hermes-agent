/**
 * Markdown list editing for the shared chat composer.
 *
 * The composer is a plain contentEditable that sends the Markdown it holds, so
 * a typed bullet is shown as `• ` (how Codex's composer draws an unordered
 * item) and serialized back to `- ` on the way to the model. Enter inside a
 * list item edits the list instead of submitting: it opens the next item (same
 * indent and marker; ordered numbers increment), and an item with no content
 * leaves the list. Marker rules follow Codex's list editing — a bullet (`-`,
 * `*`, `+`, or a typed `•`) or an ordered number with a dot/parenthesis,
 * followed by a space at the start of a line. (The open-source TUI composer
 * keeps these markers literal and only continues `> ` quotes on paste; the
 * rendered-bullet side matches Codex's app composer and Markdown renderer.)
 * Fenced code blocks stay literal: a `-` or `•` line inside one is content,
 * not a list.
 */
import {
  caretOffsetInEditor,
  composerPlainText,
  insertComposerContentsAtCaret,
  placeCaretAtOffset,
  replaceBeforeCaret,
  revealCaret,
  serializeTextBefore
} from './rich-editor'

/** The bullet the composer shows for a typed `- `, `* ` or `+ ` marker. */
export const COMPOSER_BULLET = '•'

/** Up to nine digits, like Codex's ordered-list marker: `1. ` and `3) `. */
const LIST_LINE_RE = /^([ \t]*)([-*+•]|[0-9]{1,9}[.)]) (.*)$/
const TYPED_BULLET_RE = /^[ \t]*[-*+]$/
const FENCE_RE = /^[ \t]*(```|~~~)/

/** True when `offset` sits inside an unclosed fenced code block. */
function inComposerCodeFence(text: string, offset: number): boolean {
  let open = false

  for (const line of text.slice(0, offset).split('\n')) {
    if (FENCE_RE.test(line)) {
      open = !open
    }
  }

  return open
}

export interface ComposerListLine {
  /** Text after the marker's mandatory space. */
  content: string
  /** Whitespace before the marker, preserved on continuation. */
  indent: string
  kind: 'bullet' | 'ordered'
  /** The marker as typed (`•`, `-`, `*`, `+`, `1.`, `3)`). */
  marker: string
  /** The marker the next item starts with: same bullet, next number. */
  nextMarker: string
  /** Characters from the line start through the marker's space. */
  prefixLength: number
}

/** Parse a Markdown list prefix at the start of one line, or null. */
export function parseComposerListLine(line: string): ComposerListLine | null {
  const match = LIST_LINE_RE.exec(line)

  if (!match) {
    return null
  }

  const [, indent = '', marker = '', content = ''] = match
  const ordered = /^([0-9]+)([.)])$/.exec(marker)
  const nextMarker = ordered ? `${Number(ordered[1]) + 1}${ordered[2]}` : marker

  return {
    content,
    indent,
    kind: ordered ? 'ordered' : 'bullet',
    marker,
    nextMarker,
    prefixLength: indent.length + marker.length + 1
  }
}

export interface ComposerListContext {
  caret: number
  line: ComposerListLine
  lineStart: number
}

/** The list item the caret sits in, in `composerPlainText` coordinates. */
export function composerListAtCaret(text: string, caret: number): ComposerListContext | null {
  if (caret < 0 || caret > text.length) {
    return null
  }

  const lineStart = caret === 0 ? 0 : text.lastIndexOf('\n', caret - 1) + 1

  if (inComposerCodeFence(text, lineStart)) {
    return null
  }

  const lineEnd = text.indexOf('\n', caret)
  const line = parseComposerListLine(text.slice(lineStart, lineEnd < 0 ? text.length : lineEnd))

  return line ? { caret, line, lineStart } : null
}

export type ComposerListEnterAction =
  | { insert: string; kind: 'continue' }
  | { kind: 'exit'; lineStart: number; remove: number }
  | { kind: 'noop' }

/**
 * What Enter at `caret` does to the list there: continue it, leave an empty
 * item, swallow the key, or null when the caret is not in a list item (Enter
 * means send).
 *
 * An empty item is judged by its WHOLE line, not the text before the caret, so
 * Enter in the middle of `- item` splits it instead of dropping the marker.
 * The item is emptied even when the caret sits inside its marker (a list item
 * must never submit); a non-empty item with the caret inside the marker has
 * no unambiguous split, so Enter is swallowed.
 */
export function composerListEnterAction(text: string, caret: number): ComposerListEnterAction | null {
  const context = composerListAtCaret(text, caret)

  if (!context) {
    return null
  }

  const { line, lineStart } = context

  if (!line.content.trim()) {
    // The whole item is its prefix plus whitespace: drop all of it, leaving an
    // empty line, wherever inside the item the caret sits.
    return { kind: 'exit', lineStart, remove: line.prefixLength + line.content.length }
  }

  if (caret < lineStart + line.prefixLength) {
    return { kind: 'noop' }
  }

  return { insert: `\n${line.indent}${line.nextMarker} `, kind: 'continue' }
}

/** The collapsed caret inside `editor`, or null when the selection is not one. */
function collapsedCaretIn(editor: HTMLElement): Range | null {
  const selection = window.getSelection()

  if (!selection?.isCollapsed || selection.rangeCount === 0) {
    return null
  }

  const range = selection.getRangeAt(0)

  return editor.contains(range.startContainer) ? range : null
}

/**
 * Typing `-`, `*` or `+` and then a space at the start of a line opens a
 * bullet: the marker becomes the composer's bullet and the space is consumed.
 * Only an otherwise-empty line converts, so a caret parked inside `-abc` or
 * `*bold*` is never rewritten.
 */
export function composerListMarkerOnSpace(editor: HTMLElement, beforeEdit?: () => void): boolean {
  const range = collapsedCaretIn(editor)

  if (!range) {
    return false
  }

  const before = serializeTextBefore(editor, range.startContainer, range.startOffset)
  const lineBefore = before.slice(before.lastIndexOf('\n') + 1)

  if (!TYPED_BULLET_RE.test(lineBefore)) {
    return false
  }

  const text = composerPlainText(editor)
  const caret = caretOffsetInEditor(editor)
  const lineStart = caret === 0 ? 0 : text.lastIndexOf('\n', caret - 1) + 1

  if (inComposerCodeFence(text, lineStart)) {
    return false
  }

  const restOfLine = text.slice(caret).split('\n', 1)[0]

  if (restOfLine !== '') {
    return false
  }

  beforeEdit?.()
  insertComposerContentsAtCaret(editor, `${COMPOSER_BULLET} `, 1)

  return true
}

/**
 * Apply Enter's list action to the editor. Returns whether Enter was consumed:
 * `repeat` (a held key) consumes it without editing, so the Enter that leaves
 * an empty item can never roll into a submit on the next repeat.
 * `beforeEdit` banks the undo point before the DOM changes.
 */
export function applyComposerListEnter(editor: HTMLElement, repeat: boolean, beforeEdit?: () => void): boolean {
  const action = composerListEnterAction(composerPlainText(editor), caretOffsetInEditor(editor))

  if (!action) {
    return false
  }

  if (repeat) {
    return true
  }

  if (action.kind === 'continue') {
    beforeEdit?.()
    insertComposerContentsAtCaret(editor, action.insert)
  } else if (action.kind === 'exit') {
    beforeEdit?.()
    // Remove the prefix from the line start, not from wherever the caret sat:
    // an empty item is left as an empty line and the caret lands on it. A
    // fragment failure still swallows Enter — a list edit must never fall
    // through to sending the draft.
    placeCaretAtOffset(editor, action.lineStart + action.remove)
    replaceBeforeCaret(editor, action.remove, document.createDocumentFragment())
    revealCaret(editor)
  }

  return true
}

/**
 * Serialize the composer's displayed bullets to the Markdown the model reads.
 *
 * `• ` exists only in the composer; the sent/queued/steered text must be the
 * canonical `- ` bullet (the same normalization Codex's composer applies).
 * Fenced code is literal: a bullet glyph inside a fence is not a list marker
 * and is left alone.
 */
export function composerMarkdownText(text: string): string {
  let fenced = false

  return text
    .split('\n')
    .map(line => {
      if (FENCE_RE.test(line)) {
        fenced = !fenced

        return line
      }

      return fenced ? line : line.replace(/^([ \t]*)• /, '$1- ')
    })
    .join('\n')
}
