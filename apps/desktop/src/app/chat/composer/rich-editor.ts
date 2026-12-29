/**
 * Helpers for the contenteditable composer surface: serialize refs to chip
 * HTML, walk the DOM back to plain `@kind:value` text, and place the caret.
 *
 * Chip values are always wrapped in backticks/quotes so REF_RE stops at the
 * fence — without that, typing after a chip would get re-absorbed on the next
 * plain-text round-trip.
 */
import {
  directiveIconElement,
  directiveIconSvg,
  formatRefValue,
  refAttrsHtml,
  refChipLabel,
  type SlashChipKind,
  slashIconElement
} from '@/components/assistant-ui/directive-text'
import { referenceKind, referenceRe, unwrapReferenceValue } from '@/components/assistant-ui/reference-kinds'
import { overlayHoldsFocusFrom } from '@/lib/keybinds/combo'

import { slashCommandMatches, type SlashCommandScanOptions } from './slash-refs'

export const RICH_INPUT_SLOT = 'composer-rich-input'

/** Chromium's litter: editing beside a `contenteditable=false` chip splits the
 *  line and leaves zero-length text nodes behind. They render as nothing and
 *  serialize as nothing, so no reader of the editor should count them. */
function isEmptyTextNode(node: ChildNode | null): boolean {
  return node?.nodeType === Node.TEXT_NODE && !node.textContent
}

/** The node before `node`, stepping over that litter. */
function meaningfulPreviousSibling(node: ChildNode | null): ChildNode | null {
  let prev = node?.previousSibling ?? null

  while (isEmptyTextNode(prev)) {
    prev = prev?.previousSibling ?? null
  }

  return prev
}

/** The node after `node`, stepping over that litter. */
function meaningfulNextSibling(node: ChildNode | null): ChildNode | null {
  let next = node?.nextSibling ?? null

  while (isEmptyTextNode(next)) {
    next = next?.nextSibling ?? null
  }

  return next
}

/** The live collapsed selection container, if it belongs to this editor.
 *
 *  `getSelection` / `getRangeAt` flush style and layout. Tab switches normalize
 *  the composer while the transcript is already dirty, and an unconditional
 *  read here was hundreds of milliseconds. Call only when a removal would
 *  delete the caret's own container — never for a placeholder break. */
function composerCollapsedSelectionContainer(editor: HTMLElement): Node | null {
  const selection = window.getSelection()

  if (!selection || selection.rangeCount === 0) {
    return null
  }

  const range = selection.getRangeAt(0)

  if (!range.collapsed || (selection.rangeCount > 1 && !selection.isCollapsed)) {
    return null
  }

  return editor.contains(range.startContainer) ? range.startContainer : null
}

/** Keep the `data-empty` marker the placeholder paints on in step with the
 *  editor root's contents.
 *
 *  `:empty` can't be the whole test: a cleared editor keeps a scaffolding <br>
 *  so the contenteditable doesn't collapse, and that break makes `:empty`
 *  false. Nor can CSS infer it on its own — a text node is invisible to
 *  selectors, so `one<br>` and a lone `<br>` are the same shape, and
 *  `:has(> br:only-child)` would paint the placeholder over the user's text.
 *  The code that empties the editor is what knows, so it marks it.
 *
 *  Zero-length text nodes don't count as contents. Chromium leaves them behind
 *  whenever an edit lands next to a `contenteditable=false` chip, and counting
 *  them left an editor the user had emptied looking occupied. */
export function markEditorEmptiness(editor: HTMLElement) {
  if (Array.from(editor.childNodes).every(isEmptyTextNode)) {
    editor.dataset.empty = ''
  } else {
    delete editor.dataset.empty
  }
}

/** Drop the marker as IME composition starts, before any preedit text lands.
 *
 *  Input events during composition are deliberately skipped (they carry
 *  uncommitted preedit text), so nothing else clears the marker until
 *  `compositionend` — and the hint would otherwise sit behind the hiragana the
 *  user is composing. `normalizeComposerEditorDom` restores it if composition
 *  ends with nothing committed. */
export function beginComposerComposition(editor: HTMLElement) {
  delete editor.dataset.empty
}

/** @see referenceRe — the shared pattern every surface recognises a reference
 *  with. Module-level `/g` regexes carry `lastIndex`, so call sites reset it. */
export const REF_RE = referenceRe()

const ESC: Record<string, string> = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#039;' }

export function escapeHtml(value: string) {
  return value.replace(/[&<>"']/g, ch => ESC[ch] || ch)
}

export function unquoteRef(raw: string) {
  return unwrapReferenceValue(raw)
}

/** Always-quote variant of formatRefValue — chips need a fence even for safe values. */
export function quoteRefValue(value: string) {
  if (!value.includes('`')) {
    return `\`${value}\``
  }

  if (!value.includes('"')) {
    return `"${value}"`
  }

  if (!value.includes("'")) {
    return `'${value}'`
  }

  return formatRefValue(value)
}

export function refChipHtml(kind: string, rawValue: string, displayLabel?: string) {
  const id = unquoteRef(rawValue)
  const text = `@${kind}:${quoteRefValue(id)}`

  const label = displayLabel || refChipLabel(kind, id)

  return `<span contenteditable="false" dir="auto" title="${escapeHtml(id)}" data-ref-text="${escapeHtml(text)}" data-ref-id="${escapeHtml(id)}" data-ref-kind="${escapeHtml(kind)}" ${refAttrsHtml(kind)}>${directiveIconSvg(kind)}${escapeHtml(label)}</span>`
}

export function refChipElement(kind: string, rawValue: string, displayLabel?: string) {
  const id = unquoteRef(rawValue)
  const text = `@${kind}:${quoteRefValue(id)}`
  const chip = document.createElement('span')

  chip.contentEditable = 'false'
  chip.dir = 'auto'
  chip.title = id
  chip.dataset.refText = text
  chip.dataset.refId = id
  chip.dataset.refKind = kind
  chip.className = 'ref'
  chip.dataset.ref = referenceKind(kind)
  chip.append(directiveIconElement(kind), document.createTextNode(displayLabel || refChipLabel(kind, id)))

  return chip
}

/** A non-editable reference for a picked slash command (`/skin nous`, `/tropes`).
 *  `data-ref-text` carries the literal command so `composerPlainText` round-trips
 *  it back to the exact text that gets submitted. */
export function slashChipElement(command: string, kind: SlashChipKind, label?: string) {
  const chip = document.createElement('span')

  chip.contentEditable = 'false'
  chip.dir = 'auto'
  chip.dataset.refText = command
  chip.dataset.slashKind = kind
  chip.className = 'ref'
  chip.dataset.ref = kind
  chip.append(slashIconElement(kind), document.createTextNode(label || command))

  return chip
}

function appendTextWithBreaks(target: DocumentFragment | HTMLElement, text: string) {
  const lines = text.split('\n')

  lines.forEach((line, index) => {
    if (index > 0) {
      target.append(document.createElement('br'))
    }

    if (line) {
      target.append(document.createTextNode(line))
    }
  })
}

/** Every span of `text` that renders as a chip, in source order. */
function chipSpans(text: string, options: SlashCommandScanOptions) {
  REF_RE.lastIndex = 0

  const refs = Array.from(text.matchAll(REF_RE)).map(match => {
    const start = match.index ?? 0

    return { end: start + match[0].length, node: () => refChipElement(match[1] || 'file', match[2] || ''), start }
  })

  const commands = slashCommandMatches(text, options).map(match => ({
    end: match.end,
    node: () => slashChipElement(match.command, match.kind),
    start: match.start
  }))

  return [...refs, ...commands].sort((a, b) => a.start - b.start)
}

/** Build the chip/text DOM for `text`. Directives hydrate back to their pills —
 *  `@kind:value` refs and `/command` invocations both — so text that arrives
 *  whole (a paste, a restored draft, an undo step, a rebuilt line) carries the
 *  same chips the typed path would have committed. */
export function appendComposerContents(
  target: DocumentFragment | HTMLElement,
  text: string,
  options: SlashCommandScanOptions = {}
) {
  let cursor = 0

  for (const span of chipSpans(text, options)) {
    // A `@` ref wins an overlap: a command token can't contain an `@`, so the
    // only way spans collide is a slash inside a quoted ref value
    // (`` @url:`a /clean` ``), which belongs to that value.
    if (span.start < cursor) {
      continue
    }

    appendTextWithBreaks(target, text.slice(cursor, span.start))
    target.append(span.node())
    cursor = span.end
  }

  appendTextWithBreaks(target, text.slice(cursor))
}

export function renderComposerContents(target: HTMLElement, text: string, options?: SlashCommandScanOptions) {
  target.replaceChildren()

  // Defaults to live editing, where a token ending the text is still being
  // typed (`/wor`) and must stay editable. Callers repainting inert text (a
  // restored draft, a sent message opened for edit) pass `trailingCommitted`.
  appendComposerContents(target, text, options)

  // The other writer that reshapes the editor root: painting a restored draft
  // in clears the marker, clearing back to '' sets it.
  markEditorEmptiness(target)
}

/** Caret range when the selection lives inside `editor`; else null. */
function composerSelectionRange(editor: HTMLElement) {
  const selection = window.getSelection()
  const range = selection?.rangeCount ? selection.getRangeAt(0) : null

  if (!selection || !range || !editor.contains(range.commonAncestorContainer)) {
    return null
  }

  return { range, selection }
}

/** Move a selection that starts inside a chip so it starts right behind it. A
 *  plain click on the chip becomes a caret there.
 *
 *  A chip is a `contenteditable=false` island whose label is an ordinary text
 *  node, so a click on it parks the caret in that label while the editor keeps
 *  focus, and Chromium then drops every key typed. */
export function moveSelectionOutOfChip(editor: HTMLElement) {
  const hit = composerSelectionRange(editor)
  const start = hit?.range.startContainer
  const chip = (start instanceof Element ? start : start?.parentElement)?.closest('[data-ref-text]')

  if (!hit || !chip) {
    return
  }

  const range = hit.range.cloneRange()

  // Collapses the range when its end is inside this chip too.
  range.setStartAfter(chip)
  hit.selection.removeAllRanges()
  hit.selection.addRange(range)
}

/** Serialized text from the editor's start up to (`container`, `offset`).
 *
 *  Chips are ATOMIC here: each contributes an object-replacement placeholder
 *  rather than leaking its label text, and a <br> contributes a newline. That
 *  makes a chip edge read as a token boundary, which is what both trigger
 *  detection and directive recognition need. */
export function serializeTextBefore(editor: HTMLElement, container: Node, offset: number): string {
  // Read the prefix in place. Cloning the range and rewriting chips/BRs in the
  // clone was ~O(prefix) allocation plus a live-DOM write per keystroke; on a
  // long accumulated draft it dominated the completion-trigger path. The
  // traversal below produces the same string for every caret Chromium places:
  // a chip contributes one U+FFFC regardless of where the caret sits inside it,
  // a <br> contributes one newline, and text contributes its UTF-16 prefix. A
  // (chip|br element, offset 0) boundary, which no caret path produces, now
  // yields the prefix before that element instead of including it.
  const probe = document.createRange()

  probe.selectNodeContents(editor)
  probe.setEnd(container, offset)

  let text = ''

  const walk = (node: Node) => {
    // The caret at this node's start includes none of it (a chip/BR element
    // container would otherwise be emitted by the branches below).
    if (node === container && offset === 0) {
      return
    }

    if (node.nodeType === Node.TEXT_NODE) {
      text += node === container ? (node as Text).data.slice(0, offset) : ((node as Text).data ?? '')

      return
    }

    if (node.nodeType !== Node.ELEMENT_NODE) {
      return
    }

    const element = node as Element

    if (element.hasAttribute('data-ref-text')) {
      text += '\uFFFC'

      return
    }

    if (element.tagName === 'BR') {
      text += '\n'

      return
    }

    const children = element.childNodes
    const limit = element === container ? offset : children.length

    for (let index = 0; index < limit; index += 1) {
      const child = children[index]

      // A sibling that starts at/after the range end contributes nothing. The
      // range boundary is already set, so this is a pure comparison — no clone.
      if (element !== container && probe.comparePoint(child, 0) > 0) {
        break
      }

      walk(child)
    }
  }

  walk(editor)

  return text
}

/** True when the insertion point starts a token — the editor's start, or after
 *  whitespace or a chip. `foo` + a pasted `/clean` is `foo/clean`, not a
 *  command; `foo ` + the same paste is. */
function atTokenBoundary(editor: HTMLElement, range: Range | null): boolean {
  // No caret means the insert lands at the end, so the question is about the
  // editor's last character either way.
  const before = range
    ? serializeTextBefore(editor, range.startContainer, range.startOffset)
    : serializeTextBefore(editor, editor, editor.childNodes.length)

  const last = before.slice(-1)

  return !last || /[\s\uFFFC]/.test(last)
}

/** Insert text at the caret (replacing any selection), with any directives in
 *  it landing as chips. Pastes use this instead of `execCommand('insertText')`
 *  — Chromium's editing pipeline is ~O(n²) on large multiline blobs.
 *
 *  The text arrives whole rather than typed, so a `/command` ending it is
 *  complete rather than half-written and chips like the rest.
 *
 *  `consumeBefore` characters immediately before the caret are swallowed by the
 *  insert. That's how a paste into an open `@url:` scope replaces the scope
 *  instead of stacking on it (`@url:@url:\`https://…\``). */
export function insertComposerContentsAtCaret(editor: HTMLElement, text: string, consumeBefore = 0) {
  moveSelectionOutOfChip(editor)

  const scoped = consumeBefore > 0 ? rangeBeforeCaret(editor, consumeBefore) : null

  if (scoped) {
    scoped.deleteContents()
    scoped.collapse(true)

    const selection = window.getSelection()

    selection?.removeAllRanges()
    selection?.addRange(scoped)
  }

  const hit = composerSelectionRange(editor)
  const fragment = document.createDocumentFragment()

  // Before measuring the boundary — a replaced selection puts the insertion
  // point where the selection started, not where it ended.
  if (hit) {
    hit.range.deleteContents()
  }

  appendComposerContents(fragment, text, {
    boundaryBefore: atTokenBoundary(editor, hit?.range ?? null),
    trailingCommitted: true
  })

  // A slash pill ending the insert gets the trailing space the typed commit
  // path appends, or the next full re-render reads it as a half-typed token
  // and demotes it. `@` refs need no marker — REF_RE re-chips them either way.
  if ((fragment.lastChild as HTMLElement | null)?.dataset?.slashKind) {
    fragment.append(document.createTextNode(' '))
  }

  const tail = fragment.lastChild

  if (hit) {
    hit.range.insertNode(fragment)
  } else {
    editor.append(fragment)
  }

  if (tail) {
    const caret = document.createRange()
    caret.setStartAfter(tail)
    caret.collapse(true)
    const selection = hit?.selection ?? window.getSelection()
    selection?.removeAllRanges()
    selection?.addRange(caret)
  }

  revealCaret(editor)
}

/**
 * Whether this engine stores a native line break as a block. WebKit — Safari, on every
 * platform it runs — turns Shift+Enter into `text<div><br></div>` at the end of a line
 * and `text<div>rest</div>` in the middle of one; Chromium stores the inline `<br>` this
 * editor is modelled on (text nodes + `<br>` + chips), and the cleanup in
 * normalizeComposerEditorDom reads a blank block as the junk Chromium leaves after a chip
 * (#152086). On such an engine the break is inserted with `insertLineBreakAtCaret`.
 */
export function editorUsesBlockLineBreaks(): boolean {
  return typeof navigator !== 'undefined' && navigator.vendor === 'Apple Computer, Inc.'
}

/**
 * The editor's own line break at the caret, for engines whose native one is a block
 * (see editorUsesBlockLineBreaks). Mid-text it lands in the shape Chromium's native
 * break does, so every reader of the editor — serialization, caret offsets, the cleanup
 * rules — sees what it was written for.
 *
 * At the very end of the draft it takes two `<br>`s with the caret between them, the
 * shape WebKit's own editing leaves: WebKit paints nothing for a lone trailing `<br>`
 * and pulls the caret back in front of it, so a single one would leave the caret on
 * the old line and the next keystroke would land there. The second break draws no
 * line — the Portal composer's grown-row model reads such a draft as one break.
 */
export function insertLineBreakAtCaret(editor: HTMLElement): void {
  const hit = composerSelectionRange(editor)

  if (!hit) {
    return
  }

  const tailBreak = lastContentNode(editor)
  const endsWithBreak = tailBreak?.nodeName === 'BR'
  // What stands between the selection's end and the end of the draft — a lone trailing
  // `<br>` (the scaffold, or a break whose line is still empty) does not count as content.
  const rest = document.createRange()

  rest.setStart(hit.range.endContainer, hit.range.endOffset)

  if (endsWithBreak && tailBreak) {
    rest.setEndBefore(tailBreak)
  } else {
    rest.setEnd(editor, editor.childNodes.length)
  }

  const atEnd = !rest.toString() && !rest.cloneContents().querySelector('*')

  // One break in front of a lone trailing one gives the pair; anywhere else at the end
  // the pair is inserted whole.
  insertComposerContentsAtCaret(editor, atEnd ? (endsWithBreak ? '\n' : '\n\n') : '\n')

  const last = lastContentNode(editor)
  const beforeLast = last?.previousSibling

  if (atEnd && last?.nodeName === 'BR' && beforeLast?.nodeName === 'BR') {
    const caret = document.createRange()

    caret.setStartAfter(beforeLast)
    caret.collapse(true)
    hit.selection.removeAllRanges()
    hit.selection.addRange(caret)
  }
}

/** The editor's last node, past the empty text nodes an edit can leave behind. */
function lastContentNode(editor: HTMLElement): ChildNode | null {
  let node = editor.lastChild

  while (node?.nodeType === Node.TEXT_NODE && !(node as Text).data) {
    node = node.previousSibling
  }

  return node
}

/** Range covering exactly `length` serialized characters immediately before a
 *  collapsed caret, spanning Chromium's split text nodes. Null when the caret
 *  isn't a collapsed selection in `editor`, or when a chip/<br>/block boundary
 *  interrupts before `length` characters are covered — a trigger token is
 *  always contiguous text, so anything else means "don't touch the DOM here".
 *
 *  This is what keeps chip insertion stable: Chromium fragments text nodes
 *  around contenteditable=false chips on every edit, so any commit path that
 *  demands the whole token inside ONE text node (the old check) degrades to a
 *  full re-render as soon as a chip exists anywhere in the line. */
export function rangeBeforeCaret(editor: HTMLElement, length: number): Range | null {
  const hit = composerSelectionRange(editor)

  if (!hit?.range.collapsed || length <= 0) {
    return null
  }

  let node: Node | null = hit.range.startContainer
  let offset = hit.range.startOffset

  // An element-positioned caret (common right after programmatic caret moves)
  // resolves to the end of the text node before it. A chip or <br> there means
  // no text token precedes the caret — bail rather than guess.
  if (node.nodeType !== Node.TEXT_NODE) {
    node = node.childNodes[offset - 1] ?? null

    if (node?.nodeType !== Node.TEXT_NODE) {
      return null
    }

    offset = (node.textContent || '').length
  }

  let startNode = node as Text
  let startOffset = offset
  let remaining = length

  while (remaining > 0) {
    if (startOffset >= remaining) {
      startOffset -= remaining
      remaining = 0

      break
    }

    remaining -= startOffset

    const prev: Node | null = startNode.previousSibling

    if (prev?.nodeType !== Node.TEXT_NODE) {
      return null
    }

    startNode = prev as Text
    startOffset = (prev.textContent || '').length
  }

  const range = document.createRange()

  range.setStart(startNode, startOffset)
  range.setEnd(hit.range.startContainer, hit.range.startOffset)

  return range
}

/** Swap the `length` characters immediately before a collapsed caret for
 *  `fragment`, leaving the caret after it. Returns whether it ran. Spans split
 *  text nodes (see rangeBeforeCaret) — a token typed around existing chips
 *  still commits in place instead of falling back to a full re-render. */
export function replaceBeforeCaret(editor: HTMLElement, length: number, fragment: DocumentFragment) {
  const range = rangeBeforeCaret(editor, length)

  if (!range) {
    return false
  }

  const tail = fragment.lastChild

  range.deleteContents()
  range.insertNode(fragment)

  if (tail) {
    range.setStartAfter(tail)
  }

  range.collapse(true)

  const selection = window.getSelection()

  selection?.removeAllRanges()
  selection?.addRange(range)

  return true
}

/** Backspace at a collapsed caret immediately after a chip: delete the chip AND
 *  the single trailing space we auto-insert after it, atomically — so removing a
 *  directive never strands an orphaned space (the contenteditable-driven cleanup
 *  was unreliable). Returns whether it ran.
 *
 *  "Immediately after" has to be read through Chromium's litter. Committing a
 *  completion empties the typed token's text node rather than removing it, and
 *  `Range.insertNode` splits around the caret, so the chip routinely sits
 *  between zero-length text nodes. Reading those as content made the caret look
 *  like it was after plain text; the delete declined and Chromium's own
 *  backspace bounced between the leftovers instead of removing the chip.
 *
 *  `beforeEdit` runs once the delete is certain, while the old state is intact. */
export function deleteChipBeforeCaret(editor: HTMLElement, beforeEdit?: () => void): boolean {
  const hit = composerSelectionRange(editor)

  if (!hit || !hit.range.collapsed) {
    return false
  }

  const { startContainer, startOffset } = hit.range
  let chip: ChildNode | null = null

  if (startContainer === editor) {
    chip = startOffset > 0 ? (editor.childNodes[startOffset - 1] ?? null) : null

    if (isEmptyTextNode(chip)) {
      chip = meaningfulPreviousSibling(chip)
    }
  } else if (startContainer.nodeType === Node.TEXT_NODE && startOffset === 0) {
    chip = meaningfulPreviousSibling(startContainer as ChildNode)
  }

  if (chip?.nodeType !== Node.ELEMENT_NODE || !(chip as HTMLElement).dataset.refText) {
    return false
  }

  beforeEdit?.()

  const after = meaningfulNextSibling(chip)
  chip.remove()

  // Drop the auto-inserted trailing space; keep any real following text.
  if (after?.nodeType === Node.TEXT_NODE) {
    const text = after.textContent ?? ''

    if (text === ' ') {
      after.remove()
    } else if (text.startsWith(' ')) {
      after.textContent = text.slice(1)
    }
  }

  const caret = document.createRange()

  if (after?.isConnected) {
    caret.setStartBefore(after)
  } else {
    caret.selectNodeContents(editor)
    caret.collapse(false)
  }

  caret.collapse(true)
  hit.selection.removeAllRanges()
  hit.selection.addRange(caret)

  return true
}

/** Remove a non-collapsed selection in-editor. Skips collapsed carets so word/
 *  line delete (Opt/Cmd+Backspace) stays native. Returns whether anything ran.
 *  `beforeEdit` runs first, only when something will be deleted. */
export function deleteSelectionInEditor(editor: HTMLElement, beforeEdit?: () => void) {
  const hit = composerSelectionRange(editor)

  if (!hit || hit.range.collapsed) {
    return false
  }

  beforeEdit?.()
  hit.range.deleteContents()
  hit.range.collapse(true)
  hit.selection.removeAllRanges()
  hit.selection.addRange(hit.range)

  return true
}

/** Serialize a draft string into chip-HTML for the contenteditable surface. */
export function composerHtml(text: string) {
  let cursor = 0
  let html = ''

  REF_RE.lastIndex = 0

  for (const match of text.matchAll(REF_RE)) {
    const index = match.index ?? 0
    html += escapeHtml(text.slice(cursor, index)).replace(/\n/g, '<br>')
    html += refChipHtml(match[1] || 'file', match[2] || '')
    cursor = index + match[0].length
  }

  return html + escapeHtml(text.slice(cursor)).replace(/\n/g, '<br>')
}

/** Walk a DOM subtree back to the plain `@kind:value` text it represents. */
export function composerPlainText(node: Node): string {
  if (node.nodeType === Node.TEXT_NODE) {
    return node.textContent || ''
  }

  if (node.nodeType !== Node.ELEMENT_NODE) {
    return ''
  }

  const el = node as HTMLElement

  if (el.dataset.refText) {
    return el.dataset.refText
  }

  // An editor holding nothing but the placeholder <br> is EMPTY. That <br> is
  // scaffolding normalizeComposerEditorDom adds so the contenteditable keeps
  // its height — not a line the user typed. Reading it as "\n" is how a
  // just-cleared composer stayed non-empty: the newline got stashed as the
  // session's draft and painted back on return.
  if (el.dataset.slot === RICH_INPUT_SLOT && el.childNodes.length === 1 && el.firstChild?.nodeName === 'BR') {
    return ''
  }

  if (el.tagName === 'BR') {
    return '\n'
  }

  const text = Array.from(node.childNodes).map(composerPlainText).join('')
  const block = el.tagName === 'DIV' || el.tagName === 'P'

  return block && text && el.dataset.slot !== RICH_INPUT_SLOT ? `${text}\n` : text
}

/** Where each composer's caret was when it lost focus, for the switch back to it. */
export const rememberedCarets = new WeakMap<HTMLElement, Range>()

export function placeCaretEnd(element: HTMLElement) {
  // A repaint can land on an editor React has already unmounted (the chat
  // bar toggles with the thread's loading gate). Selecting into a detached
  // node throws `addRange(): The given range isn't in document` from inside
  // the commit phase, and React re-renders in a loop on it (#117285).
  if (!element.isConnected) {
    return
  }

  const selection = window.getSelection()

  // Behind an open overlay, `addRange` would pull focus out of it. Moving the
  // range already selected does not. With no caret in the editor there is
  // nothing to move: focusEditorWithCaret places it when focus comes back.
  if (overlayHoldsFocusFrom(element)) {
    const current = selection?.rangeCount ? selection.getRangeAt(0) : null

    if (current && element.contains(current.commonAncestorContainer)) {
      current.selectNodeContents(element)
      current.collapse(false)
    }

    // Remembered from the text this repaint replaced.
    rememberedCarets.delete(element)

    return
  }

  const range = document.createRange()

  range.selectNodeContents(element)
  range.collapse(false)
  selection?.removeAllRanges()
  selection?.addRange(range)
  revealCaret(element)
}

/** The editor `scrollTop` that brings a caret spanning `caret.top..bottom`
 *  (client px) inside the visible band `viewport`, or null when it's already
 *  visible. Moves the nearest edge only, like `block: 'nearest'`. */
export function caretRevealScrollTop(
  caret: { bottom: number; top: number },
  viewport: { bottom: number; top: number },
  scrollTop: number
): number | null {
  if (caret.top < viewport.top) {
    return scrollTop - (viewport.top - caret.top)
  }

  if (caret.bottom > viewport.bottom) {
    return scrollTop + (caret.bottom - viewport.bottom)
  }

  return null
}

function caretClientRect(range: Range): { bottom: number; top: number } | null {
  const end = range.cloneRange()
  end.collapse(false)

  const rects = typeof end.getClientRects === 'function' ? end.getClientRects() : null

  if (rects?.length) {
    return rects[rects.length - 1]
  }

  // Chromium gives a caret between elements (after a chip or <br>, or at the
  // editor's end, which is where inserts leave it) no box. Measure a probe
  // there instead. A text-node caret always has a box, so the probe never
  // splits text.
  if (end.startContainer.nodeType === Node.TEXT_NODE) {
    return null
  }

  const probe = document.createElement('span')
  probe.textContent = '\u200b'
  end.insertNode(probe)

  const rect = probe.getBoundingClientRect()

  probe.remove()

  return rect
}

const pendingReveals = new WeakSet<HTMLElement>()

/** Scroll the editor so its caret is visible, on the next frame (one per
 *  frame across a burst of inserts). Chromium only does this itself for native
 *  edit commands; programmatic inserts (paste, voice transcripts, repaints)
 *  leave the caret wherever the old scroll position puts it (#79806). Local to
 *  the editor: `scrollIntoView` would also move the transcript. */
export function revealCaret(editor: HTMLElement) {
  if (pendingReveals.has(editor)) {
    return
  }

  pendingReveals.add(editor)
  window.requestAnimationFrame(() => {
    pendingReveals.delete(editor)

    const selection = window.getSelection()
    const range = selection?.rangeCount ? selection.getRangeAt(0) : null

    if (!editor.isConnected || !range || !editor.contains(range.endContainer)) {
      return
    }

    const caret = caretClientRect(range)

    if (!caret) {
      return
    }

    const top = editor.getBoundingClientRect().top + editor.clientTop
    const next = caretRevealScrollTop(caret, { bottom: top + editor.clientHeight, top }, editor.scrollTop)

    if (next !== null) {
      editor.scrollTop = next
    }
  })
}

/** Length of `composerPlainText` over the part of `editor` before the boundary
 *  (`container`, `offset`), read in place: cloning that part copied every text
 *  node and chip icon before the caret each time an undo point was banked. The
 *  editor root never adds a block's trailing newline, and an element the
 *  boundary sits in counts as far as the boundary (a chip or <br>, whole). */
function plainTextLengthBefore(editor: HTMLElement, container: Node, offset: number): number {
  let reached = false

  const childrenLength = (element: Node): number => {
    const limit = element === container ? offset : Infinity
    let length = 0
    let index = 0

    for (let child = element.firstChild; child && index < limit && !reached; child = child.nextSibling) {
      length += nodeLength(child)
      index += 1
    }

    reached ||= element === container

    // Nothing but the placeholder <br> before the boundary reads as empty.
    return element === editor && index === 1 && element.firstChild?.nodeName === 'BR' ? 0 : length
  }

  const nodeLength = (node: Node): number => {
    if (node.nodeType !== Node.ELEMENT_NODE) {
      reached ||= node === container

      return node.nodeType !== Node.TEXT_NODE ? 0 : node === container ? offset : (node as Text).length
    }

    const el = node as HTMLElement

    if (el.dataset.refText || el.tagName === 'BR') {
      reached ||= el.contains(container)

      return el.dataset.refText ? el.dataset.refText.length : 1
    }

    const length = childrenLength(el)

    return length > 0 && (el.tagName === 'DIV' || el.tagName === 'P') ? length + 1 : length
  }

  return childrenLength(editor)
}

/** The caret's offset in `composerPlainText` coordinates, so it can be restored
 *  after the editor is re-rendered from text (undo/redo). A chip counts as its
 *  whole `@kind:value` text — the same units the snapshot measures. */
export function caretOffsetInEditor(editor: HTMLElement): number {
  const selection = window.getSelection()
  const range = selection?.rangeCount ? selection.getRangeAt(0) : null

  if (!range || !editor.contains(range.commonAncestorContainer)) {
    return composerPlainText(editor).length
  }

  return plainTextLengthBefore(editor, range.startContainer, range.startOffset)
}

/** Place the caret `offset` characters into the editor, in the same
 *  `composerPlainText` coordinates `caretOffsetInEditor` reports. Lands after a
 *  chip it would otherwise split, since a chip is a single atomic unit. */
export function placeCaretAtOffset(editor: HTMLElement, offset: number) {
  const selection = window.getSelection()

  if (!selection) {
    return
  }

  let remaining = offset

  const walk = (node: Node): Range | null => {
    for (const child of Array.from(node.childNodes)) {
      if (child.nodeType === Node.TEXT_NODE) {
        const length = (child.textContent || '').length

        if (remaining <= length) {
          const range = document.createRange()
          range.setStart(child, remaining)
          range.collapse(true)

          return range
        }

        remaining -= length

        continue
      }

      if (child.nodeType !== Node.ELEMENT_NODE) {
        continue
      }

      const el = child as HTMLElement

      // Chips and <br> are atomic: consume their serialized length whole.
      if (el.dataset.refText || el.tagName === 'BR') {
        const length = el.dataset.refText ? el.dataset.refText.length : 1

        if (remaining < length) {
          const range = document.createRange()
          range.setStartBefore(el)
          range.collapse(true)

          return range
        }

        remaining -= length

        continue
      }

      const hit = walk(el)

      if (hit) {
        return hit
      }
    }

    return null
  }

  const range = editor.isConnected ? walk(editor) : null

  if (range?.startContainer.isConnected) {
    selection.removeAllRanges()
    selection.addRange(range)

    return
  }

  placeCaretEnd(editor)
}

/** Drop `node`. When `selected` is the focused caret's container and this node
 *  holds it, put the caret back at the same plain-text offset.
 *
 *  Does not read the live selection. Tab-switch cleanup removes a placeholder
 *  `<br>` while serializing the draft, and `getSelection` / `getRangeAt` there
 *  flush layout. A break is not the caret container — the caret is an offset
 *  on its parent — so those removals pass null. A focused phantom block the
 *  caret sits in passes the container already resolved by the caller. */
function removeComposerJunk(editor: HTMLElement, node: ChildNode, selected: Node | null) {
  const offset =
    document.activeElement === editor && selected && node.contains(selected) ? caretOffsetInEditor(editor) : null

  node.remove()

  if (offset !== null) {
    placeCaretAtOffset(editor, Math.min(offset, composerPlainText(editor).length))
  }
}

/** Nothing but a break / whitespace (recursively) — i.e. no real text or chip. */
function isBlankNode(node: ChildNode | null): boolean {
  if (!node) {
    return false
  }

  if (node.nodeName === 'BR') {
    return true
  }

  if (node.nodeType === Node.TEXT_NODE) {
    return !(node.textContent || '').trim()
  }

  if (node.nodeType === Node.ELEMENT_NODE) {
    const el = node as HTMLElement

    return !el.dataset.refText && Array.from(el.childNodes).every(isBlankNode)
  }

  return false
}

function unwrapLoneBlockWrapper(editor: HTMLElement) {
  if (editor.childNodes.length !== 1 || editor.firstChild?.nodeType !== Node.ELEMENT_NODE) {
    return
  }

  const wrapper = editor.firstChild as HTMLElement

  if ((wrapper.tagName !== 'DIV' && wrapper.tagName !== 'P') || wrapper.dataset.slot === RICH_INPUT_SLOT) {
    return
  }

  // Moving the text nodes out resets Chromium's selection to the editor's
  // start. Keep DOM endpoints (and direction), not serialized text offsets:
  // chips are atomic and the wrapper's trailing newline is being removed.
  // The caret can also sit at the editor's own element position — that is
  // what placeCaretEnd and paste's setStartAfter leave behind — and such a
  // selection must be restored too, or it collapses to offset 0 and the
  // next paste lands at the very start of the draft (#139578).
  const selection = editor.ownerDocument.getSelection()
  const anchorNode = selection?.anchorNode
  const focusNode = selection?.focusNode
  const anchorOffset = selection?.anchorOffset ?? 0
  const focusOffset = selection?.focusOffset ?? 0

  const ownsSelection =
    anchorNode &&
    focusNode &&
    (anchorNode === editor || wrapper.contains(anchorNode)) &&
    (focusNode === editor || wrapper.contains(focusNode))

  editor.replaceChildren(...Array.from(wrapper.childNodes))

  if (ownsSelection && anchorNode && focusNode && editor.isConnected) {
    // An element-positioned endpoint past the wrapper (the editor held
    // exactly one child, so any offset > 0 meant "after it") maps to the
    // editor's new end; an offset of 0 keeps meaning "before the text".
    const endpoint = (node: Node, offset: number): [Node, number] => {
      if (node === wrapper) {
        return [editor, offset]
      }

      return node === editor && offset > 0 ? [editor, editor.childNodes.length] : [node, offset]
    }

    selection?.setBaseAndExtent(...endpoint(anchorNode, anchorOffset), ...endpoint(focusNode, focusOffset))
  }
}

/** Drop contenteditable junk that serializes as `\n` and falsely expands the
 *  composer. Editing around a contenteditable=false chip makes Chromium wrap the
 *  remainder in stray block <div>s / trailing <br>s — none of which our own
 *  rendering emits (we use text nodes + <br> + chips). Real <br> line breaks
 *  (Shift+Enter, which sit after actual text) are preserved. */
export function normalizeComposerEditorDom(editor: HTMLElement) {
  // Resolved only if some removal below can delete the caret's container.
  // Tab switches call this to serialize a draft; they are not removing a chip,
  // and reading the selection here flushes layout for the whole transcript.
  let selectedContainer: Node | null | undefined

  const collapsedSelection = (): Node | null => {
    if (selectedContainer === undefined) {
      selectedContainer = composerCollapsedSelectionContainer(editor)
    }

    return selectedContainer
  }

  // Chromium's zero-length text nodes first: every check below reads siblings,
  // and litter between them makes a chip look like it has text either side.
  // Only the caret's own empty node must stay, so the selection is read only
  // when one of these nodes actually exists.
  for (const child of Array.from(editor.childNodes)) {
    if (isEmptyTextNode(child) && child !== collapsedSelection()) {
      child.remove()
    }
  }

  // A trailing block wrapper holding only a break/whitespace is the phantom
  // "new line" Chromium adds after a chip on backspace — drop it. Focused, the
  // caret may sit inside that block, so the selection is read then. A hidden
  // keep-alive composer is not the active element and drops it without a read.
  const tailBlock = editor.lastChild as HTMLElement | null

  if (
    tailBlock?.nodeType === Node.ELEMENT_NODE &&
    (tailBlock.tagName === 'DIV' || tailBlock.tagName === 'P') &&
    isBlankNode(tailBlock)
  ) {
    removeComposerJunk(editor, tailBlock, document.activeElement === editor ? collapsedSelection() : null)
  }

  // Unwrap a lone block wrapper back to inline content.
  unwrapLoneBlockWrapper(editor)

  // A trailing <br> right after a chip / only whitespace is a phantom line.
  const last = editor.lastChild

  if (last?.nodeName === 'BR') {
    let prev: ChildNode | null = last.previousSibling

    while (prev?.nodeType === Node.TEXT_NODE && !(prev.textContent || '').trim()) {
      prev = prev.previousSibling
    }

    if (!prev || (prev as HTMLElement).dataset?.refText) {
      // The break is not a chip. A collapsed caret beside it is an offset on
      // the parent and survives removal, so the placeholder break tab switches
      // drop — and the phantom break after a chip — must not read the selection.
      // A container already resolved for the empty-text sweep is reused when
      // the caret really does sit on this break.
      const selected = selectedContainer && last.contains(selectedContainer) ? selectedContainer : null

      removeComposerJunk(editor, last, selected)
    }
  }

  // ContentEditable elements with no children can visually collapse to
  // near-zero height in some browsers (especially Chromium), causing the
  // composer to appear as a tiny dot/pixel. Ensure there's always at least
  // one <br> so the element maintains intrinsic height. The CSS min-height
  // is a belt; the <br> is suspenders — together they prevent the shrink.
  // That break is also why emptiness has to be marked, not inferred.
  markEditorEmptiness(editor)

  if (editor.childNodes.length === 0) {
    editor.appendChild(document.createElement('br'))
  }
}
