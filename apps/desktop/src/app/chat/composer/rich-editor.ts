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

/** The live collapsed selection container, if it belongs to this editor. */
function composerCollapsedSelectionContainer(editor: HTMLElement): Node | null {
  const selection = window.getSelection()

  if (!selection?.isCollapsed || selection.rangeCount === 0) {
    return null
  }

  const range = selection.getRangeAt(0)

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

  return `<span contenteditable="false" title="${escapeHtml(id)}" data-ref-text="${escapeHtml(text)}" data-ref-id="${escapeHtml(id)}" data-ref-kind="${escapeHtml(kind)}" ${refAttrsHtml(kind)}>${directiveIconSvg(kind)}${escapeHtml(label)}</span>`
}

export function refChipElement(kind: string, rawValue: string, displayLabel?: string) {
  const id = unquoteRef(rawValue)
  const text = `@${kind}:${quoteRefValue(id)}`
  const chip = document.createElement('span')

  chip.contentEditable = 'false'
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

/** Serialized text from the editor's start up to (`container`, `offset`).
 *
 *  Chips are ATOMIC here: each contributes an object-replacement placeholder
 *  rather than leaking its label text, and a <br> contributes a newline. That
 *  makes a chip edge read as a token boundary, which is what both trigger
 *  detection and directive recognition need. */
export function serializeTextBefore(editor: HTMLElement, container: Node, offset: number): string {
  const probe = document.createRange()

  probe.selectNodeContents(editor)
  probe.setEnd(container, offset)

  const scratch = document.createElement('div')

  scratch.append(probe.cloneContents())

  for (const chip of scratch.querySelectorAll('[data-ref-text]')) {
    chip.replaceWith('\uFFFC')
  }

  for (const br of scratch.querySelectorAll('br')) {
    br.replaceWith('\n')
  }

  return scratch.textContent ?? ''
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

/** The caret the user last placed in `editor`, in `composerPlainText` offset
 *  coordinates, together with the draft it was measured against.
 *
 *  `renderComposerContents` replaces the editor's children, and `focus()` on a
 *  non-empty contentEditable while the document selection lives elsewhere does
 *  not restore any prior caret: Chromium parks the selection at the draft's
 *  start. That is not the caret the user left — clicking into the transcript
 *  and coming back used to paste at the front of the sentence
 *  ("副官與財務守門員你現在是…" instead of "…執行副官與財務守門員"). Moving the
 *  caret to the end instead is equally wrong, so the real caret is remembered
 *  as the user moves it and restored when a programmatic focus invents one. */
const rememberedCarets = new WeakMap<HTMLElement, { offset: number; text: string }>()

/** Record the live caret of `editor` while the user is editing, so a later
 *  programmatic focus can put it back. Non-collapsed selections are not
 *  recorded: there is no caret position to restore from a selected span. */
export function rememberComposerCaret(editor: HTMLElement) {
  const hit = composerSelectionRange(editor)

  if (!hit || !hit.range.collapsed) {
    return
  }

  rememberedCarets.set(editor, { offset: caretOffsetInEditor(editor), text: composerPlainText(editor) })
}

/** The caret the user left in this draft, or null when the draft's text changed
 *  since it was recorded — an offset measured against different characters must
 *  not be re-anchored into this one. */
function rememberedCaretFor(editor: HTMLElement): number | null {
  const saved = rememberedCarets.get(editor)

  return saved && saved.text === composerPlainText(editor) ? saved.offset : null
}

/** Gesture ledger per editor: a selectionchange is only the user's caret when a
 *  gesture (pointer, key, paste, IME commit) caused it. `caretRecorded` marks
 *  the gesture whose selectionchange was already handled — the focus-initiated
 *  one must not overwrite the caret `normalizeLeadingCaret` just restored. */
const caretGestures = new WeakMap<HTMLElement, number>()
const caretRecorded = new WeakMap<HTMLElement, number>()

/** Note a user gesture in `editor`, so the selectionchange it causes is
 *  remembered as the caret the user placed. Programmatic focus never calls
 *  this: Chromium's own caret there is not the user's. */
export function noteComposerGesture(editor: HTMLElement) {
  caretGestures.set(editor, (caretGestures.get(editor) ?? 0) + 1)
}

/** Mark the current gesture as already handled: the selectionchange a
 *  programmatic focus fires right after is Chromium's, not the user's. */
export function ignoreComposerCaretEcho(editor: HTMLElement) {
  caretRecorded.set(editor, caretGestures.get(editor) ?? 0)
}

/** Remember the live caret when this selectionchange followed a gesture. */
export function rememberComposerCaretOnGesture(editor: HTMLElement) {
  const gesture = caretGestures.get(editor) ?? 0

  if ((caretRecorded.get(editor) ?? 0) === gesture) {
    return
  }

  caretRecorded.set(editor, gesture)
  rememberComposerCaret(editor)
}

/** Pointer epoch per editor: the gesture counter value of the last pointer
 *  press, still unclaimed by a selectionchange.
 *
 *  A click's caret exists BEFORE the selectionchange that attests to it — the
 *  focus event lands in between — so a focus-time repair cannot wait for the
 *  memory to catch up, and a wall-clock window is the wrong shape: it expires
 *  on its own, while the press it describes is still the thing that put the
 *  caret where it is. This epoch ends only when a caret change is recorded
 *  (the pointer's own selectionchange, or a keyboard/input one after it). */
const pointerPresses = new WeakMap<HTMLElement, number>()

/** A pointer press inside `editor`: the caret it places is the user's own. */
export function noteComposerPointerGesture(editor: HTMLElement) {
  noteComposerGesture(editor)
  pointerPresses.set(editor, caretGestures.get(editor) ?? 0)
}

/** True while the last pointer press has not yet been seen by a
 *  selectionchange — i.e. the caret on screen is the one that press placed.
 *  Programmatic focus never bumps this, so Chromium's invented caret can't
 *  masquerade as a user's. */
export function composerCaretPointerPlaced(editor: HTMLElement): boolean {
  const press = pointerPresses.get(editor)

  return press !== undefined && press > (caretRecorded.get(editor) ?? 0)
}

/** Did the user put the live caret where it is, or did a paint / programmatic
 *  focus park it there? On screen the two are identical — both are a collapsed
 *  caret at offset 0 — so a start caret is only Chromium's litter when nothing
 *  the user did accounts for it.
 *
 *  A gesture-driven selectionchange is the only writer of the memory, so
 *  "recorded offset === live offset for this draft text" means the caret in
 *  front of us is exactly the one the user last placed (a click on the first
 *  character, Home, ⌘↑). A pointer press still waiting for its selectionchange
 *  counts too: the caret is already placed, only the echo is late. */
export function composerCaretIsUserPlaced(editor: HTMLElement): boolean {
  if (composerCaretPointerPlaced(editor)) {
    return true
  }

  const hit = composerSelectionRange(editor)

  if (!hit?.range.collapsed) {
    return false
  }

  const remembered = rememberedCaretFor(editor)

  return remembered !== null && remembered === caretOffsetInEditor(editor)
}

/** Is the live selection a collapsed caret parked at the draft's very start?
 *
 *  Both shapes Chromium invents land here: a repaint leaves the boundary on the
 *  editor element at `(editor, 0)`, and `focus()` leaves it in the first TEXT
 *  node at offset 0. A click or Home key inside real text lands in a TEXT node
 *  too, so this alone never decides where an insert goes — only whether the
 *  remembered caret is worth restoring. */
function isCaretAtDraftStart(editor: HTMLElement, hit: ReturnType<typeof composerSelectionRange>): boolean {
  if (!hit || !hit.range.collapsed || !composerPlainText(editor).length) {
    return false
  }

  return caretOffsetInEditor(editor) === 0
}

/** Repair a caret a paint or a programmatic focus parked at the draft's start:
 *  put back the caret the user actually left, or — when nothing was ever
 *  recorded — park it at the end so a keystroke appends. No-op for a real
 *  caret anywhere else, an empty editor, a non-collapsed selection, and for a
 *  start caret the user placed themselves (a click on the first character,
 *  Home, ⌘↑): that one is not litter and must not be moved at all. */
export function normalizeLeadingCaret(editor: HTMLElement) {
  const hit = composerSelectionRange(editor)

  if (!isCaretAtDraftStart(editor, hit) || composerCaretIsUserPlaced(editor)) {
    return
  }

  const remembered = rememberedCaretFor(editor)

  if (remembered !== null && remembered > 0) {
    placeCaretAtOffset(editor, Math.min(remembered, composerPlainText(editor).length))

    return
  }

  placeCaretEnd(editor)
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
  const scoped = consumeBefore > 0 ? rangeBeforeCaret(editor, consumeBefore) : null

  if (scoped) {
    scoped.deleteContents()
    scoped.collapse(true)

    const selection = window.getSelection()

    selection?.removeAllRanges()
    selection?.addRange(scoped)
  }

  // A caret Chromium parked at the draft's start (a programmatic focus, or the
  // paint that runs after one) is not where the user left it: restore the
  // remembered caret before measuring the insert point. A start caret the user
  // placed — clicked the first character, pressed Home or ⌘↑ — is NOT that
  // litter; treating it as such is what appended a paste to the end of a draft
  // whose caret was on its first character. Only the memory moves the caret;
  // this heuristic never picks the landing spot, it only vetoes one.
  const rawHit = composerSelectionRange(editor)
  const inventedStart = isCaretAtDraftStart(editor, rawHit) && !composerCaretIsUserPlaced(editor)

  if (inventedStart) {
    const remembered = rememberedCaretFor(editor)

    if (remembered !== null && remembered > 0) {
      placeCaretAtOffset(editor, Math.min(remembered, composerPlainText(editor).length))
    }
  }

  // Still an invented start caret on a non-empty draft: there is no real caret
  // to insert at, so the insert appends instead of prepending to the sentence.
  const liveHit = composerSelectionRange(editor)
  const hit = isCaretAtDraftStart(editor, liveHit) && !composerCaretIsUserPlaced(editor) ? null : liveHit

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
 *  backspace bounced between the leftovers instead of removing the chip. */
export function deleteChipBeforeCaret(editor: HTMLElement): boolean {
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
 *  line delete (Opt/Cmd+Backspace) stays native. Returns whether anything ran. */
export function deleteSelectionInEditor(editor: HTMLElement) {
  const hit = composerSelectionRange(editor)

  if (!hit || hit.range.collapsed) {
    return false
  }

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

export function placeCaretEnd(element: HTMLElement) {
  // A repaint can land on an editor React has already unmounted (the chat
  // bar toggles with the thread's loading gate). Selecting into a detached
  // node throws `addRange(): The given range isn't in document` from inside
  // the commit phase, and React re-renders in a loop on it (#117285).
  if (!element.isConnected) {
    return
  }

  const range = document.createRange()
  const selection = window.getSelection()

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

/** The caret's offset in `composerPlainText` coordinates, so it can be restored
 *  after the editor is re-rendered from text (undo/redo). A chip counts as its
 *  whole `@kind:value` text — the same units the snapshot measures. */
export function caretOffsetInEditor(editor: HTMLElement): number {
  const selection = window.getSelection()
  const range = selection?.rangeCount ? selection.getRangeAt(0) : null

  if (!range || !editor.contains(range.commonAncestorContainer)) {
    return composerPlainText(editor).length
  }

  const before = range.cloneRange()
  before.selectNodeContents(editor)
  before.setEnd(range.startContainer, range.startOffset)

  // The scratch container must carry the editor's slot marker: composerPlainText
  // appends a trailing "\n" to any other block element, which would inflate
  // every offset by one and land the restored caret a character late.
  const container = document.createElement('div')
  container.dataset.slot = RICH_INPUT_SLOT
  container.append(before.cloneContents())

  return composerPlainText(container).length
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

/** Snapshot only when cleanup actually removes the focused caret's container;
 * cloning the draft on every input flush makes ordinary typing needlessly costly. */
function removeComposerJunk(editor: HTMLElement, node: ChildNode) {
  const selected = composerCollapsedSelectionContainer(editor)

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

/** Drop contenteditable junk that serializes as `\n` and falsely expands the
 *  composer. Editing around a contenteditable=false chip makes Chromium wrap the
 *  remainder in stray block <div>s / trailing <br>s — none of which our own
 *  rendering emits (we use text nodes + <br> + chips). Real <br> line breaks
 *  (Shift+Enter, which sit after actual text) are preserved. */
export function normalizeComposerEditorDom(editor: HTMLElement) {
  const selectedContainer = composerCollapsedSelectionContainer(editor)

  // Chromium's zero-length text nodes first: every check below reads siblings,
  // and litter between them makes a chip look like it has text either side.
  for (const child of Array.from(editor.childNodes)) {
    if (isEmptyTextNode(child) && child !== selectedContainer) {
      child.remove()
    }
  }

  // A trailing block wrapper holding only a break/whitespace is the phantom
  // "new line" Chromium adds after a chip on backspace — drop it.
  const tailBlock = editor.lastChild as HTMLElement | null

  if (
    tailBlock?.nodeType === Node.ELEMENT_NODE &&
    (tailBlock.tagName === 'DIV' || tailBlock.tagName === 'P') &&
    isBlankNode(tailBlock)
  ) {
    removeComposerJunk(editor, tailBlock)
  }

  // Unwrap a lone block wrapper back to inline content.
  if (editor.childNodes.length === 1 && editor.firstChild?.nodeType === Node.ELEMENT_NODE) {
    const wrapper = editor.firstChild as HTMLElement

    if ((wrapper.tagName === 'DIV' || wrapper.tagName === 'P') && wrapper.dataset.slot !== RICH_INPUT_SLOT) {
      // Moving the text nodes out resets Chromium's selection to the editor's
      // start. Keep DOM endpoints (and direction), not serialized text offsets:
      // chips are atomic and the wrapper's trailing newline is being removed.
      const selection = editor.ownerDocument.getSelection()
      const anchorNode = selection?.anchorNode
      const focusNode = selection?.focusNode
      const anchorOffset = selection?.anchorOffset ?? 0
      const focusOffset = selection?.focusOffset ?? 0
      const ownsSelection = anchorNode && focusNode && wrapper.contains(anchorNode) && wrapper.contains(focusNode)

      editor.replaceChildren(...Array.from(wrapper.childNodes))

      if (ownsSelection && editor.isConnected) {
        selection?.setBaseAndExtent(
          anchorNode === wrapper ? editor : anchorNode,
          anchorOffset,
          focusNode === wrapper ? editor : focusNode,
          focusOffset
        )
      }
    }
  }

  // A trailing <br> right after a chip / only whitespace is a phantom line.
  const last = editor.lastChild

  if (last?.nodeName === 'BR') {
    let prev: ChildNode | null = last.previousSibling

    while (prev?.nodeType === Node.TEXT_NODE && !(prev.textContent || '').trim()) {
      prev = prev.previousSibling
    }

    if (!prev || (prev as HTMLElement).dataset?.refText) {
      removeComposerJunk(editor, last)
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
