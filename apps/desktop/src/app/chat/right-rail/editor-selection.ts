import { atom } from 'nanostores'

/** One end of a selection: 1-based line, 1-based column counted in UTF-16 units (CodeMirror's). */
export interface SelectionPoint {
  col: number
  line: number
}

/** An editor selection captured when the user sent it. Client-side provenance: the Desktop editor
 *  knows the buffer version and whether the text is saved; ACP has no field for either. */
export interface SentSelection {
  /** Absolute path of the edited file. */
  path: string
  from: SelectionPoint
  to: SelectionPoint
  /** Character offsets into the buffer at send time, for exact re-selection. */
  fromOffset: number
  toOffset: number
  text: string
  /** Edit counter of the buffer when sent; bumps on every change. */
  version: number
  /** The buffer differed from the saved file when sent. */
  unsaved: boolean
  /** The chat's workspace (cwd) the selection was sent from. */
  workspace: string
}

export type SelectionDelivery = 'sent' | 'staged'

// Port of agent/context_references.py::_REFERENCE_START + inert_references: the `@` of anything the
// gateway would expand (`@file:`, `@diff`, a plugin `@kind:`) becomes fullwidth `＠`, so the
// selected text and its provenance reach the model as words and nothing is read from disk.
const REFERENCE_START = /(?<![\p{L}\p{N}_/])@(?:(?:diff|staged)(?![\p{L}\p{N}_-])|[A-Za-z][\p{L}\p{N}_-]*:(?=\S|$))/gu

export function inertReferences(text: string): string {
  return text.replace(REFERENCE_START, match => `\uff20${match.slice(1)}`)
}

function fileUri(path: string): string {
  const posix = path.replace(/\\/g, '/')
  const encoded = encodeURI(posix).replace(/#/g, '%23').replace(/\?/g, '%3F')

  return `file://${posix.startsWith('/') ? '' : '/'}${encoded}`
}

function fence(text: string): string {
  let ticks = '```'

  while (text.includes(ticks)) {
    ticks += '`'
  }

  return ticks
}

/** The provenance line: URI, exact range, buffer version and workspace. Inert, never resolved. */
export function selectionProvenance(selection: SentSelection): string {
  const { from, to } = selection

  return inertReferences(
    [
      `uri: ${fileUri(selection.path)}`,
      `range: ${from.line}:${from.col}-${to.line}:${to.col}`,
      `buffer: v${selection.version}, ${selection.unsaved ? 'unsaved edits' : 'saved'}`,
      `workspace: ${selection.workspace || '(none)'}`
    ].join(' · ')
  )
}

/** The composer text for a sent selection: a heading, the inert provenance line and ONLY the
 *  selected buffer text. Nothing the gateway expands, so no saved line outside the selection
 *  (or stale disk text) is added. */
export function selectionComposerText(selection: SentSelection): string {
  const body = inertReferences(selection.text)
  const ticks = fence(body)

  return `Editor selection (from the open buffer, not read from disk)\n${selectionProvenance(selection)}\n${ticks}\n${body}\n${ticks}\n`
}

/** A sent selection is stale once the buffer no longer holds the same text at the same offsets. */
export function selectionStale(selection: SentSelection, buffer: string): boolean {
  return buffer.slice(selection.fromOffset, selection.toOffset) !== selection.text
}

export interface RecordedSelection extends SentSelection {
  delivery: SelectionDelivery
  provenance: string
}

/** Selections staged from the editor, one per file, newest last. */
export const $sentSelections = atom<readonly RecordedSelection[]>([])

export function recordStagedSelection(selection: SentSelection) {
  const entry: RecordedSelection = { ...selection, delivery: 'staged', provenance: selectionProvenance(selection) }
  $sentSelections.set([...$sentSelections.get().filter(item => item.path !== selection.path), entry])
}

/** Called with each submitted prompt's text: a staged selection whose provenance it carries is sent. */
export function markSelectionsSent(text: unknown) {
  if (typeof text !== 'string' || !text) {
    return
  }

  const carried = (item: RecordedSelection) => item.delivery === 'staged' && text.includes(item.provenance)
  const current = $sentSelections.get()

  if (current.some(carried)) {
    $sentSelections.set(current.map(item => (carried(item) ? { ...item, delivery: 'sent' } : item)))
  }
}

export function lastSentSelection(path: string): RecordedSelection | undefined {
  return $sentSelections.get().findLast(item => item.path === path)
}
