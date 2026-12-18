import { formatRefValue } from '@/components/assistant-ui/directive-text'
import { translateNow } from '@/i18n'
import { contextPath } from '@/lib/chat-runtime'
import type { SessionOwnerRoute } from '@/store/session-request-router'

import type { DroppedFile } from '../hooks/use-composer-actions'

import {
  composerPlainText,
  normalizeComposerEditorDom,
  placeCaretEnd,
  refChipElement,
  RICH_INPUT_SLOT
} from './rich-editor'

/** A chip to insert: a raw `@kind:value` string, or a typed value + display label. */
export type InlineRefInput = string | { kind: string; label?: string; value: string }

/** A dragged sidebar session — carried in-memory by the pointer drag session
 *  (session-drag.ts); sessions never ride native DnD. */
export interface SessionDragPayload {
  id: string
  /** The session's exact owner, when the drag source knows one: routes the split's tile to the
   *  backend that owns the chat. Absent on classic callers. */
  ownerRoute?: SessionOwnerRoute
  profile: string
  title: string
}

/** A session's friendly display label — its title, or a localized fallback. */
export const sessionLabel = ({ id, title }: SessionDragPayload) =>
  title || translateNow('sidebar.row.untitledChat', id.slice(0, 8))

/** Build a `@session:<profile>/<id>` chip. Value carries the metadata the agent
 * needs to resolve the link (session_search); label shows the friendly title. */
export function sessionInlineRef(payload: SessionDragPayload): InlineRefInput {
  return { kind: 'session', label: sessionLabel(payload), value: `${payload.profile || 'default'}/${payload.id}` }
}

export function dragHasAttachments(transfer: DataTransfer | null, pathsMime: string) {
  if (!transfer) {
    return false
  }

  const types = Array.from(transfer.types || [])

  // A browser link drag carries `text/uri-list` (on Windows also a virtual
  // shortcut File); accept it so the link lands as an `@url:` chip.
  if (types.includes(pathsMime) || types.includes('text/uri-list')) {
    return true
  }

  if (types.includes('Files')) {
    return true
  }

  return Array.from(transfer.items || []).some(item => item.kind === 'file')
}

export function droppedFileInlineRef(candidate: DroppedFile, cwd: string | null | undefined) {
  if (candidate.url) {
    return `@url:${formatRefValue(candidate.url)}`
  }

  if (!candidate.path) {
    return null
  }

  const rel = contextPath(candidate.path, cwd || '')

  if (candidate.line) {
    const { line, lineEnd } = candidate
    const range = lineEnd && lineEnd > line ? `${line}-${lineEnd}` : `${line}`

    return `@line:${formatRefValue(`${rel}:${range}`)}`
  }

  const kind = candidate.isDirectory ? 'folder' : 'file'

  return `@${kind}:${formatRefValue(rel, kind)}`
}

/** Resolve a batch of drops to their inline `@file:`/`@line:`/`@folder:` refs,
 * dropping any that carry no path. */
export function droppedFileInlineRefs(candidates: DroppedFile[], cwd: string | null | undefined): string[] {
  return candidates.map(candidate => droppedFileInlineRef(candidate, cwd)).filter((ref): ref is string => Boolean(ref))
}

function parseInlineRef(ref: InlineRefInput): { kind: string; label?: string; rawValue: string } | null {
  if (typeof ref !== 'string') {
    return { kind: ref.kind, label: ref.label, rawValue: ref.value }
  }

  const match = ref.match(/^@([^:]+):(.+)$/)

  if (!match) {
    return null
  }

  return { kind: match[1] || 'file', rawValue: match[2] || '' }
}

function plainTextInRange(editor: HTMLDivElement, range: Range, edge: 'after' | 'before') {
  const slice = range.cloneRange()
  slice.selectNodeContents(editor)

  if (edge === 'before') {
    slice.setEnd(range.startContainer, range.startOffset)
  } else {
    slice.setStart(range.endContainer, range.endOffset)
  }

  // Carry the editor's slot marker: composerPlainText appends a trailing "\n"
  // to any other block element, so a bare <div> made `beforeText` always look
  // like it ended in whitespace and the separating space was never inserted —
  // a chip dropped after a word came out glued to it (`review@file:...`).
  const container = document.createElement('div')
  container.dataset.slot = RICH_INPUT_SLOT
  container.appendChild(slice.cloneContents())

  return composerPlainText(container)
}

function buildRefFragment(
  refs: readonly { kind: string; label?: string; rawValue: string }[],
  { needsBeforeSpace, needsAfterSpace }: { needsAfterSpace: boolean; needsBeforeSpace: boolean }
) {
  const fragment = document.createDocumentFragment()

  if (needsBeforeSpace) {
    fragment.append(document.createTextNode(' '))
  }

  refs.forEach((ref, index) => {
    if (index > 0) {
      fragment.append(document.createTextNode(' '))
    }

    fragment.append(refChipElement(ref.kind, ref.rawValue, ref.label))
  })

  if (needsAfterSpace) {
    fragment.append(document.createTextNode(' '))
  }

  return fragment
}

/** The space left after the previous quote would show as an empty line between two blocks. */
function dropTrailingBlankText(editor: HTMLElement) {
  while (
    editor.lastChild?.nodeType === Node.TEXT_NODE &&
    !(editor.lastChild.textContent || '').trim() &&
    editor.childNodes.length > 1
  ) {
    editor.lastChild.remove()
  }
}

export function insertInlineRefsIntoEditor(
  editor: HTMLDivElement,
  refs: readonly InlineRefInput[],
  { interactive = true }: { interactive?: boolean } = {}
) {
  const parsed = refs.map(parseInlineRef).filter((ref): ref is NonNullable<typeof ref> => ref !== null)
  const hasEmptySentinel = editor.childNodes.length === 1 && editor.firstChild?.nodeName === 'BR'

  if (!parsed.length) {
    return null
  }

  if (hasEmptySentinel) {
    editor.replaceChildren()
  }

  if (interactive) {
    editor.focus({ preventScroll: true })
  }

  const selection = interactive ? window.getSelection() : null

  // A quote is a block of its own, stacked under whatever is already there — never spliced into
  // the middle of a sentence the caret happens to be in.
  const blockOnly = parsed.every(ref => ref.kind === 'quote')

  const range =
    !blockOnly &&
    !hasEmptySentinel &&
    selection?.rangeCount &&
    editor.contains(selection.getRangeAt(0).commonAncestorContainer)
      ? selection.getRangeAt(0)
      : null

  if (range && selection) {
    const beforeText = plainTextInRange(editor, range, 'before')
    const afterText = plainTextInRange(editor, range, 'after')

    range.insertNode(
      buildRefFragment(parsed, {
        needsAfterSpace: afterText.length === 0 || !/^\s/.test(afterText),
        needsBeforeSpace: beforeText.length > 0 && !/\s$/.test(beforeText)
      })
    )
    range.collapse(false)
    selection.removeAllRanges()
    selection.addRange(range)
  } else {
    if (blockOnly) {
      dropTrailingBlankText(editor)
    }

    const current = composerPlainText(editor)

    editor.append(
      buildRefFragment(parsed, {
        needsAfterSpace: true,
        needsBeforeSpace: !blockOnly && current.length > 0 && !/\s$/.test(current)
      })
    )

    if (interactive) {
      placeCaretEnd(editor)
    }
  }

  normalizeComposerEditorDom(editor)

  return composerPlainText(editor)
}
