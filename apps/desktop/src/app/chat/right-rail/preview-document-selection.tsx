import type { MouseEvent, RefObject } from 'react'

import { requestComposerFocus } from '@/app/chat/composer/focus'
import type { Translations } from '@/i18n/types'
import { anchorFromDocumentElement, anchorFromDocumentRange, type DocumentSelectionAnchor } from '@/lib/document-anchor'
import { addDocumentSelection, DOCUMENT_SELECTION_CHIP_LIMIT } from '@/store/document-selections'
import { notify } from '@/store/notifications'

/** Objects a click alone can target (a chart has no text to drag across). */
const PICKABLE = '[data-shape-id], [data-cell]'

/**
 * The anchor for what the user pointed at inside `root`: a non-empty text
 * selection wins, else the last object clicked. Null when neither is inside
 * the preview or the selection spans two objects (ask for a narrower one).
 */
export function captureDocumentSelection(
  root: Element,
  selection: Selection | null,
  picked: Element | null
): DocumentSelectionAnchor | null {
  const range = selection && selection.rangeCount > 0 ? selection.getRangeAt(0) : null

  if (range && !range.collapsed && root.contains(range.commonAncestorContainer)) {
    return anchorFromDocumentRange(range)
  }

  return picked && root.contains(picked) ? anchorFromDocumentElement(picked) : null
}

/** Click handler for the preview root: remember the object a click landed on. */
export function rememberPickedObject(pickedRef: RefObject<Element | null>) {
  return (event: MouseEvent) => {
    pickedRef.current = event.target instanceof Element ? event.target.closest(PICKABLE) : null
  }
}

/** "Ask about selection" for a rendered Office document, bound to the chat that owns the tab. */
export function DocumentSelectionAction({
  copy,
  owner,
  pickedRef,
  rootRef
}: {
  copy: Translations['preview']
  owner: string
  /** Last object clicked in the preview (`rememberPickedObject`). */
  pickedRef: RefObject<Element | null>
  rootRef: RefObject<HTMLDivElement | null>
}) {
  const capture = () => {
    const root = rootRef.current
    const anchor = root && captureDocumentSelection(root, window.getSelection(), pickedRef.current)

    if (!anchor) {
      notify({ kind: 'info', message: copy.documentSelectionNarrower })

      return
    }

    const result = addDocumentSelection(owner, anchor)

    if (result === 'full') {
      notify({ kind: 'warning', message: copy.documentSelectionFull(DOCUMENT_SELECTION_CHIP_LIMIT) })
    } else if (result === 'no-owner') {
      notify({ kind: 'info', message: copy.documentSelectionNoChat })
    } else {
      requestComposerFocus('active')
    }
  }

  return (
    <button
      className="ml-2 rounded px-1.5 py-0.5 font-medium text-foreground hover:bg-muted"
      data-slot="document-selection-action"
      // Keep the text selection: a mousedown on the button would collapse it first.
      onClick={capture}
      onMouseDown={event => event.preventDefault()}
      type="button"
    >
      {copy.documentSelectionAdd}
    </button>
  )
}
