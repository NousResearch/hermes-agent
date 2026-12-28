import { triggerHaptic } from '@/lib/haptics'

import { insertInlineRefsIntoEditor } from './inline-refs'
import { pathifyRefs } from './path-refs'
import { deleteSelectionInEditor, insertComposerContentsAtCaret } from './rich-editor'
import { openDirectiveScope } from './text-utils'
import type { ChatBarProps } from './types'
import { linkifyUrls } from './url-refs'

interface LargePasteOptions {
  attach: NonNullable<ChatBarProps['onAttachPastedText']>
  /** False once the draft this paste was aimed at has left the editor. */
  isCurrent: () => boolean
  recordUndoPoint: () => void
  scheduleFlush: (editor: HTMLDivElement) => void
}

/** The text selected in `editor`, as a live range. Attaching refocuses the
 *  composer, which can move the caret, so the range is taken at paste time. */
function selectedRange(editor: HTMLElement): Range | null {
  const selection = window.getSelection()
  const range = selection?.rangeCount ? selection.getRangeAt(0) : null

  return range && !range.collapsed && editor.contains(range.commonAncestorContainer) ? range.cloneRange() : null
}

/**
 * Turn a paste past the large-paste threshold into a file instead of flooding
 * the composer. The instruction the user types stays in the input; the pasted
 * source material rides along as a file. Selected text is replaced once the
 * file exists. The paste goes inline if the file can't be created (missing
 * bridge, write failure), so it is never lost; a paste rejected as too large is
 * dropped after the error toast and leaves the draft alone.
 */
export async function attachLargePaste(editor: HTMLDivElement, text: string, options: LargePasteOptions) {
  const { attach, isCurrent, recordUndoPoint, scheduleFlush } = options
  const selected = selectedRange(editor)

  const replaceSelection = (refText: null | string) => {
    const selection = window.getSelection()

    if (!selected || !selection || !isCurrent()) {
      return false
    }

    selection.removeAllRanges()
    selection.addRange(selected)
    recordUndoPoint()
    deleteSelectionInEditor(editor)

    if (refText) {
      insertInlineRefsIntoEditor(editor, [refText])
    }

    scheduleFlush(editor)

    return true
  }

  if (await attach(text, selected ? replaceSelection : undefined)) {
    triggerHaptic('selection')

    return
  }

  if (!isCurrent()) {
    return
  }

  recordUndoPoint()
  insertComposerContentsAtCaret(editor, pathifyRefs(linkifyUrls(text)), openDirectiveScope(editor))
  scheduleFlush(editor)
}
