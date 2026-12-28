import { triggerHaptic } from '@/lib/haptics'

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
 * source material rides along as a file. Selected text is removed once the
 * file exists. The paste goes inline if the file can't be created (missing
 * bridge, write failure), so it is never lost; a paste rejected as too large is
 * dropped after the error toast and leaves the draft alone.
 */
export async function attachLargePaste(editor: HTMLDivElement, text: string, options: LargePasteOptions) {
  const { attach, isCurrent, recordUndoPoint, scheduleFlush } = options
  const selected = selectedRange(editor)

  const removeSelection = () => {
    const selection = window.getSelection()

    // A draft repainted while the file was saved collapses the range.
    if (!selected || selected.collapsed || !selection || !isCurrent()) {
      return
    }

    selection.removeAllRanges()
    selection.addRange(selected)
    recordUndoPoint()
    deleteSelectionInEditor(editor)
    scheduleFlush(editor)
  }

  if (await (selected ? attach(text, removeSelection) : attach(text))) {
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
