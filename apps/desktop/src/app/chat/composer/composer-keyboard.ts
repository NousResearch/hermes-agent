import type { KeyboardEvent } from 'react'

import { applyComposerListEnter, composerListMarkerOnSpace } from './composer-lists'
import { chipTypedPathOnSpace } from './path-refs'
import { chipTypedUrlOnSpace } from './url-refs'

/**
 * Finish a typed list marker, URL or path on Space. Each conversion banks the
 * same undo snapshot only when it is about to mutate; a declining attempt
 * leaves that snapshot valid for the next one. A bare list marker runs first
 * because it can never be a URL or a path.
 */
export function handleComposerSpaceKey(event: KeyboardEvent<HTMLDivElement>, beforeEdit: () => void): boolean {
  return (
    composerListMarkerOnSpace(event.currentTarget, beforeEdit) ||
    chipTypedUrlOnSpace(event, beforeEdit) ||
    chipTypedPathOnSpace(event, beforeEdit)
  )
}

interface ComposerEnterKeyOptions {
  blockEnter: (hasLivePayload: boolean) => boolean
  editor: HTMLElement
  flushEditorToDraft: () => void
  hasLivePayload: boolean
  recordUndoPoint: () => void
  repeat: boolean
}

/**
 * Honor the composer's Enter guard, then edit a list instead of sending and
 * mirror the DOM edit into the draft. Cmd/Ctrl+Enter and the Send button
 * bypass this handler, so queue and send remain available inside a list.
 */
export function handleComposerEnterKey({
  blockEnter,
  editor,
  flushEditorToDraft,
  hasLivePayload,
  recordUndoPoint,
  repeat
}: ComposerEnterKeyOptions): boolean {
  if (blockEnter(hasLivePayload)) {
    return true
  }

  const handled = applyComposerListEnter(editor, repeat, recordUndoPoint)

  if (handled) {
    flushEditorToDraft()
  }

  return handled
}
