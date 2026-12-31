import { useEffect } from 'react'

import { hasConnectionRequest } from '@/store/connection-request'
import { $activeSessionAwaitingInput } from '@/store/prompts'
import { $activeSessionId } from '@/store/session'
import { holdsUnsentInput } from '@/store/unsent-input'
import { $dictating, $voiceOwner } from '@/store/voice-owner'
import { $voicePlayback } from '@/store/voice-playback'
import { $voiceStreamPaintOwners } from '@/store/voice-stream-paint'

import { isEditorEmpty, RICH_INPUT_SLOT } from '../chat/composer/rich-editor'

/** Everything a person can type into. Checkboxes and buttons carry a value of their own. */
const TEXT_FIELDS =
  'textarea, input:not([type=button], [type=checkbox], [type=file], [type=radio], [type=range]), [contenteditable=true]'

/** Read off the page, so a field nobody registered counts too. No message box yet = not known to be empty. */
function nothingTyped(): boolean {
  const boxes = [...document.querySelectorAll<HTMLElement>(`[data-slot="${RICH_INPUT_SLOT}"]`)]
  const fields = [...document.querySelectorAll<HTMLElement>(TEXT_FIELDS)]

  return (
    boxes.length > 0 &&
    boxes.every(box => isEditorEmpty(box) && box.dataset.queueEdit === 'false') &&
    fields.every(field => ('value' in field ? field.value === '' : isEditorEmpty(field)))
  )
}

function voiceIdle(): boolean {
  const voice = $voiceOwner.get()

  return (
    !$dictating.get() &&
    !(voice && !voice.remote) &&
    $voiceStreamPaintOwners.get() === 0 &&
    $voicePlayback.get().status === 'idle'
  )
}

const hudHoldsNothing = (): boolean =>
  nothingTyped() &&
  !holdsUnsentInput() &&
  !$activeSessionAwaitingInput.get() &&
  !hasConnectionRequest($activeSessionId.get()) &&
  voiceIdle()

/** HUD side of a Dock click: may the main process close this window? Only when it holds nothing at all. */
export function useHudYield(): void {
  useEffect(() => window.hermesDesktop?.hud?.onYieldRequest?.(hudHoldsNothing), [])
}
