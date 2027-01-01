import { useAuiState } from '@assistant-ui/react'
import { useCallback, useLayoutEffect, useRef, useState } from 'react'

const TYPED_CHAR = /[^\r\n]/

/**
 * IME composition state for the composer: `composingRef` for the synchronous
 * guards (Enter, input skipping) and a reactive `composing` for the Portal
 * placeholder, which is a React overlay that only a state update can take down.
 *
 * A committing `compositionend` leaves text in the editor, but the composer
 * store only sees the flushed text a render or two later. Dropping `composing`
 * at once opened that gap, and the cycling headline re-mounted over the
 * committed characters for a frame (#168319). So a commit that leaves a typed
 * character keeps `composing` up until the store holds one too. An empty
 * commit (a cancelled preedit) releases it at once.
 */
export function useComposerComposing() {
  const composingRef = useRef(false)
  const storeHasTypedChar = useAuiState(s => TYPED_CHAR.test(s.composer.text))
  const [hideHint, setHideHint] = useState(false)

  // Once the draft contains text, Portal already hides the hint. Publishing each
  // preedit, commit and hold release would re-render ChatBar for each word.
  // A store reset during preedit must still keep the hint down before paint.
  useLayoutEffect(() => {
    setHideHint(!storeHasTypedChar && composingRef.current)
  }, [storeHasTypedChar])

  const clearComposing = useCallback(() => {
    composingRef.current = false
    setHideHint(false)
  }, [])

  const setComposing = useCallback(
    (next: boolean) => {
      composingRef.current = next
      setHideHint(next && !storeHasTypedChar)
    },
    [storeHasTypedChar]
  )

  const endComposition = useCallback(
    (editor: HTMLElement) => {
      composingRef.current = false
      setHideHint(!storeHasTypedChar && TYPED_CHAR.test(editor.textContent ?? ''))
    },
    [storeHasTypedChar]
  )

  return { clearComposing, composing: hideHint, composingRef, endComposition, setComposing }
}
