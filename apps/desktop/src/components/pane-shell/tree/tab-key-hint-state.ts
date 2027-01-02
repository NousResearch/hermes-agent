import { atom } from 'nanostores'
import { useEffect } from 'react'

import { isMacPlatform } from '@/lib/platform'
import { $heldModifier } from '@/store/held-modifier'
import { $capture } from '@/store/keybinds'

export const $heldTabModifier = atom(false)

/** One delayed observer; it never consumes or dispatches a key. */
export function useTabKeyHints() {
  useEffect(() => {
    let timer: ReturnType<typeof setTimeout> | undefined

    const clear = () => {
      clearTimeout(timer)
      $heldTabModifier.set(false)
    }

    const stopObserving = $heldModifier.subscribe(held => {
      if (held !== (isMacPlatform() ? 'Meta' : 'Control') || $capture.get()) {
        clear()
      } else {
        timer = setTimeout(() => $heldTabModifier.set(true), 400)
      }
    })
    const stopCapture = $capture.listen(clear)

    return () => {
      clear()
      stopCapture()
      stopObserving()
    }
  }, [])
}
