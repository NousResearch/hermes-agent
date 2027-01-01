import { useStore } from '@nanostores/react'
import { atom } from 'nanostores'
import { useState } from 'react'

/** The question whether to quit, close or update, while it is up (AppQuestionHost). */
export const $appQuestion = atom<null | { id: number; keep: () => void }>(null)

/**
 * `open` for a dialog that can come up by itself, such as a running chat's password prompt. While the app asks
 * its question a new one waits: opened now, it would take the keys and the clicks from under that question.
 * One that was open already stays, behind it.
 */
export function useOpenAfterAppQuestion<Open extends boolean | undefined>(open: Open): boolean | Open {
  const isAsking = useStore($appQuestion) !== null
  const [wasOpen, setWasOpen] = useState(false)
  const isOpen = open && (wasOpen || !isAsking)

  if (Boolean(isOpen) !== wasOpen) {
    setWasOpen(Boolean(isOpen))
  }

  return isOpen
}

/**
 * While the question is up, keys and a mouse's back and forward buttons do nothing behind it: shortcuts have
 * listeners all over the app, and one of them could reload or leave what the question is about. Installed
 * before any of those (main.tsx), so it runs first. The focused button still gets Enter and Space, which are
 * the browser's own doing, and key releases pass, for whatever was being held when the question came.
 */
export function installAppQuestionInputGate(): () => void {
  const claimedButtons = new Set<number>()

  const onKeyDown = (event: KeyboardEvent) => {
    const question = $appQuestion.get()
    const movesFocus = event.key === 'Tab' && !event.ctrlKey && !event.metaKey && !event.altKey

    if (!question || movesFocus) {
      return
    }

    event.stopImmediatePropagation()

    if (event.key === 'Escape' && !event.isComposing) {
      event.preventDefault()
      question.keep()
    }
  }

  const onMouse = (event: MouseEvent) => {
    if (event.button !== 3 && event.button !== 4) {
      return
    }

    if (event.type === 'mousedown' && $appQuestion.get()) {
      claimedButtons.add(event.button)
    }

    // Chromium goes back on the release, also when the question has gone by then.
    if (claimedButtons.has(event.button)) {
      event.preventDefault()
      event.stopImmediatePropagation()
    }

    if (event.type === 'mouseup') {
      claimedButtons.delete(event.button)
    }
  }

  window.addEventListener('keydown', onKeyDown, { capture: true })
  window.addEventListener('mousedown', onMouse, { capture: true })
  window.addEventListener('mouseup', onMouse, { capture: true })

  return () => {
    window.removeEventListener('keydown', onKeyDown, { capture: true })
    window.removeEventListener('mousedown', onMouse, { capture: true })
    window.removeEventListener('mouseup', onMouse, { capture: true })
  }
}
