import { useStore } from '@nanostores/react'
import { atom } from 'nanostores'
import { useState } from 'react'

/** Whether to quit, close or update is being asked (AppQuestionHost). */
export const $isAppQuestionOpen = atom(false)

/**
 * `open` for a dialog that can come up by itself, such as a running chat's password prompt. While the app asks
 * its question a new one waits: opened now, it would take the keys and the clicks from under that question.
 * One that was open already stays, behind it.
 */
export function useOpenAfterAppQuestion<Open extends boolean | undefined>(open: Open): boolean | Open {
  const isAsking = useStore($isAppQuestionOpen)
  const [wasOpen, setWasOpen] = useState(false)
  const isOpen = open && (wasOpen || !isAsking)

  if (Boolean(isOpen) !== wasOpen) {
    setWasOpen(Boolean(isOpen))
  }

  return isOpen
}
