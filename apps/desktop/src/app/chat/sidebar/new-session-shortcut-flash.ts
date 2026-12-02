import { useEffect, useState } from 'react'

/** Flash the ⌘N hint full-opacity (no transition) for the press, so hitting the
 *  shortcut visibly pings its affordance in the sidebar. */
export function useNewSessionShortcutFlash(): boolean {
  const [flash, setFlash] = useState(false)

  useEffect(() => {
    let timeout: ReturnType<typeof setTimeout> | undefined

    const onShortcut = () => {
      setFlash(true)
      clearTimeout(timeout)
      timeout = setTimeout(() => setFlash(false), 140)
    }

    window.addEventListener('hermes:new-session-shortcut', onShortcut)

    return () => {
      window.removeEventListener('hermes:new-session-shortcut', onShortcut)
      clearTimeout(timeout)
    }
  }, [])

  return flash
}
