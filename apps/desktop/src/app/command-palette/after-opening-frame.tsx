import { type ReactNode, useEffect, useState } from 'react'
import { flushSync } from 'react-dom'

/**
 * Mounts its children right after the opening palette's own frame (box + input)
 * is painted: opening ⌘K must never wait on building the list.
 *
 * `flushSync` because nothing weaker gets past the chat: React finishes a
 * transition already under way before a plain `setState`, and runs a deferred
 * value after every transition. A chat still filling in its history held the
 * rows back for up to a second.
 */
export function AfterOpeningFrame({ children }: { children: ReactNode }) {
  const [shown, setShown] = useState(false)

  useEffect(() => {
    let timer: ReturnType<typeof setTimeout> | undefined

    // A frame callback runs before that frame paints; a timer set in it runs after.
    const frame = requestAnimationFrame(() => {
      timer = setTimeout(() => flushSync(() => setShown(true)))
    })

    return () => {
      cancelAnimationFrame(frame)
      clearTimeout(timer)
    }
  }, [])

  return shown ? children : null
}
