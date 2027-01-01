import { type RefObject, useRef } from 'react'

import { useViewedInterval } from '@/hooks/use-viewed-interval'
import { type AppNotification, closeByItself } from '@/store/notifications'

const TICK_MS = 250
/** What is always left after the pointer or the keyboard leaves, so the card never goes from under a hand
 *  on its way back to a button. */
const LEAST_AFTER_USE_MS = 3_000

/** Closes a message that needs nothing (`closesAfterMs`) once it was on view that long. The time runs only
 *  while `running` (the card in front, not busy) in a visible, focused window, with neither the pointer nor
 *  keyboard focus on the messages. Focus a mouse click left behind does not count: nobody is there any more.
 *  The same error again starts it over. */
export function useNotificationClock(
  notification: AppNotification,
  running: boolean,
  card: RefObject<HTMLElement | null>
): void {
  const { closesAfterMs, id } = notification
  const clock = useRef({ left: 0, notification: null as AppNotification | null })

  useViewedInterval(
    () => {
      if (clock.current.notification !== notification) {
        clock.current = { left: closesAfterMs ?? 0, notification }
      }

      const region = card.current?.closest('[role="region"]')

      if (!region || region.matches(':hover') || region.querySelector(':focus-visible')) {
        clock.current.left = Math.max(clock.current.left, LEAST_AFTER_USE_MS)

        return
      }

      clock.current.left -= TICK_MS

      if (clock.current.left <= 0) {
        closeByItself(id)
      }
    },
    TICK_MS,
    running && closesAfterMs !== undefined
  )
}
