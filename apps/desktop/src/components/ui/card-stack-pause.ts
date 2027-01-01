import { type RefObject, useLayoutEffect, useState } from 'react'

import { usePaneVisible } from '@/components/pane-shell/pane-visibility'
import { RENDERER_ANIMATIONS_PAUSED_ATTRIBUTE } from '@/lib/renderer-loop-pause'

const REPLACED_PAUSE_MS = 500
// A stalled or hidden window paints nothing: one long frame is not time spent looking at the card.
const LONGEST_FRAME_MS = 100
// How often a card that is not in view is looked for again.
const LOOK_AGAIN_MS = 50
// This much of a tall card in view is enough: its top half may never fit the pane.
const TALL_STRETCH_PX = 96

/** The window is on screen and nothing hides the card: not scrolled away, no dialog or menu over it. Its top
 *  half decides, where the request is written; of a tall card any stretch of `TALL_STRETCH_PX` will do. */
function inView(stack: Element | null, card: Element): boolean {
  if (document.hidden || document.documentElement.hasAttribute(RENDERER_ANIMATIONS_PAUSED_ATTRIBUTE)) {
    return false
  }

  const { height, left, top, width } = card.getBoundingClientRect()

  // The waiting card is inert, so a hit lands on the stack around it.
  const shows = (y: number) => stack?.contains(document.elementFromPoint(left + width / 2, top + y)) ?? false

  if (height / 2 <= TALL_STRETCH_PX) {
    return shows(Math.min(12, height / 2)) && shows(height / 2)
  }

  for (let y = 12; y + TALL_STRETCH_PX < height; y += TALL_STRETCH_PX / 4) {
    if (shows(y) && shows(y + TALL_STRETCH_PX)) {
      return true
    }
  }

  return false
}

interface ReplacedPause {
  currentKey: string | undefined
  host: RefObject<HTMLDivElement | null>
  onReplaced?: (key: string | undefined, stack: HTMLElement | null) => void
  onReplacedLive?: (key: string | undefined, stack: HTMLElement | null) => void
  /** Whether the front card of an empty or newly mounted stack replaces one that left before. */
  replacedBefore: () => boolean
}

/** Whether the front card still waits after replacing one this window did not answer (`onReplaced`). */
export function useReplacedPause({ currentKey, host, onReplaced, onReplacedLive, replacedBefore }: ReplacedPause) {
  const paneVisible = usePaneVisible()

  // The front card that last took input (undefined: none since the stack was empty or mounted; '' while the
  // first one after that waits), and the one this window is answering.
  const [liveKey, setLiveKey] = useState<string>()
  const [answeredKey, setAnsweredKey] = useState<string>()

  const replaced =
    liveKey === undefined
      ? replacedBefore()
      : liveKey !== currentKey && liveKey !== answeredKey

  const waiting = Boolean(onReplaced) && replaced

  useLayoutEffect(() => {
    if (!waiting) {
      setLiveKey(currentKey)
      setAnsweredKey(undefined)

      return
    }

    // Should this card leave unseen too, the wait goes on.
    setLiveKey(key => key ?? '')
    onReplaced?.(currentKey, host.current)

    // Behind another tab or page: the count starts when the pane is shown again.
    if (currentKey !== undefined && !paneVisible) {
      return
    }

    let seen = 0
    let last = performance.now()
    let timer: number | undefined

    const startAgain = () => {
      seen = 0
    }

    let frame = requestAnimationFrame(function look(now) {
      const cards = host.current?.querySelectorAll<HTMLElement>('[data-slot="card-stack-front"]') ?? []

      const alone =
        currentKey === undefined
          ? cards.length === 0
          : cards.length === 1 &&
            Number(getComputedStyle(cards[0]).opacity || 1) > 0.99 &&
            inView(host.current, cards[0])

      seen = alone ? seen + Math.min(now - last, LONGEST_FRAME_MS) : 0
      last = now

      if (seen >= REPLACED_PAUSE_MS) {
        setLiveKey(currentKey)
        onReplacedLive?.(currentKey, host.current)
      } else if (alone) {
        frame = requestAnimationFrame(look)
      } else {
        timer = window.setTimeout(() => {
          frame = requestAnimationFrame(look)
        }, LOOK_AGAIN_MS)
      }
    })

    // A hidden window paints no frame that could notice it was hidden.
    document.addEventListener('visibilitychange', startAgain)

    return () => {
      document.removeEventListener('visibilitychange', startAgain)
      window.clearTimeout(timer)
      cancelAnimationFrame(frame)
    }
  }, [currentKey, host, onReplaced, onReplacedLive, paneVisible, waiting])

  return { setAnsweredKey, waiting }
}
