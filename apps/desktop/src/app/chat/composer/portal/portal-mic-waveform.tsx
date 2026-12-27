import { useStore } from '@nanostores/react'
import type { ReadableAtom } from 'nanostores'
import { useEffect, useRef } from 'react'

import { createBudgetedLoop } from '@/lib/budgeted-loop'

import { PortalDictationTranscript } from './portal-dictation-transcript'

/* 2px bars at a 4px pitch: 22 bars ≈ 86px, 16px tall; a quiet bar is a 2px dot. */
const BARS = 22
const STEP_FPS = 12
/* Reduced motion: the bars still answer the mic, but a few times a second with no easing. */
const REDUCED_STEP_FPS = 3
const HOT_LEVEL = 0.3

function prefersReducedMotion(): boolean {
  return typeof window.matchMedia === 'function' && window.matchMedia('(prefers-reduced-motion: reduce)').matches
}

/**
 * The caller's mic as a small rolling waveform beside the call controls: the newest sample enters
 * on the right, silence rests as dots. The bars are written straight to the DOM by a budgeted
 * loop (parked while the window is hidden or the mic stays quiet, disposed on unmount), so nothing
 * re-renders per frame.
 */
export function PortalMicWaveform({ levelStore, muted }: { levelStore: ReadableAtom<number>; muted: boolean }) {
  const laneRef = useRef<HTMLSpanElement>(null)

  useEffect(() => {
    const lane = laneRef.current

    if (!lane) {
      return
    }

    const bars = Array.from(lane.children) as HTMLElement[]
    const history = new Array<number>(BARS).fill(0)
    let smoothed = 0

    const loop = createBudgetedLoop(
      () => {
        const level = muted ? 0 : Math.min(1, Math.max(0, levelStore.get()))
        smoothed += (level - smoothed) * (level > smoothed ? 0.6 : 0.25)
        history.shift()
        history.push(smoothed < 0.04 ? 0 : smoothed)
        bars.forEach((bar, index) => {
          const value = history[index] ?? 0
          bar.style.setProperty('--wave-level', value.toFixed(3))
          bar.dataset.level = value.toFixed(2)
          bar.toggleAttribute('data-hot', value >= HOT_LEVEL)
        })
      },
      {
        fps: prefersReducedMotion() ? REDUCED_STEP_FPS : STEP_FPS,
        // All dots and a quiet mic: park until the mic picks something up again.
        idleWhen: () => smoothed < 0.04 && history.every(value => value === 0)
      }
    )

    const unlisten = muted ? () => undefined : levelStore.listen(level => level > 0.04 && loop.wake())

    return () => {
      unlisten()
      loop.dispose()
    }
  }, [levelStore, muted])

  return (
    <span aria-hidden="true" className="portal-mic-waveform" data-slot="portal-mic-waveform" ref={laneRef}>
      {Array.from({ length: BARS }, (_, index) => (
        <span className="portal-mic-wave-bar" data-level="0.00" data-slot="portal-mic-wave-bar" key={index} />
      ))}
    </span>
  )
}

/** The call's live words above the strip: the same muted line dictation streams into. */
export function PortalLiveWords({ wordsStore }: { wordsStore: ReadableAtom<string> }) {
  const words = useStore(wordsStore)

  return <PortalDictationTranscript live partial={words} />
}
