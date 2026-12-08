import type { Animation, SpringAnimation } from 'use-stick-to-bottom'

import { prefersReducedMotion } from '@/hooks/use-media-query'
import { RENDERER_ANIMATIONS_PAUSED_ATTRIBUTE } from '@/lib/renderer-loop-pause'

/**
 * The floating jump-to-latest control's scroll spring.
 *
 * use-stick-to-bottom's `'smooth'` keyword falls through to its default spring
 * (damping 0.7 / stiffness 0.05 / mass 1.25), which takes ~1.6s to settle a
 * long transcript. These values are tuned for the library's per-frame
 * integrator: a short jump finishes in about half a second, a 100k px
 * transcript in about 0.7 s, with no overshoot.
 */
export const THREAD_JUMP_SMOOTH_SCROLL: Readonly<Required<SpringAnimation>> = Object.freeze({
  damping: 0.55,
  mass: 1,
  stiffness: 0.07
})

/**
 * Read at click time, not render time: the OS setting or the renderer pause can
 * change while the window is open. Reduced motion keeps the old instant jump.
 */
export function threadJumpAnimation(): Animation {
  const paused = document.documentElement.hasAttribute(RENDERER_ANIMATIONS_PAUSED_ATTRIBUTE)

  return paused || prefersReducedMotion() ? 'instant' : THREAD_JUMP_SMOOTH_SCROLL
}
