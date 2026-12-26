import { useStore } from '@nanostores/react'
import { useSyncExternalStore } from 'react'

import { $browserShortViewport } from './browser-viewport'

/** A short viewport: a phone with the on-screen keyboard up, or a landscape phone. Same breakpoint as
 *  `SHORT_QUERY` in `app/redesign/breakpoints.ts`, which the CSS repeats as `max-height: 30rem`. */
export const SHORT_VIEWPORT_QUERY = '(max-height: 30rem)'

function layoutIsShort(): boolean {
  return typeof window !== 'undefined' && !!window.matchMedia && window.matchMedia(SHORT_VIEWPORT_QUERY).matches
}

function subscribe(onChange: () => void): () => void {
  if (typeof window === 'undefined' || !window.matchMedia) {
    return () => {}
  }

  const query = window.matchMedia(SHORT_VIEWPORT_QUERY)

  query.addEventListener('change', onChange)

  return () => query.removeEventListener('change', onChange)
}

/** Whether this window is short, live. Two signals, because the hosts shrink differently:
 *
 *  - the layout media query covers every host whose layout height moves (a squeezed window, and any browser
 *    honouring `interactive-widget=resizes-content`);
 *  - `$browserShortViewport` covers the browsers that only shrink `visualViewport` (iOS Safari), measured off the
 *    pinch-free visible height by `installBrowserViewport`.
 *
 *  The JS-side collapse asks this; the CSS rules key on the same breakpoint plus `data-viewport-short`. */
export function useShortViewport(): boolean {
  const browserShort = useStore($browserShortViewport)
  const mediaShort = useSyncExternalStore(subscribe, layoutIsShort, () => false)

  return mediaShort || browserShort
}
