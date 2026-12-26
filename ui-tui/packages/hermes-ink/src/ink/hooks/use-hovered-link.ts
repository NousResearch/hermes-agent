import { useContext, useSyncExternalStore } from 'react'

import StdinContext from '../components/StdinContext.js'
import instances from '../instances.js'

const NO_SUBSCRIBE = () => () => {}

/**
 * Target of the hyperlink under the mouse pointer, or undefined. Always
 * undefined outside the alt screen, where Ink does not track the pointer.
 */
export function useHoveredLink(): string | undefined {
  useContext(StdinContext)
  const hover = instances.get(process.stdout)?.linkHover

  return useSyncExternalStore(hover?.subscribe ?? NO_SUBSCRIBE, () => hover?.url)
}
