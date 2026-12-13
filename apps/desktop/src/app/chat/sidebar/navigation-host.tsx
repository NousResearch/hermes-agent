import { atom } from 'nanostores'
import { useLayoutEffect, useRef } from 'react'

import { usePaneVisible } from '@/components/pane-shell/pane-visibility'

// Collapsing the entire side can keep the active pane mounted at zero width.
// Only offer a host while it can actually display the navigation controls.
export const $navigationHost = atom<HTMLDivElement | null>(null)

export function NavigationHost() {
  const visible = usePaneVisible()
  const ref = useRef<HTMLDivElement>(null)
  useLayoutEffect(() => {
    const host = ref.current
    if (!visible || !host) {
      return
    }

    const observer = new ResizeObserver(([entry]) => {
      if (entry.contentRect.width > 0) {
        $navigationHost.set(host)
      } else if ($navigationHost.get() === host) {
        $navigationHost.set(null)
      }
    })
    observer.observe(host)

    return () => {
      observer.disconnect()
      if ($navigationHost.get() === host) {
        $navigationHost.set(null)
      }
    }
  }, [visible])

  return <div className="shrink-0" ref={ref} />
}
