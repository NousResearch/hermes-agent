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

    // Moving the controls changes this element's height. Publish on the
    // next frame, outside ResizeObserver delivery, and only for width changes.
    let frame = 0
    const observer = new ResizeObserver(([entry]) => {
      cancelAnimationFrame(frame)
      const hasWidth = entry.contentRect.width > 0
      if (hasWidth === ($navigationHost.get() === host)) {
        return
      }

      frame = requestAnimationFrame(() => {
        $navigationHost.set(hasWidth ? host : null)
      })
    })
    observer.observe(host)

    return () => {
      cancelAnimationFrame(frame)
      observer.disconnect()
      if ($navigationHost.get() === host) {
        $navigationHost.set(null)
      }
    }
  }, [visible])

  return <div className="shrink-0" ref={ref} />
}
