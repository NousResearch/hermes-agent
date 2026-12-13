import { useStore } from '@nanostores/react'
import { type CSSProperties, type ReactNode, useEffect, useRef, useState } from 'react'

import {
  $portalActiveSectionOpen,
  $portalPinnedPercent,
  $portalPinnedSectionOpen
} from '@/store/agent-sidebar-preferences'

interface PortalChatSplitProps {
  children: ReactNode
  label: string
  pinned: ReactNode
  resizable: boolean
}

const clamp = (percent: number) => Math.max(10, Math.min(90, Math.round(percent)))

// Keep the list elements stable during a drag. Only the split previews the new ratio;
// storage and any other windows get a single update on release.
export function PortalChatSplit({ children, label, pinned, resizable }: PortalChatSplitProps) {
  const pinsOpen = useStore($portalPinnedSectionOpen)
  const activeOpen = useStore($portalActiveSectionOpen)
  const saved = useStore($portalPinnedPercent)
  const [preview, setPreview] = useState<number | null>(null)
  const drag = useRef<{ id: number; top: number; height: number } | null>(null)
  const split = resizable && pinsOpen && activeOpen
  const percent = preview ?? saved

  const cancel = () => {
    drag.current = null
    setPreview(null)
  }

  // The last active chat can start working mid-drag, removing the capture target.
  useEffect(() => {
    if (!split) {
      cancel()
    }
  }, [split])

  return (
    <div
      className="portal-chat-split"
      data-split={split}
      style={{ '--portal-pinned-percent': percent } as CSSProperties}
    >
      {pinned}
      {split && (
        <div
          aria-label={label}
          aria-orientation="horizontal"
          aria-valuemax={90}
          aria-valuemin={10}
          aria-valuenow={percent}
          aria-valuetext={`${percent}%`}
          className="portal-chat-divider"
          onDoubleClick={() => $portalPinnedPercent.set(50)}
          onKeyDown={event => {
            const steps: Record<string, number> = { ArrowDown: saved + 5, ArrowUp: saved - 5, End: 90, Home: 10 }
            if (Object.hasOwn(steps, event.key)) {
              event.preventDefault()
              event.stopPropagation()
              $portalPinnedPercent.set(clamp(steps[event.key]!))
            }
          }}
          onLostPointerCapture={cancel}
          onPointerCancel={cancel}
          onPointerDown={event => {
            if (event.button !== 0 || drag.current) {
              return
            }

            const handle = event.currentTarget
            const { top, height } = handle.parentElement!.getBoundingClientRect()
            const bar = handle.getBoundingClientRect()
            handle.setPointerCapture(event.pointerId)
            drag.current = { id: event.pointerId, top: top + event.clientY - bar.top, height: height - bar.height }
          }}
          onPointerMove={event => {
            const start = drag.current
            if (start && start.id === event.pointerId && start.height > 0) {
              setPreview(clamp(((event.clientY - start.top) / start.height) * 100))
            }
          }}
          onPointerUp={event => {
            if (drag.current?.id === event.pointerId) {
              $portalPinnedPercent.set(percent)
              cancel()
            }
          }}
          role="separator"
          tabIndex={0}
        />
      )}
      {children}
    </div>
  )
}
