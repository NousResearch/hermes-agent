import { useStore } from '@nanostores/react'
import { lazy, Suspense, useRef } from 'react'

import { $terminals } from '@/app/right-sidebar/terminal/terminals'
import { isBrowserWindow, isHudWindow } from '@/store/windows'

const LazyPersistentTerminal = lazy(() =>
  import('@/app/right-sidebar/terminal/persistent').then(mod => ({ default: mod.PersistentTerminal }))
)

/**
 * The persistent xterm host, delivered as a shell SURFACE (`WiringApi.terminalHost`) rather than
 * rendered by the shell itself: the workspace frame mounts it inside its own stacking context
 * (workspace-frame.tsx), because a root-level `z-index: 4` fixed layer would otherwise paint over
 * the frame's z-40 drop sheets. The HUD (a chat bar and nothing else) and the Browser pop-out have
 * no terminal pane to chase.
 *
 * Defers loading `@xterm/*` until the user opens at least one terminal, then
 * latches mounted so shells survive hiding ("Visibility is not lifecycle", #174029).
 */
export function TerminalHostSurface({ onAddSelectionToChat }: { onAddSelectionToChat: (text: string, label?: string) => void }) {
  const terminals = useStore($terminals)
  const hasOpenedRef = useRef(false)

  if (terminals.length > 0) {
    hasOpenedRef.current = true
  }

  if (isHudWindow() || isBrowserWindow() || !hasOpenedRef.current) {
    return null
  }

  return (
    <Suspense fallback={null}>
      <LazyPersistentTerminal onAddSelectionToChat={onAddSelectionToChat} />
    </Suspense>
  )
}
