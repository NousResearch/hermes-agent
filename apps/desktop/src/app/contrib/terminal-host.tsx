import { PersistentTerminal } from '@/app/right-sidebar/terminal/persistent'
import { isBrowserWindow, isHudWindow } from '@/store/windows'

/**
 * The persistent xterm host, delivered as a shell SURFACE (`WiringApi.terminalHost`) rather than
 * rendered by the shell itself: the workspace frame mounts it inside its own stacking context
 * (workspace-frame.tsx), because a root-level `z-index: 4` fixed layer would otherwise paint over
 * the frame's z-40 drop sheets. The HUD (a chat bar and nothing else) and the Browser pop-out have
 * no terminal pane to chase.
 */
export function TerminalHostSurface({ onAddSelectionToChat }: { onAddSelectionToChat: (text: string, label?: string) => void }) {
  return isHudWindow() || isBrowserWindow() ? null : (
    <PersistentTerminal onAddSelectionToChat={onAddSelectionToChat} />
  )
}
