import type { PointerEvent } from 'react'
import { createPortal } from 'react-dom'

import { Codicon } from '@/components/ui/codicon'
import { cn } from '@/lib/utils'

interface WindowControlsProps {
  isFullscreen: boolean
  isMaximized: boolean
}

/** Rex-inspired self-drawn caption cluster: 3 × 46px = 138px wide, 34px tall, in CSS px.
 *  The renderer paints it on Windows, Linux and WSLg, where the windows carry no native
 *  caption buttons (`electron/main.ts`), and it scales with Chromium zoom like every other
 *  DOM surface — so the published nativeChrome geometry is the same 138 × 34 box. */
const BUTTON_CLASS =
  'grid h-full w-[2.875rem] place-items-center border-0 bg-transparent p-0 text-muted-foreground transition-colors duration-75 select-none [-webkit-app-region:no-drag] focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-ring hover:bg-[var(--portal-surface-chrome-hover,var(--chrome-action-hover))] hover:text-foreground active:bg-[var(--portal-surface-chrome-pressed,var(--ui-control-active-background))]'

// Match the native titlebar tools: stopPropagation (NOT preventDefault) on
// pointerdown. preventDefault on pointerdown suppresses the synthesized click
// under WSLg's XWayland/RAIL compositor, so the buttons render but never fire.
// stopPropagation keeps the drag region from swallowing the press while leaving
// the click intact. Radix modal sheets/dialogs listen for outside pointerdown on
// document (bubble), so stopping the native event too keeps the controls
// clickable without dismissing the open sheet; keyboard-focus reassertion after
// maximize is handled on the main side in performWindowControl (win.focus()).
const stopTitlebarDrag = (event: PointerEvent<HTMLButtonElement>) => {
  event.stopPropagation()
  event.nativeEvent.stopImmediatePropagation()
}

export function WindowControls({ isFullscreen, isMaximized }: WindowControlsProps) {
  const controls = window.hermesDesktop?.windowControls

  if (!controls || isFullscreen) {
    return null
  }

  // Call the bridge with NO arguments: contextBridge structured-clones every
  // argument into the preload world and a React SyntheticEvent (DOM nodes,
  // nativeEvent, functions) is not cloneable, so `onClick={controls.minimize}`
  // throws "An object could not be cloned" before ipcRenderer.send ever runs
  // and the button silently does nothing.
  return createPortal(
    <div
      aria-label="Window controls"
      // The cluster stands in for the caption buttons Windows/Linux draw at the physical
      // top-right; their reading order must not follow the document direction. A flex row
      // mirrors its main axis with the inherited direction, so under <html dir="rtl">
      // (a right-to-left locale such as Arabic) the buttons would read close, maximize,
      // minimize instead of minimize, maximize, close. Pin the cluster's own direction so
      // the native order and the corner rounding stay direction-independent in every locale;
      // the fixed right-0 box position is already physical and needs no pin.
      className="pointer-events-auto fixed right-0 top-0 z-(--z-window-controls) flex h-[2.125rem] w-[8.625rem] items-stretch overflow-hidden bg-transparent text-[10px] select-none [-webkit-app-region:no-drag]"
      data-window-controls=""
      dir="ltr"
      role="group"
    >
      <button
        aria-label="Minimize window"
        className={BUTTON_CLASS}
        onClick={() => controls.minimize()}
        onPointerDown={stopTitlebarDrag}
        type="button"
      >
        <Codicon name="chrome-minimize" size="0.75rem" />
      </button>
      <button
        aria-label={isMaximized ? 'Restore window' : 'Maximize window'}
        className={BUTTON_CLASS}
        onClick={() => controls.toggleMaximize()}
        onPointerDown={stopTitlebarDrag}
        type="button"
      >
        {/* Optically step the hollow square down (10px vs 12px) so its closed perimeter matches − and ×. */}
        <Codicon name={isMaximized ? 'chrome-restore' : 'chrome-maximize'} size="0.625rem" />
      </button>
      <button
        aria-label="Close window"
        className={cn(
          BUTTON_CLASS,
          'hover:bg-[#c42b1c] hover:text-white active:bg-[#b3271a] active:text-white dark:hover:bg-[#c42b1c]'
        )}
        onClick={() => controls.close()}
        onPointerDown={stopTitlebarDrag}
        type="button"
      >
        <Codicon name="chrome-close" size="0.75rem" />
      </button>
    </div>,
    document.body
  )
}
