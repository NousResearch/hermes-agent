import type { CSSProperties, ReactNode } from 'react'

import { isAuxiliaryWindow } from '@/store/windows'

/** Root `[data-contrib-shell]` wrapper for main, peer, secondary, and watch windows.
 *  Stamps `data-auxiliary-window` statically so Portal CSS clears inset macOS traffic lights
 *  when the global nav rail is omitted without putting a descendant `:has()` on the root shell. */
export function ContribShellFrame({ children }: { children: ReactNode }) {
  return (
    <div
      className="flex h-full min-h-0 w-screen flex-col bg-(--ui-bg-chrome) text-(--ui-text-primary)"
      // Window-glass hook: this div and the sidebar-wrapper above it are
      // the app shell's two full-window opaque painters; the
      // [data-hermes-glass] rules in styles.css clear them so the tint
      // painted by <body> is the only thing between the page and the
      // vibrancy material.
      data-auxiliary-window={isAuxiliaryWindow() ? '' : undefined}
      data-contrib-shell=""
      style={{ '--titlebar-height': '0px' } as CSSProperties}
    >
      {children}
    </div>
  )
}
