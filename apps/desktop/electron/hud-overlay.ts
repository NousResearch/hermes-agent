/**
 * HUD overlay adapters.
 *
 * Electron `alwaysOnTop` is the generic ask. Some compositors ignore it
 * (Hyprland tiles the toplevel; COSMIC drops z-order). Each adapter speaks
 * that compositor's dialect; `promoteHudOverlay` is the one call site.
 */

import { promoteHudOnHyprland } from './hud-hyprland'

export interface HudElectronOverlayWindow {
  setAlwaysOnTop(flag: boolean, level?: string): void
  setVisibleOnAllWorkspaces?(
    visible: boolean,
    options?: { skipTransformProcessType?: boolean; visibleOnFullScreen?: boolean }
  ): void
}

/** Chrome Electron itself can honour. Compositor IPC is `promoteHudOverlay`. */
export function applyHudElectronOverlay(win: HudElectronOverlayWindow, platform: string): void {
  win.setAlwaysOnTop(true, platform === 'darwin' ? 'floating' : 'screen-saver')

  if (platform !== 'darwin') {
    return
  }

  try {
    win.setVisibleOnAllWorkspaces?.(true, { visibleOnFullScreen: true, skipTransformProcessType: true })
  } catch {
    // Not supported everywhere — best effort.
  }
}

interface YieldableHudWindow extends HudElectronOverlayWindow {
  isDestroyed(): boolean
  isAlwaysOnTop(): boolean
}

/**
 * Lets an app window sit in front of an open HUD. The HUD stays open and stops
 * floating until that window loses focus. Call this before activating the
 * window: macOS also fronts a window whose level changes.
 *
 * @param hud The HUD window, if one exists.
 * @param front The app window that is about to take focus.
 * @param platform The process.platform value, used to float the HUD again.
 * @returns Nothing.
 */
export function yieldHudToWindow(
  hud: YieldableHudWindow | null | undefined,
  front: { once(event: 'blur', listener: () => void): unknown } | null | undefined,
  platform: string
): void {
  // Not on top means an earlier call already yielded and is still waiting.
  if (!hud || !front || hud.isDestroyed() || !hud.isAlwaysOnTop()) {
    return
  }

  hud.setAlwaysOnTop(false)

  front.once('blur', () => {
    if (!hud.isDestroyed()) {
      applyHudElectronOverlay(hud, platform)
    }
  })
}

/**
 * Ask the running compositor to treat the HUD as an overlay. Hyprland is the
 * first adapter (float + pin). Sway/niri hang off this same function later.
 * Returns true when an adapter applied; false is "nothing to do / not that WM".
 */
export async function promoteHudOverlay(options: { title: string }): Promise<boolean> {
  return promoteHudOnHyprland(options)
}
