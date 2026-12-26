// One synchronous pre-paint round-trip for every window's preload.
//
// Each value used to travel on its own `ipcRenderer.sendSync` channel
// (translucency support, HUD windowing, launch flags, local skin, UI
// preferences), so every window open — primary, session, HUD, Quick Entry,
// popout, pet overlay, wake indicator — paid five blocking renderer→main→
// renderer handshakes before its first paint. They are all facts main already
// owns, so one handler answers them together.
import type { LaunchFacts } from './feature-flags'
import type { HudWindowingView } from './hud-windowing'
import type { LocalSkinPayload } from './local-skin'
import type { UiPreferencesSnapshot } from './ui-preferences'

export const BOOT_FACTS_CHANNEL = 'hermes:boot-facts'

/** Whether the OS can back a translucent window (see translucency.ts). */
export interface BootTranslucencyFacts {
  glass: boolean
  translucency: boolean
}

/** Everything preload reads before the renderer's first paint. */
export interface BootFacts {
  featureFlags: LaunchFacts
  hud: HudWindowingView
  localSkin: LocalSkinPayload | null
  translucency: BootTranslucencyFacts
  uiPreferences: UiPreferencesSnapshot | null
}

/** The window route is per-sender: metrics and profiles differ per webContents. */
export interface BootFactsSources {
  featureFlags: (senderId: number) => LaunchFacts
  hud: () => HudWindowingView
  localSkin: (senderId: number) => LocalSkinPayload | null
  translucency: () => BootTranslucencyFacts
  uiPreferences: () => UiPreferencesSnapshot | null
}

export function collectBootFacts(sources: BootFactsSources, senderId: number): BootFacts {
  return {
    featureFlags: sources.featureFlags(senderId),
    hud: sources.hud(),
    localSkin: sources.localSkin(senderId),
    translucency: sources.translucency(),
    uiPreferences: sources.uiPreferences()
  }
}

export interface BootFactsIpcMain {
  on(channel: string, listener: (event: { returnValue: unknown; sender: { id: number } }) => void): void
}

export function registerBootFactsIpc(ipcMain: BootFactsIpcMain, sources: BootFactsSources): void {
  ipcMain.on(BOOT_FACTS_CHANNEL, event => {
    event.returnValue = collectBootFacts(sources, event.sender.id)
  })
}
