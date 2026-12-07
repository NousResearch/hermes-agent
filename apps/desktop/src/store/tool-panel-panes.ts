/**
 * Side-panel plugin pane registry shared between `sdk/open-workspace.ts` and
 * `app/redesign/developer-tool-panel.ts` (HADESK-194).
 *
 * Kept free of pane-shell/tree store imports so SDK modules (and unit tests that
 * partially mock `tree/store`) never pull in `developer-tool-panel.ts`'s module-level
 * computed atoms at import time.
 */

const toolPanelPluginPanes = new Set<string>()
let prepareToolPanelHook: ((paneId: string) => void) | null = null

export function registerToolPanelPane(paneId: string): void {
  toolPanelPluginPanes.add(paneId)
}

export function unregisterToolPanelPane(paneId: string): void {
  toolPanelPluginPanes.delete(paneId)
}

export function isRegisteredToolPanelPane(paneId: string): boolean {
  return toolPanelPluginPanes.has(paneId)
}

export function registerToolPanelPreparer(preparer: (paneId: string) => void): void {
  prepareToolPanelHook = preparer
}

export function prepareRegisteredToolPanel(paneId: string): void {
  prepareToolPanelHook?.(paneId)
}
