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

export const PANEL_TOOLS = ['files', 'review', 'terminal']
export const PANEL_WIDTH_PROPERTY = '--developer-tool-panel-width'
export const DEFAULT_TOOL_WIDTH = 'var(--portal-tool-panel-width)'
export const DEVELOPER_TOOL_PANEL_WIDTH = `var(${PANEL_WIDTH_PROPERTY}, ${DEFAULT_TOOL_WIDTH})`

export const isSideTool = (id: string) => PANEL_TOOLS.includes(id) || toolPanelPluginPanes.has(id)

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

// Built-in tools whose open store can disagree with the tree: Files and Review stay open but hidden in a
// chat with no folder, and a closed Terminal only collapses its zone. chat-tool-panel.ts registers each
// store's reader from the map it records chats with; the side-panel toggle asks before it closes them,
// to bring them back.
const toolOpenReaders = new Map<string, () => boolean>()

export function registerToolOpenState(paneId: string, isOpen: () => boolean): void {
  toolOpenReaders.set(paneId, isOpen)
}

/** The tool's own open store, or undefined when its tree visibility already says. */
export function toolOpenState(paneId: string): boolean | undefined {
  return toolOpenReaders.get(paneId)?.()
}
