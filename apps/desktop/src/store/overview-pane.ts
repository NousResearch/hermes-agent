import { atom } from 'nanostores'

/** The Overview side-panel pane's id in the layout tree (Figma M0–M6). */
export const OVERVIEW_PANE_ID = 'portal-overview'

/** Whether the Overview side panel is open for the current chat.
 *  Per Figma M0 / J1: every new chat starts with the side panel closed in both modes;
 *  per-chat open state is persisted via `app/redesign/chat-tool-panel.ts`. */
export const $overviewOpen = atom(false)

export const openOverviewPane = () => $overviewOpen.set(true)

export const closeOverviewPane = () => $overviewOpen.set(false)
