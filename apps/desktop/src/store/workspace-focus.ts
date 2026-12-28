import { computed } from 'nanostores'

import { $overviewContributions } from './overview-contributions'
import { $frontContentPane } from './session-focus'

// Session focus falls back to the private chat worked in before a group chat, so the
// folder menu asks here first whose folder it shows (#175841).
const isGroupChatPane = (paneId: null | string): boolean =>
  Boolean(paneId?.startsWith('plugin-workspace:hermes-bots:group:'))

export const $groupChatInFront = computed($frontContentPane, isGroupChatPane)

/** The folder of the group chat in front; undefined while it loads or when its gateway has none to set. */
export const $focusedGroupWorkspace = computed([$frontContentPane, $overviewContributions], (pane, entries) =>
  isGroupChatPane(pane) ? Object.values(entries).find(entry => entry.paneId === pane)?.workspace : undefined
)
