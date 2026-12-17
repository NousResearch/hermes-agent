import { type Codec, persistentAtom } from '@/lib/persisted'

const RIGHT_PANEL_DEFAULT_TAB_STORAGE_KEY = 'hermes.desktop.rightPanelDefaultTab.v1'

/** Which tool the Portal right-hand side panel fronts when a chat has no tab of its own yet. */
export type RightPanelDefaultTab = 'overview' | 'files' | 'review' | 'terminal'

export const RIGHT_PANEL_DEFAULT_TABS: readonly RightPanelDefaultTab[] = ['overview', 'files', 'review', 'terminal']

const codec: Codec<RightPanelDefaultTab> = {
  decode: raw =>
    RIGHT_PANEL_DEFAULT_TABS.includes(raw as RightPanelDefaultTab) ? (raw as RightPanelDefaultTab) : 'overview',
  encode: value => (value === 'overview' ? null : value)
}

/**
 * The tab "Show right sidebar" opens onto when nothing is recorded for the chat. Overview stays the
 * default; Files, Review and Terminal are opt-in. The panel's per-chat memory and its hidden-panel
 * restore still win over this fallback.
 */
export const $rightPanelDefaultTab = persistentAtom<RightPanelDefaultTab>(
  RIGHT_PANEL_DEFAULT_TAB_STORAGE_KEY,
  'overview',
  codec
)

export function setRightPanelDefaultTab(value: RightPanelDefaultTab) {
  $rightPanelDefaultTab.set(value)
}
