import { Codecs, persistentAtom } from '@/lib/persisted'
import { $showsAdvancedChrome } from '@/store/interface-mode'

export const $sidebarChatTabs = persistentAtom('hermes.desktop.sidebarChatTabs', false, Codecs.bool)

/** Simple mode hides the tab strip. Keep its single-chat default without losing the preference. */
export function sidebarChatTabsEnabled() {
  return $showsAdvancedChrome.get() && $sidebarChatTabs.get()
}
