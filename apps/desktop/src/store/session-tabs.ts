import { Codecs, persistentAtom } from '@/lib/persisted'

// This controls where a chat opens. The tab strip's visibility is a separate layout choice.
export const $sessionTabsEnabled = persistentAtom('hermes.desktop.sessionTabs.v1', true, Codecs.bool)

export function setSessionTabsEnabled(enabled: boolean) {
  $sessionTabsEnabled.set(enabled)
}
