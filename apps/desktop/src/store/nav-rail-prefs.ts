import { Codecs, persistentAtom } from '@/lib/persisted'

// Portal shell's leftmost vertical icon navigation rail (`SimplifiedGlobalNav`).
// Visible by default; toggled via Alt+B (`view.toggleNavRail`) or Command Palette.
export const $navRailVisible = persistentAtom('hermes.desktop.navRailVisible', true, Codecs.bool)

export function toggleNavRailVisible() {
  $navRailVisible.set(!$navRailVisible.get())
}
