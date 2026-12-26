import { modeLayout } from '@/store/interface-mode'

import { $hiddenStripTabs, $hiddenTreePanes, $layoutTree, isLastShownInGroup, setStripTabHidden } from './store'

/** `setStripTabHidden` keeps a zone's last shown tab on screen, but a zone can still lose its other
 *  tabs AFTER a hide: the page tab the user hid Sessions beside is closed or dragged out, or a saved
 *  layout or an older build's record comes back that way. The hidden tab (the chats list) was then
 *  off screen with nothing in its zone to right-click, re-hidden on every launch, and the chats
 *  toggles only flipped an open flag that already read open. Re-show a hidden tab as soon as
 *  nothing else in its zone is shown, the same rule the setter enforces up front. */
export function healStrandedStripTabs(): void {
  for (const paneId of $hiddenStripTabs.get()) {
    if (isLastShownInGroup(paneId)) {
      setStripTabHidden(paneId, false)
    }
  }
}

/** Heal on every tree change and every hide, boot hydration included; a binding hiding the zone's
 *  other tab (Files losing its workspace) is a hide too. A Simple/Advanced swap
 *  restores the tree and the hidden set one atom at a time, so it heals once both are in. Call
 *  once from the root. */
export function watchStrandedStripTabs(): () => void {
  const settled = () => {
    if (!modeLayout.restoring) {
      healStrandedStripTabs()
    }
  }

  const disposers = [
    $layoutTree.subscribe(settled),
    $hiddenStripTabs.listen(settled),
    $hiddenTreePanes.listen(settled),
    modeLayout.onRestore(healStrandedStripTabs)
  ]

  return () => disposers.forEach(dispose => dispose())
}
