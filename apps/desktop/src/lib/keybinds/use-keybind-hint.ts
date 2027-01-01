import { $registryVersion } from '@/contrib/registry'
import { useStoresSelector } from '@/lib/use-session-slice'
import { $composerEnterSends } from '@/store/composer-prefs'
import { $bindings, reachableCombo } from '@/store/keybinds'

import { readonlyKeybindsFor } from './actions'
import { formatCombo } from './combo'

// The formatted first combo that runs `actionId`, or null when it has none. Rebindable
// actions read live from the store; readonly shortcuts (e.g. `composer.steer`)
// fall back to their fixed combo. Returns null for unknown action ids so the
// tooltip shows just the text label with no trailing hint.
export function useKeybindHint(actionId: string): string | null {
  // Resolved through `bindingsFor`, not a raw `bindings[id]`: $bindings is seeded at module init
  // from the actions known THEN, so a plugin action contributed later isn't in
  // it and a raw lookup renders no hint at all. The resolver falls through to
  // the stored override and the action's own defaults. Listening to the
  // registry version repaints the hint when that late registration lands; the
  // hint itself is what is compared, since every opened tab bumps that version.
  return useStoresSelector([$bindings, $registryVersion, $composerEnterSends], () => keybindHint(actionId))
}

function keybindHint(actionId: string): string | null {
  const rebindable = reachableCombo(actionId)

  if (rebindable) {
    return formatCombo(rebindable)
  }

  const readonly = readonlyKeybindsFor($composerEnterSends.get()).find(entry => entry.id === actionId)

  return readonly ? formatCombo(readonly.keys[0]) : null
}
