/**
 * The redesign's grain: Figma's noise tiles on the sidebar and panels (and the stage in light),
 * shown by default. A shell choice beside the artwork (../app/redesign/artwork.ts), saved as a
 * machine-level UI preference (`lib/ui-preferences/keys.ts`) and mirrored as one attribute on
 * `<html>` (`data-portal-grain="off"`, absent at the default) that `portal-artwork.css` reads to
 * clear `--artwork-panel-noise` and `--artwork-stage-noise`. Custom skins already paint no grain.
 */

import { persistentAtom } from '@/lib/persisted'

export const $portalGrainShown = persistentAtom<boolean>('hermes.desktop.portalGrain.v1', true, {
  decode: raw => raw !== 'off',
  encode: shown => (shown ? null : 'off')
})

export function setPortalGrainShown(shown: boolean): void {
  $portalGrainShown.set(shown)
}

/** portal-boot.ts, before first paint: mirror the choice onto `<html>` and follow every change. */
export function installPortalGrainAttribute(root: HTMLElement = document.documentElement): () => void {
  return $portalGrainShown.subscribe(shown => {
    if (shown) {
      delete root.dataset.portalGrain
    } else {
      root.dataset.portalGrain = 'off'
    }
  })
}
