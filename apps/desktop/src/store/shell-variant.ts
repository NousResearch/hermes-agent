import { PORTAL_SHELL_RELEASE_ENABLED } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { atom, computed } from 'nanostores'

import { persistentAtom } from '@/lib/persisted'

import { DESKTOP_BUTTON_ACTIONS, recordAction, recordFeatureToggle } from './desktop-metrics'
import { provideClassicRecovery, providePortalPresentation } from './shell-presentation'
import { isBrowserWindow } from './windows'

export { PORTAL_SHELL_RELEASE_ENABLED }

/** The persisted explicit choice: null until the user picks, `false` = classic rollback. */
export const $shellChoice = persistentAtom<boolean | null>('hermes.desktop.agentShell.v1', null, {
  decode: raw => (raw === 'true' ? true : raw === 'false' ? false : null),
  encode: value => (value === null ? null : String(value))
})

/** `?shell=classic` / `?shell=redesign`: one load's presentation, for reaching a known shell before
 *  any stored preference can be trusted (a crash before React mounts, a broken preference store).
 *  Read here, at module load, so every boot installer sees it; never written to storage. */
export function forcedShellFromQuery(): boolean | null {
  try {
    const shell = new URLSearchParams(window.location.search).get('shell')

    return shell === 'classic' ? false : shell === 'redesign' ? true : null
  } catch {
    return null
  }
}

/** This load's `?shell=…` override; an explicit choice clears it (see setPortalPreferred), so the
 *  Settings switch is never pinned to the forced shell. */
const $shellForced = atom(forcedShellFromQuery())

/** Resolves the effective shell preference given the release kill switch (`PORTAL_SHELL_RELEASE_ENABLED`),
 *  persisted choice, and one-load `?shell=…` override. When the kill switch is `false`, users always
 *  default to classic regardless of stored preferences; `?shell=redesign` remains a local dev escape hatch. */
export function resolvePortalPreferred(
  choice: boolean | null,
  forced: boolean | null,
  enabled: boolean = PORTAL_SHELL_RELEASE_ENABLED
): boolean {
  return enabled ? (forced ?? choice) !== false : forced === true
}

/** The redesign preference this window runs with: a forced `?shell=…` boot shell, else the stored
 *  choice (gated by `PORTAL_SHELL_RELEASE_ENABLED`). Window-independent apart from that override —
 *  `shell-policy.ts` names each behaviour every window must agree on. */
export const $portalPreferred = computed([$shellChoice, $shellForced], (choice, forced) =>
  resolvePortalPreferred(choice, forced)
)

/** Whether THIS window renders the portal shell for a stored choice. The HUD does: it is the same
 *  composer and transcript, so it takes the redesign's look (app/redesign/portal-hud.css) while its
 *  own layout stands. The popped-out Browser keeps the classic look; it was never redesigned. */
export const rendersPortalShell = (
  choice: boolean | null,
  enabled: boolean = PORTAL_SHELL_RELEASE_ENABLED
): boolean => enabled && choice !== false && !isBrowserWindow()

/** Whether THIS window renders the redesigned (portal) shell — the one presentation read, mirrored
 *  to `<html data-shell="portal">` for CSS. */
export const $portalShell = computed(
  [$shellChoice, $shellForced],
  (choice, forced) => resolvePortalPreferred(choice, forced) && !isBrowserWindow()
)
// The icon layer reads this through the dependency-free `shell-presentation` leaf.
providePortalPresentation($portalShell)
// The root error boundary's escape hatch, through the same leaf (it must not import this store).
provideClassicRecovery(() => setPortalPreferred(false))

export function usePortalShell(): boolean {
  return useStore($portalShell)
}

export function setPortalPreferred(enabled: boolean): void {
  const previous = $portalPreferred.get()
  const stored = $shellChoice.get()

  // Compare the stored choice, not this load's forced shell: an explicit choice made while
  // `?shell=…` forces one must still persist.
  if (stored !== enabled) {
    $shellChoice.set(enabled)
    const actions = DESKTOP_BUTTON_ACTIONS

    recordAction(enabled ? actions.sidebarEnableSettings : actions.sidebarDisable, 'click')
    recordFeatureToggle('simplified_sidebar', previous, enabled)
  }

  // An explicit choice outranks this load's `?shell=…` override. Clear it AFTER the choice, so a
  // forced classic load never transiently resolves back to the redesign (which would run its boot
  // installers); the Settings switch then reflects the user's click instead of snapping back.
  if ($shellForced.get() !== null) {
    $shellForced.set(null)
  }
}

/** Mirrors `$portalShell` onto `<html data-shell>`; called once at boot, before the first render, so
 *  body-portalled surfaces never paint a mixed shell. Classic leaves no attribute. */
export function installShellAttribute(root: HTMLElement = document.documentElement): () => void {
  return $portalShell.subscribe(portal => {
    if (portal) {
      root.dataset.shell = 'portal'
    } else {
      delete root.dataset.shell
    }
  })
}
