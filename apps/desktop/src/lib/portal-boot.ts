import { installArtworkAttributes } from '../app/redesign/artwork'
import { installPortalBrowserChrome } from '../app/redesign/browser-chrome'
import { installLayoutScale } from '../app/redesign/layout-scale'
import { installPageScrollbarGutter } from '../app/redesign/page-scrollbar-gutter'
import { installShellSheetAttribute } from '../app/shell/shell-sheet'
import { installPortalAccentAttribute } from '../store/portal-accent'
import { installPortalDensityAttribute } from '../store/portal-density'
import { installPortalGrainAttribute } from '../store/portal-grain'
import { installPortalReadingWidthAttribute } from '../store/portal-reading-width'
import { installPortalSidebarStyleAttribute } from '../store/portal-sidebar-style'
import { $portalShell } from '../store/shell-variant'

/** Everything the redesign mirrors onto the document before its first paint: accent, density,
 *  reading width, sidebar style, artwork, grain, UI scale, sheets, browser chrome and the page scrollbar
 *  gutter. */
const PORTAL_BOOT_INSTALLERS = [
  // The redesign's accent ("Make it yours"), on <html> before the first paint like the shell.
  installPortalAccentAttribute,
  installPortalDensityAttribute,
  installPortalReadingWidthAttribute,
  installPortalSidebarStyleAttribute,
  // The launch's artwork (redesign only), on <html> before the first paint so no other art flashes.
  installArtworkAttributes,
  // The panels' grain, switched off in Settings › Appearance: cleared before the first paint too.
  installPortalGrainAttribute,
  // The web app's own UI scale: the redesign lays out for the room it leaves, as under browser zoom.
  installLayoutScale,
  // The redesign's sheets below wide: CSS lifts the rail into a compact sheet and stands the band down.
  installShellSheetAttribute,
  // The redesign's browser chrome: the theme colour and the safe-area viewport follow the shell.
  installPortalBrowserChrome,
  // The gutter a page scroller really reserves, which a page stage gives back (portal-pages.css).
  installPageScrollbarGutter
] as const

/** Runs the redesign-only boot installers the first time this window resolves to the redesign
 *  shell, and never again. Booting classic — a stored rollback or `?shell=classic` — skips them
 *  entirely, so a broken redesign installer cannot crash a classic launch. A session that switches
 *  to the redesign later installs them then instead of waiting for the next launch.
 *
 *  Returns the subscription teardown; the renderer entry keeps it for the window's lifetime. */
export function installPortalBootAttributes(): () => void {
  let installed = false

  const install = (isPortal: boolean): void => {
    if (installed || !isPortal) {
      return
    }

    installed = true

    for (const installer of PORTAL_BOOT_INSTALLERS) {
      installer()
    }
  }

  return $portalShell.subscribe(install)
}
